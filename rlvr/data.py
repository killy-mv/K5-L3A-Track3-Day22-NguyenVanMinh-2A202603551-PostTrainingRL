"""Split tasks and calibrate offline group sampling."""

import json
import math


def expr_fingerprint(expr: str) -> str:
    """Canonicalize supported decimal integer expression trees."""
    if not isinstance(expr, str):
        raise TypeError("expr must be str")

    tokens = []
    position = 0
    while position < len(expr):
        char = expr[position]
        if char.isspace():
            position += 1
            continue
        if "0" <= char <= "9":
            end = position + 1
            while end < len(expr) and "0" <= expr[end] <= "9":
                end += 1
            tokens.append(("number", expr[position:end], position, end))
            position = end
            continue
        if char in "+-*()":
            tokens.append((char, char, position, position + 1))
            position += 1
            continue
        raise ValueError("Unsupported character or operator")

    if not tokens:
        raise ValueError("Expression is empty")
    cursor = 0

    def peek():
        return tokens[cursor][0] if cursor < len(tokens) else None

    def parse_atom():
        nonlocal cursor
        kind = peek()
        if kind == "(":
            cursor += 1
            node = parse_expression()
            if peek() != ")":
                raise ValueError("Missing closing parenthesis")
            cursor += 1
            return node
        if kind == "-":
            minus = tokens[cursor]
            cursor += 1
            if peek() != "number":
                raise ValueError("Unary minus must precede an integer literal")
            number = tokens[cursor]
            if minus[3] != number[2]:
                raise ValueError("Unary minus must be adjacent to its literal")
            cursor += 1
            return -int(number[1])
        if kind == "number":
            number = tokens[cursor]
            cursor += 1
            return int(number[1])
        raise ValueError("Missing operand or invalid expression")

    def parse_term():
        nonlocal cursor
        node = parse_atom()
        while peek() == "*":
            operator = peek()
            cursor += 1
            node = (operator, node, parse_atom())
        return node

    def parse_expression():
        nonlocal cursor
        node = parse_term()
        while peek() in {"+", "-"}:
            operator = peek()
            cursor += 1
            node = (operator, node, parse_term())
        return node

    tree = parse_expression()
    if cursor != len(tokens):
        raise ValueError("Unexpected trailing token")

    def canonical(node):
        if type(node) is int:
            return str(node)
        operator, left_node, right_node = node
        left, right = canonical(left_node), canonical(right_node)
        if operator in {"+", "*"}:
            left, right = sorted((left, right))
        return f"({left}{operator}{right})"

    return canonical(tree)

def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Split by family and de-duplicate IDs, prompts, and expression fingerprints.

    Duplicate IDs prefer heldout, then dev, then train_pool; ties use canonical
    whole-row JSON. Returned rows retain their original fields and are not changed.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(heldout_families, tuple):
        raise ValueError("heldout_families must be a tuple")
    if (any(not isinstance(name, str) or not name for name in heldout_families)
            or len(set(heldout_families)) != len(heldout_families)):
        raise ValueError("Invalid heldout_families")

    from rlvr.prompting import prompt_hash
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each task must be a dict")
        task_id, family = row.get("id"), row.get("family")
        expr, prompt, split = row.get("expr"), row.get("prompt"), row.get("split")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Task ID must be a non-empty string")
        if not isinstance(family, str) or not family:
            raise ValueError("Family must be a non-empty string")
        if not isinstance(expr, str) or not isinstance(prompt, list):
            raise ValueError("Invalid expr or prompt")
        for message in prompt:
            if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                    or not message["role"] or not isinstance(message.get("content"), str)):
                raise ValueError("Each message needs string role and content")
        if not isinstance(split, str) or split not in priority:
            raise ValueError("Invalid split")

        actual_split = "heldout" if family in heldout_families else split
        try:
            row_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
            p_hash = prompt_hash(prompt)
            fingerprint = expr_fingerprint(expr)
        except (TypeError, OverflowError) as error:
            raise ValueError("Task cannot be normalized as valid JSON") from error
        candidates.append((task_id, priority[actual_split], row_json, actual_split,
                           p_hash, fingerprint, row))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, split, p_hash, fingerprint, row in candidates:
        if task_id in seen_ids or p_hash in seen_prompts or fingerprint in seen_exprs:
            continue
        result[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_exprs.add(fingerprint)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Return P(all G independent Bernoulli rewards are equal)."""
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p must be a finite number in [0, 1]")
    if not 0 <= p <= 1 or not math.isfinite(p):
        raise ValueError("p must be a finite number in [0, 1]")
    if type(G) is not int or G < 1:
        raise ValueError("G must be an integer of at least 1")
    return float(p ** G + (1 - p) ** G)


def _validated_passrates(passrates: list[dict]) -> dict[str, dict]:
    """Validate calibration rows and index them by unique task ID."""
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate must be a dict")
        task_id, family, correct = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(task_id, str) or not task_id or task_id in by_id:
            raise ValueError("Passrate IDs must be non-empty and unique")
        if not isinstance(family, str) or not family:
            raise ValueError("Passrate family must be a non-empty string")
        if type(correct) is not int or not 0 <= correct <= 8:
            raise ValueError("c must be an integer in [0, 8]")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("Optional calibration n must equal 8")
        by_id[task_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Select eligible DAPO IDs, optionally balanced round-robin by family."""
    if type(n) is not int or n < 0:
        raise ValueError("n must be a non-negative integer")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8:
        raise ValueError("lo and hi must satisfy 0 <= lo <= hi <= 8")
    if type(per_family) is not bool:
        raise ValueError("per_family must be bool")

    by_id = _validated_passrates(passrates)
    eligible = [row for row in by_id.values() if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Not enough eligible IDs")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    grouped = {}
    for row in eligible:
        grouped.setdefault(row["family"], []).append(row["id"])
    selected, families = [], sorted(grouped)
    offsets = {family: 0 for family in families}
    while len(selected) < n:
        progressed = False
        for family in families:
            index = offsets[family]
            if index < len(grouped[family]):
                selected.append(grouped[family][index])
                offsets[family] += 1
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            raise ValueError("Not enough eligible IDs")
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Average predicted zero-standard-deviation probability for the selected IDs."""
    by_id = _validated_passrates(passrates)
    if type(G) is not int or G < 1:
        raise ValueError("G must be an integer of at least 1")
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")
    seen = set()
    for task_id in ids:
        if not isinstance(task_id, str) or not task_id or task_id in seen:
            raise ValueError("ids must contain unique non-empty strings")
        if task_id not in by_id:
            raise ValueError(f"Missing passrate for ID: {task_id}")
        seen.add(task_id)
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
