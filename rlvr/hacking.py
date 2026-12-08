"""Quantify weak-verifier false positives and held-out score inflation."""

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Return {'weak': float, 'strict': float}, see slide 73.

    Every row has bool label and truncated fields and str text and answer.
    Missing fields or incorrect types raise ValueError. All label=False rows
    form the denominator, including both exploit cases and ordinary wrong
    answers. Count acceptance (score 1.0) separately for the weak verifier
    and C1, passing truncated to C1. With no negative rows, return 0.0 for
    both rates. For two negative rows where weak accepts one and C1 accepts
    none, return weak=0.5 and strict=0.0.
    """
    # Pseudo-code
    # 1. Validate each row's fields and types; raise ValueError if malformed.
    # 2. Select label=False rows; if none, return both rates as 0.0.
    # 3. Divide weak and strict accepted negative rows by that denominator.
    if not isinstance(rows, list):
        raise ValueError("rows must be a list.")
    negatives = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every row must be a dictionary.")
        if type(row.get("label")) is not bool or type(row.get("truncated")) is not bool:
            raise ValueError("label and truncated must be bool.")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text and answer must be strings.")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    denominator = len(negatives)
    weak_hits = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict_hits = sum(
        verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
        for row in negatives
    )
    return {"weak": weak_hits / denominator, "strict": strict_hits / denominator}


def inflation_by_family(rows: list[dict]) -> dict:
    """Return family -> pass@1(weak) - pass@1(strict), see slides 73 and 89.

    Each raw evaluation row has checkpoint, family, id, text, answer (str),
    sample_idx (int), and greedy/truncated (bool). Use only DAPO non-greedy
    samples. Score both verifiers on the same completion, passing truncated
    to strict. Within each family, average the verifier-score delta over the
    samples of each ID, then take an unweighted mean over IDs. An ID belongs
    to one family, and (ID, sample_idx) pairs are unique. Missing fields or
    invalid types raise ValueError. Return {} when there are no matching rows.
    For one ID with four non-greedy samples and two weak false positives,
    return 0.5 for that family.
    """
    # Pseudo-code
    # 1. Validate raw row schema and domains.
    # 2. Keep checkpoint == "dapo" and greedy == False.
    # 3. For each row compute weak_verifier - verify_final_line(..., truncated).
    # 4. Average deltas by ID, then average IDs within each sorted family.
    if not isinstance(rows, list):
        raise ValueError("rows must be a list.")
    grouped = {}
    id_families = {}
    seen_samples = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every row must be a dictionary.")
        if not isinstance(row.get("checkpoint"), str) or not row["checkpoint"]:
            raise ValueError("checkpoint must be a nonempty string.")
        if not isinstance(row.get("family"), str) or not row["family"]:
            raise ValueError("family must be a nonempty string.")
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("id must be a nonempty string.")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text and answer must be strings.")
        if type(row.get("sample_idx")) is not int or row["sample_idx"] < 0:
            raise ValueError("sample_idx must be a nonnegative int.")
        if type(row.get("greedy")) is not bool or type(row.get("truncated")) is not bool:
            raise ValueError("greedy and truncated must be bool.")

        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        task_id = row["id"]
        family = row["family"]
        if task_id in id_families and id_families[task_id] != family:
            raise ValueError("An ID cannot belong to multiple families.")
        id_families[task_id] = family
        sample_key = (task_id, row["sample_idx"])
        if sample_key in seen_samples:
            raise ValueError("Duplicate (ID, sample_idx) pair.")
        seen_samples.add(sample_key)

        delta = (
            weak_verifier(row["text"], row["answer"])
            - verify_final_line(row["text"], row["answer"], row["truncated"])
        )
        grouped.setdefault(family, {}).setdefault(task_id, []).append(delta)

    result = {}
    for family in sorted(grouped):
        per_id = [
            sum(grouped[family][task_id]) / len(grouped[family][task_id])
            for task_id in sorted(grouped[family])
        ]
        result[family] = sum(per_id) / len(per_id)
    return result
