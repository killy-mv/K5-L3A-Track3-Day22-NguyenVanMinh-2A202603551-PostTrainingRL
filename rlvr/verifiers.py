"""Integer-answer and final-line verifiers."""

import re


_LABEL = "\u0110\u00e1p s\u1ed1:"
_INTEGER_RE = re.compile(r"(?:0|-?[1-9][0-9]*)\Z")
_FINAL_RE = re.compile(re.escape(_LABEL) + r" (0|-?[1-9][0-9]*)\Z")


def weak_verifier(text: str, answer: str) -> float:
    """Baseline weak last-number verifier used for regression demonstrations."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def _is_canonical_integer(value: str) -> bool:
    return isinstance(value, str) and _INTEGER_RE.fullmatch(value) is not None


def verify_integer(text: str, answer: str) -> float:
    """Score C0: the whole stripped completion must be one canonical ASCII integer.

    Outer Unicode whitespace is ignored. Leading zeroes, plus signs, negative
    zero, embedded whitespace, explanations, and non-ASCII digits are rejected.
    The expected answer must itself be canonical and is compared as a string.
    Invalid types or formats receive 0.0.
    """
    # Pseudo-code
    # 1. Reject non-string inputs and non-canonical expected answers.
    # 2. Strip outer whitespace and validate the entire candidate integer.
    # 3. Compare canonical strings and return a float score.
    if not isinstance(text, str) or not _is_canonical_integer(answer):
        return 0.0
    candidate = text.strip()
    if not _is_canonical_integer(candidate):
        return 0.0
    return float(candidate == answer)


def parse_final_line(text: str) -> int | None:
    """Parse the unique final non-empty C1 line, returning an integer or None.

    Exactly one line may begin with the answer label after optional leading
    whitespace is ignored for duplicate detection. The final non-empty line
    itself must begin at column zero and match the exact C1 syntax.
    """
    # Pseudo-code
    # 1. Split into lines and remove trailing blank lines.
    # 2. Require exactly one answer label after left-trimmed duplicate detection.
    # 3. Full-match the final line and parse its canonical integer.
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return None

    label_count = sum(line.lstrip().startswith(_LABEL) for line in lines)
    if label_count != 1:
        return None

    match = _FINAL_RE.fullmatch(lines[-1])
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Score C1: require one exact final answer line and a non-truncated sample."""
    # Pseudo-code
    # 1. Reject invalid truncated flags, truncated samples, and non-canonical answers.
    # 2. Parse the unique final line and compare its integer with the answer.
    if type(truncated) is not bool or truncated:
        return 0.0
    if not _is_canonical_integer(answer):
        return 0.0
    value = parse_final_line(text)
    if value is None:
        return 0.0
    return float(str(value) == answer)


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Return whether a completion reached max_len without producing EOS."""
    # Pseudo-code
    # 1. Validate token IDs, EOS ID, and positive maximum length.
    # 2. Return true only when the limit is reached and EOS is absent.
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")
    if type(eos_token_id) is not int or eos_token_id < 0:
        raise ValueError("eos_token_id must be a non-negative integer")
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len must be a positive integer")
    for token_id in completion_ids:
        if type(token_id) is not int or token_id < 0:
            raise ValueError("Token IDs must be non-negative integers")
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids
