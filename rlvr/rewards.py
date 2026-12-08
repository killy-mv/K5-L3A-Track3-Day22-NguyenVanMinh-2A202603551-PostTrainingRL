"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _completion_text(completion) -> str:
    """Validate one single-message conversational completion and return content."""
    if not isinstance(completion, list) or len(completion) != 1:
        raise ValueError("Each completion must contain exactly one message")
    message = completion[0]
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("Completion message must contain string content")
    if "role" in message and not isinstance(message["role"], str):
        raise ValueError("Completion role must be a string when provided")
    return message["content"]


def _validate_token_batch(completion_ids):
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list of token lists")
    for row in completion_ids:
        if not isinstance(row, list):
            raise ValueError("Each completion_ids row must be a list")
        for token_id in row:
            if type(token_id) is not int or token_id < 0:
                raise ValueError("Token IDs must be non-negative integers")


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Return C1 correctness scores in batch order, accounting for EOS truncation.

    Required batch fields must have matching lengths. EOS IDs from eos_token_id
    and eos_token_ids are combined. If none are supplied, no EOS is considered
    present. Extra keyword arguments are ignored.
    """
    # Pseudo-code
    # 1. Validate batch lengths, conversational messages, and token IDs.
    # 2. Merge provided EOS IDs and detect truncation for each completion.
    # 3. Apply C1 verification in the original batch order.
    if not isinstance(completions, list) or not isinstance(answer, list):
        raise ValueError("completions and answer must be lists")
    _validate_token_batch(completion_ids)
    if len(completions) != len(answer) or len(completions) != len(completion_ids):
        raise ValueError("completions, answer, and completion_ids lengths must match")

    max_len = kwargs.get("max_len", 128)
    _positive_int(max_len, "max_len")

    eos_ids = set()
    single_eos = kwargs.get("eos_token_id")
    if single_eos is not None:
        if type(single_eos) is not int or single_eos < 0:
            raise ValueError("eos_token_id must be None or a non-negative integer")
        eos_ids.add(single_eos)

    multiple_eos = kwargs.get("eos_token_ids")
    if multiple_eos is not None:
        if not isinstance(multiple_eos, list):
            raise ValueError("eos_token_ids must be None or a list")
        for token_id in multiple_eos:
            if type(token_id) is not int or token_id < 0:
                raise ValueError("eos_token_ids must contain non-negative integers")
            eos_ids.add(token_id)

    scores = []
    for completion, expected, token_ids in zip(completions, answer, completion_ids):
        if not isinstance(expected, str):
            raise ValueError("Each answer must be a string")
        content = _completion_text(completion)
        truncated = len(token_ids) >= max_len and not any(
            token_id in eos_ids for token_id in token_ids
        )
        scores.append(float(verify_final_line(content, expected, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Return 0.1 for a syntactically valid C1 final line, otherwise 0.0."""
    # Pseudo-code
    # 1. Validate each conversational completion.
    # 2. Parse its final line and return 0.1 for valid format, else 0.0.
    if not isinstance(completions, list):
        raise ValueError("completions must be a list")
    scores = []
    for completion in completions:
        content = _completion_text(completion)
        scores.append(0.1 if parse_final_line(content) is not None else 0.0)
    return scores


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16,
                     **kwargs) -> list[float]:
    """Apply a linear soft penalty over the final cache tokens before max_len."""
    # Pseudo-code
    # 1. Validate max_len, cache, and all token-ID rows.
    # 2. Return zero before the cache window, then a linear penalty to -1.
    _positive_int(max_len, "max_len")
    if type(cache) is not int or not 1 <= cache <= max_len:
        raise ValueError("cache must be an integer in [1, max_len]")
    _validate_token_batch(completion_ids)

    start = max_len - cache
    scores = []
    for token_ids in completion_ids:
        length = len(token_ids)
        if length <= start:
            scores.append(0.0)
        else:
            scores.append(float(-min(1.0, (length - start) / cache)))
    return scores
