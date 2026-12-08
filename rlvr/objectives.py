"""Scalar exercises for grouped policy objectives."""

import math


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError):
        finite = False
    if not finite:
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _sample_std(values):
    """Return sample standard deviation; a sample of size <= 1 has std zero."""
    if len(values) <= 1:
        return 0.0
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Compute grouped centered advantages and the fraction of zero-std groups.

    Rewards are partitioned into consecutive groups of size G. Group means are
    always subtracted. The denominator is group std, batch std, or one for
    scales 'group', 'batch', and 'none', respectively.
    """
    # Pseudo-code
    # 1. Validate rewards, group size, scale, and epsilon.
    # 2. Center each consecutive group and compute sample standard deviations.
    # 3. Normalize by the selected scale and report the zero-std group fraction.
    if not isinstance(rewards, list):
        raise ValueError("rewards must be a list")
    if type(G) is not int or G <= 0:
        raise ValueError("G must be a positive integer")
    if not isinstance(scale, str) or scale not in {"group", "batch", "none"}:
        raise ValueError("scale must be group, batch, or none")
    epsilon = _finite_number(eps, "eps")
    if epsilon < 0:
        raise ValueError("eps must be non-negative")
    values = [_finite_number(value, "reward") for value in rewards]
    if not values:
        return [], 0.0
    if len(values) % G:
        raise ValueError("rewards length must be a multiple of G")

    batch_std = _sample_std(values) if scale == "batch" else None
    advantages = []
    zero_groups = 0
    group_count = len(values) // G

    for start in range(0, len(values), G):
        group = values[start:start + G]
        mean = math.fsum(group) / G
        group_std = _sample_std(group)
        measured_std = batch_std if scale == "batch" else group_std
        if measured_std <= 1e-8:
            zero_groups += 1

        if scale == "group":
            denominator = group_std + epsilon
        elif scale == "batch":
            denominator = batch_std + epsilon
        else:
            denominator = 1.0

        if denominator == 0:
            advantages.extend(0.0 for _ in group)
        else:
            advantages.extend((value - mean) / denominator for value in group)

    return advantages, zero_groups / group_count


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Compute the negative clipped PPO surrogate objective for one token."""
    # Pseudo-code
    # 1. Validate finite ratio, advantage, and clipping parameters.
    # 2. Clamp the ratio, take the minimum surrogate, and negate it.
    ratio_value = _finite_number(ratio, "ratio")
    advantage = _finite_number(adv, "adv")
    low = _finite_number(eps_low, "eps_low")
    high = low if eps_high is None else _finite_number(eps_high, "eps_high")
    if ratio_value < 0 or low < 0 or high < 0:
        raise ValueError("ratio and clipping epsilons must be non-negative")

    clipped = min(max(ratio_value, 1.0 - low), 1.0 + high)
    return -min(ratio_value * advantage, clipped * advantage)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]],
                   loss_type: str) -> float:
    """Aggregate masked token losses using GRPO completion means or DAPO token means."""
    # Pseudo-code
    # 1. Validate the batch, row shapes, finite losses, and binary masks.
    # 2. GRPO averages within completions then across completions.
    # 3. DAPO averages all unmasked tokens in the batch.
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token and mask must be lists")
    if len(per_token) != len(mask):
        raise ValueError("per_token and mask batch sizes must match")
    if not isinstance(loss_type, str) or loss_type not in {"grpo", "dapo"}:
        raise ValueError("loss_type must be grpo or dapo")

    completion_means = []
    total = 0.0
    token_count = 0
    for losses, token_mask in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(token_mask, list):
            raise ValueError("Each loss and mask row must be a list")
        if len(losses) != len(token_mask):
            raise ValueError("Loss and mask row lengths must match")

        kept = []
        for loss, flag in zip(losses, token_mask):
            value = _finite_number(loss, "token loss")
            if type(flag) is not int or flag not in (0, 1):
                raise ValueError("Mask values must be integer 0 or 1")
            if flag == 1:
                kept.append(value)

        if kept:
            completion_means.append(math.fsum(kept) / len(kept))
            total += math.fsum(kept)
            token_count += len(kept)
        else:
            completion_means.append(0.0)

    if loss_type == "grpo":
        return math.fsum(completion_means) / len(completion_means) if completion_means else 0.0
    return total / token_count if token_count else 0.0
