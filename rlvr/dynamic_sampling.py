"""Online Dynamic Sampling for DAPO as a pure-Python batch planner.

The GPU trainer delegates its per-rollout batch decisions to this module.
Keeping the planner independent of tensors lets it be tested on CPU.
"""

import math


def _finite_real(value, name: str) -> float:
    """Validate a finite int/float (excluding bool) and return it as float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must be a finite real number") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _validate_tol(tol: float) -> float:
    value = _finite_real(tol, "tol")
    if value < 0:
        raise ValueError("tol must be non-negative")
    return value


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Return whether a reward group contains a learnable reward difference.

    rewards must be a list of at least two finite real numbers and tol must
    be finite and non-negative. bool values are rejected. A group has signal
    exactly when max(rewards) - min(rewards) is greater than tol.
    """
    # Pseudo-code
    # 1. Validate rewards (list, at least two finite numeric values, no bool).
    # 2. Validate tol as a finite non-negative number.
    # 3. Return whether the reward range exceeds tol.
    if not isinstance(rewards, list) or len(rewards) < 2:
        raise ValueError("rewards must be a list containing at least two values")
    values = [_finite_real(value, "reward") for value in rewards]
    tolerance = _validate_tol(tol)
    return max(values) - min(values) > tolerance


class DynamicSampler:
    """Collect signal groups until need is met or max_rounds have been used.

    need and max_rounds must be positive integers (bool is rejected), while
    tol follows is_signal_group. Signal groups are preferred; zero-std groups
    are retained as fallback entries in case the round limit is reached.
    """

    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        # Pseudo-code
        # 1. Validate need, max_rounds, and tol.
        # 2. Save configuration and initialize round/group counters.
        # 3. Initialize ordered signal and zero-std fallback collections.
        if type(need) is not int or need <= 0:
            raise ValueError("need must be a positive integer")
        if type(max_rounds) is not int or max_rounds <= 0:
            raise ValueError("max_rounds must be a positive integer")
        tolerance = _validate_tol(tol)

        self.need = need
        self.max_rounds = max_rounds
        self.tol = tolerance
        self.rounds = 0
        self.groups_generated = 0
        self._kept: list[int] = []
        self._spare: list[int] = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Accept one rollout round and return newly retained global indices.

        Group indices increase continuously across rounds. Signal groups are
        retained in arrival order until need is reached; zero-std groups are
        saved as fallbacks. An empty list is a valid round. Calling offer
        after done() raises RuntimeError.
        """
        # Pseudo-code
        # 1. Reject calls after done() and validate the complete round.
        # 2. Assign global indices using groups_generated as the round offset.
        # 3. Keep signal groups up to need and save zero-std groups as spares.
        # 4. Advance counters and return indices retained in this round.
        if self.done():
            raise RuntimeError("cannot offer groups after sampling is done")
        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards must be a list")

        # Validate all groups before changing sampler state.
        signals = [is_signal_group(group, self.tol) for group in group_rewards]
        start_index = self.groups_generated
        selected = []
        for offset, has_signal in enumerate(signals):
            index = start_index + offset
            if has_signal:
                if len(self._kept) < self.need:
                    self._kept.append(index)
                    selected.append(index)
            else:
                self._spare.append(index)

        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return selected

    def done(self) -> bool:
        """Return True after enough signal groups or the final allowed round."""
        # Stop once the required number of signal groups is collected, or once
        # the configured number of rollout rounds has been consumed.
        return len(self._kept) >= self.need or self.rounds >= self.max_rounds

    def missing(self) -> int:
        """Return the non-negative number of signal groups still required."""
        # The number cannot become negative because no more than need groups
        # are ever added to _kept.
        return max(0, self.need - len(self._kept))

    def take(self) -> dict:
        """Return the batch plan after done(), filling from zero-std groups.

        The returned lists and dictionary are new objects. If too few groups
        were generated, the plan may contain fewer than need total entries.
        """
        # Pseudo-code
        # 1. Require done() before producing a batch plan.
        # 2. Fill any remaining slots from zero-std groups in arrival order.
        # 3. Return a fresh plan and the fraction of signal groups collected.
        if not self.done():
            raise RuntimeError("cannot take a plan before sampling is done")
        filled = self._spare[:self.missing()]
        return {
            "kept": list(self._kept),
            "filled": list(filled),
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": len(self._kept) / self.need,
        }
