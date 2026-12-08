"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Return the pass@k estimate.

    n, c, and k must be integers (bool is not accepted). Require 1 <= k <= n
    and 0 <= c <= n; invalid values raise ValueError. Return one minus the
    probability of drawing k incorrect samples without replacement from n
    samples with c correct answers. That probability is zero when n-c < k.
    The result is a float. For example, n=4, c=2, k=2 gives 5/6.
    """
    # Pseudo-code
    # 1. Validate the domain; raise ValueError on invalid input.
    # 2. If n - c < k, return 1.0.
    # 3. Return 1 - C(n - c, k) / C(n, k), using math.comb.
    if any(type(value) is not int for value in (n, c, k)):
        raise ValueError("n, c and k must be integers; bool is not accepted.")
    if n < 1 or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Require n >= 1, 1 <= k <= n and 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Return (mean(a-b), lower 95% bound, upper 95% bound).

    The three dictionaries must have the same nonempty set of string IDs.
    Values in a and b must be finite numbers; families must contain nonempty
    family names. iters is a positive int and seed is an int; bool is not
    accepted for numeric parameters. Invalid inputs raise ValueError.
    Sort families and IDs lexicographically. In every iteration, use one
    random.Random(seed), and for each family with m IDs draw m times with
    replacement via randrange(m), pairing the same IDs for a and b. Average
    sampled deltas across all drawn IDs, so families contribute in proportion
    to their ID counts. The point estimate uses the original pairs, not the
    mean of bootstrap iterations.
    Sort iteration means and use zero-based indices ceil(p*iters)-1 for
    p=0.025 and 0.975; do not interpolate or round. With 2000 iterations,
    the indices are 49 and 1949. If all deltas are 0.25, all outputs are 0.25.
    """
    # Pseudo-code
    # 1. Validate the three dictionaries have the same nonempty ID set.
    # 2. Compute delta[id] = a[id] - b[id], grouped by sorted family and ID.
    # 3. Create random.Random(seed).
    # 4. Per iteration, draw m IDs with replacement within each family,
    #    then average all sampled deltas.
    # 5. Sort iteration means; select ceil(p * iters) - 1 for p=0.025, 0.975.
    # 6. Return (original mean delta, lower percentile, upper percentile).
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b and families must be dictionaries.")
    ids = set(a)
    if not ids or ids != set(b) or ids != set(families):
        raise ValueError("The three dictionaries must have the same nonempty ID set.")
    if any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise ValueError("IDs must be nonempty strings.")
    if type(iters) is not int or iters <= 0 or type(seed) is not int:
        raise ValueError("iters must be a positive int and seed must be an int.")
    for task_id in ids:
        for value in (a[task_id], b[task_id]):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("a and b must contain finite numbers.")
        if not isinstance(families[task_id], str) or not families[task_id]:
            raise ValueError("Family names must be nonempty strings.")
    deltas = {task_id: float(a[task_id]) - float(b[task_id]) for task_id in ids}
    grouped = {}
    for task_id in sorted(ids):
        grouped.setdefault(families[task_id], []).append(task_id)
    estimate = sum(deltas[task_id] for task_id in sorted(ids)) / len(ids)
    rng = random.Random(seed)
    draws = []
    for _ in range(iters):
        sampled = []
        for family in sorted(grouped):
            family_ids = grouped[family]
            count = len(family_ids)
            sampled.extend(deltas[family_ids[rng.randrange(count)]] for _ in range(count))
        draws.append(sum(sampled) / len(sampled))
    draws.sort()
    lower_index = math.ceil(0.025 * iters) - 1
    upper_index = math.ceil(0.975 * iters) - 1
    return float(estimate), float(draws[lower_index]), float(draws[upper_index])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Aggregate scored completions by checkpoint and family.

    Each row has nonempty string checkpoint, family and id; nonnegative int
    sample_idx; bool greedy/formatted/truncated; int correct equal to 0 or 1;
    and nonnegative int length. Each checkpoint-ID pair has one family, at
    least one non-greedy sample, and exactly one greedy sample. sample_idx
    is unique within the pair. k_list is a sequence of unique positive ints,
    each no larger than the non-greedy sample count of every pair. Invalid
    schemas or values raise ValueError. Empty rows return {}.
    Return checkpoints sorted by name. Each checkpoint has pass_at_<k>
    (unweighted mean of per-ID pass@k over non-greedy samples), greedy_accuracy
    (mean correct on greedy samples), format_rate, truncation_rate and
    mean_length (mean across every row, including greedy), plus by_family.
    by_family is sorted by family and uses the same numeric keys per family.
    Do not round. With four non-greedy samples, two correct and one correct
    greedy sample, pass_at_1=0.5, pass_at_4=1.0 and greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Validate schema and domains; return {} for empty rows.
    # 2. Group by checkpoint. For each checkpoint and family:
    #    - For each ID, compute pass_at_k from non-greedy samples, then average.
    #    - Compute greedy_accuracy over greedy rows.
    #    - Compute format_rate, truncation_rate and mean_length over all rows.
    if not isinstance(rows, list):
        raise ValueError("rows must be a list.")
    if not rows:
        return {}
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list must be a nonempty sequence of positive ints.")
    if any(type(k) is not int or k <= 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list must contain unique positive integers.")

    groups = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every row must be a dictionary.")
        for key in ("checkpoint", "family", "id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{key} must be a nonempty string.")
        if type(row.get("sample_idx")) is not int or row["sample_idx"] < 0:
            raise ValueError("sample_idx must be a nonnegative int.")
        for key in ("greedy", "formatted", "truncated"):
            if type(row.get(key)) is not bool:
                raise ValueError(f"{key} must be bool.")
        if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
            raise ValueError("correct must be int 0 or 1.")
        if type(row.get("length")) is not int or row["length"] < 0:
            raise ValueError("length must be a nonnegative int.")

        key = (row["checkpoint"], row["id"])
        group = groups.setdefault(key, {"family": row["family"], "rows": [], "indices": set()})
        if group["family"] != row["family"]:
            raise ValueError("One ID cannot belong to multiple families within a checkpoint.")
        if row["sample_idx"] in group["indices"]:
            raise ValueError("sample_idx is duplicated within a checkpoint-ID pair.")
        group["indices"].add(row["sample_idx"])
        group["rows"].append(row)

    for group in groups.values():
        greedy_count = sum(row["greedy"] for row in group["rows"])
        sample_count = sum(not row["greedy"] for row in group["rows"])
        if greedy_count != 1 or sample_count < 1:
            raise ValueError("Each checkpoint-ID pair needs one greedy and at least one sampled row.")
        if any(k > sample_count for k in k_list):
            raise ValueError("k cannot exceed the non-greedy sample count of any pair.")

    def summarize_subset(subset, subset_groups):
        metrics = {}
        for k in k_list:
            per_id = []
            for group in subset_groups:
                samples = [row for row in group["rows"] if not row["greedy"]]
                correct_count = sum(row["correct"] for row in samples)
                per_id.append(pass_at_k(len(samples), correct_count, k))
            metrics[f"pass_at_{k}"] = sum(per_id) / len(per_id)
        greedy_rows = [row for row in subset if row["greedy"]]
        metrics["greedy_accuracy"] = sum(row["correct"] for row in greedy_rows) / len(greedy_rows)
        count = len(subset)
        metrics["format_rate"] = sum(row["formatted"] for row in subset) / count
        metrics["truncation_rate"] = sum(row["truncated"] for row in subset) / count
        metrics["mean_length"] = sum(row["length"] for row in subset) / count
        return metrics

    result = {}
    for checkpoint in sorted({name for name, _ in groups}):
        checkpoint_groups = [groups[key] for key in sorted(groups) if key[0] == checkpoint]
        checkpoint_rows = [row for group in checkpoint_groups for row in group["rows"]]
        summary = summarize_subset(checkpoint_rows, checkpoint_groups)
        summary["by_family"] = {}
        for family in sorted({group["family"] for group in checkpoint_groups}):
            family_groups = [group for group in checkpoint_groups if group["family"] == family]
            family_rows = [row for group in family_groups for row in group["rows"]]
            summary["by_family"][family] = summarize_subset(family_rows, family_groups)
        result[checkpoint] = summary
    return result
