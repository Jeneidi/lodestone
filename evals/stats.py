"""Statistical utilities for comparing retrieval system configurations.

Queries from the same source paragraph can be correlated. Resample whole
paragraphs for confidence intervals and flip one sign per paragraph for
paired comparisons. Without group labels each query is its own unit.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Bootstrap confidence interval
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    groups: Sequence[str] | None = None,
) -> tuple[float, float, float]:
    """Compute a percentile bootstrap confidence interval over per-query values.

    Draw groups with replacement. Divide each draw's total score by its
    question count so larger groups retain their weight in the query mean.
    Return the observed mean and the two percentile bounds.

    Parameters
    ----------
    values:
        Per-query metric scores (e.g. one AP value per query).
    n_resamples:
        Number of bootstrap samples to draw.
    confidence:
        Desired confidence level, e.g. 0.95 for a 95 % CI.
    seed:
        NumPy random seed for reproducibility.
    groups:
        Optional source label for each question, in score order.

    Returns
    -------
    tuple[float, float, float]
        ``(mean, lo, hi)`` where ``mean`` is the sample mean of ``values``
        and ``[lo, hi]`` is the percentile bootstrap CI.

    Edge cases
    ----------
    * Single value → lo == hi == mean (CI collapses).
    * All identical values → lo == hi == mean.
    * Empty ``values`` → returns (0.0, 0.0, 0.0).

    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0

    mean_val = float(np.mean(arr))

    rng = np.random.default_rng(seed)
    if groups is None:
        totals, counts = arr, np.ones(arr.size, dtype=int)
    else:
        _, labels, counts = np.unique(groups, return_inverse=True, return_counts=True)
        totals = np.bincount(labels, weights=arr)
    n = len(counts)
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = totals[indices].sum(axis=1) / counts[indices].sum(axis=1)

    alpha = (1.0 - confidence) / 2.0
    lo = float(np.percentile(boot_means, alpha * 100.0))
    hi = float(np.percentile(boot_means, (1.0 - alpha) * 100.0))
    return mean_val, lo, hi


# ---------------------------------------------------------------------------
# Paired permutation test
# ---------------------------------------------------------------------------


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    n_permutations: int = 10_000,
    seed: int = 42,
    groups: Sequence[str] | None = None,
) -> float:
    """Two-sided paired permutation test for mean(a) == mean(b).

    Swap the two systems within each group under the null of exchangeability.
    Summing differences per group preserves the query weights. The denominator
    is constant across permutations so it cancels in the two-sided comparison.

    Parameters
    ----------
    a:
        Per-query scores for system A (must have same length as ``b``).
    b:
        Per-query scores for system B.
    n_permutations:
        Number of random sign-flip permutations.
    seed:
        NumPy random seed for reproducibility.
    groups:
        Optional source label for each question, in score order.

    Returns
    -------
    float
        Two-sided p-value in (0.0, 1.0].

    Raises
    ------
    ValueError
        If ``a`` and ``b`` have different lengths or are empty.

    Edge cases
    ----------
    * Identical sequences (a == b) → d is all zeros → p ≈ 1.0.

    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.size == 0 or b_arr.size == 0:
        raise ValueError("paired_permutation_test requires non-empty sequences.")
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"a and b must have the same length; got {a_arr.size} vs {b_arr.size}.")

    d = a_arr - b_arr
    if groups is not None:
        _, labels = np.unique(groups, return_inverse=True)
        d = np.bincount(labels, weights=d)
    n = d.size
    t_obs = abs(d.mean())

    rng = np.random.default_rng(seed)
    # Matrix of ±1 sign flips: shape (n_permutations, n)
    # rng.integers(0, 2, ...) gives 0/1; 2*x - 1 maps to ±1
    signs = 2 * rng.integers(0, 2, size=(n_permutations, n), dtype=np.int8) - 1
    # Permuted means: shape (n_permutations,)
    perm_means = (signs * d).mean(axis=1)

    p_value = float(np.mean(np.abs(perm_means) >= t_obs))
    # Ensure p-value is never exactly 0 (use 1/n_permutations as floor)
    return max(p_value, 1.0 / n_permutations)


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------


def summarize(values: Sequence[float]) -> dict[str, float]:
    """Compute summary statistics for a sequence of per-query metric values.

    Parameters
    ----------
    values:
        Sequence of floats (e.g. per-query AP or nDCG values).

    Returns
    -------
    dict[str, float]
        Dictionary with keys:

        * ``"mean"``  — arithmetic mean.
        * ``"std"``   — population standard deviation (ddof=0).
        * ``"p50"``   — 50th percentile (median).
        * ``"p95"``   — 95th percentile.

        All values are 0.0 for an empty input.

    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "p50": 0.0, "p95": 0.0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
    }
