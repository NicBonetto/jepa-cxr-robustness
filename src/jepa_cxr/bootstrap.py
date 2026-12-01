"""Percentile bootstrap over test images, for confidence intervals on metrics."""

from collections.abc import Callable, Iterator

import numpy as np


def resamples(n: int, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """`n_boot` index arrays drawn with replacement from range(n)."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield rng.integers(0, n, n)


def bootstrap(
    stat: Callable[..., float], sizes: tuple[int, ...], seeds: tuple[int, ...], n_boot: int = 1000
) -> np.ndarray:
    """`stat(*idx)` on `n_boot` resamples, one index array per sample in `sizes`.

    Each sample is resampled independently with its own seed. The same size and seed give
    the same resamples, so statistics of row-aligned data computed separately are paired.
    """
    if len(sizes) != len(seeds):
        raise ValueError("One seed per sample")
    gens = [resamples(n, n_boot, s) for n, s in zip(sizes, seeds, strict=True)]
    return np.array([stat(*idx) for idx in zip(*gens, strict=True)], dtype=float)


def percentile_ci(samples, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap samples, ignoring NaN."""
    s = np.asarray(samples, dtype=float)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        raise ValueError("No finite bootstrap samples")
    tail = (1 - level) / 2 * 100
    return float(np.percentile(s, tail)), float(np.percentile(s, 100 - tail))
