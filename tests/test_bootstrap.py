import numpy as np
import pytest

from jepa_cxr.bootstrap import bootstrap, percentile_ci, resamples


def test_resamples_reproducible():
    a = list(resamples(10, 3, seed=1))
    b = list(resamples(10, 3, seed=1))
    assert len(a) == 3 and all(len(i) == 10 and i.max() < 10 for i in a)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_bootstrap_mean_ci_covers_truth():
    x = np.random.default_rng(0).normal(loc=2.0, size=500)
    lo, hi = percentile_ci(bootstrap(lambda i: x[i].mean(), (500,), (0,), 500))
    assert lo < 2.0 < hi
    assert hi - lo == pytest.approx(2 * 1.96 / np.sqrt(500), rel=0.25)


def test_same_seed_pairs_statistics():
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    y = x + 0.01 * rng.normal(size=300)
    sx = bootstrap(lambda i: x[i].mean(), (300,), (5,), 200)
    sy = bootstrap(lambda i: y[i].mean(), (300,), (5,), 200)
    lo, hi = percentile_ci(sy - sx)
    assert hi - lo < 0.01  # paired: the shared resampling noise cancels
    assert np.std(sx) > 0.03


def test_two_samples_resampled_independently():
    a, b = np.zeros(50), np.ones(80)
    seen = []

    def stat(i, j):
        seen.append((len(i), len(j)))
        return b[j].mean() - a[i].mean()

    s = bootstrap(stat, (50, 80), (0, 1), 20)
    assert seen == [(50, 80)] * 20 and np.all(s == 1)
    with pytest.raises(ValueError, match="One seed"):
        bootstrap(stat, (50, 80), (0,), 5)


def test_percentile_ci_ignores_nan():
    lo, hi = percentile_ci([np.nan, *range(101)], level=0.9)
    assert lo == pytest.approx(5.0) and hi == pytest.approx(95.0)
    with pytest.raises(ValueError, match="No finite"):
        percentile_ci([np.nan, np.nan])
