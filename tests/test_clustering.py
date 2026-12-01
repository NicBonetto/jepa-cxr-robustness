import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from jepa_cxr.clustering import (
    chance_purity,
    clustering_table,
    dataset_auroc,
    knn_purity,
    load_clean,
    plot_umap,
    single_label,
)
from jepa_cxr.embeddings import save_embeddings
from jepa_cxr.extract import record


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _blobs(rng, n=40, dim=8, sep=10.0):
    a = rng.normal(size=(n, dim))
    b = rng.normal(size=(n, dim))
    a[:, 0] += sep
    b[:, 1] += sep
    return np.vstack([a, b]), np.array(["a"] * n + ["b"] * n)


def test_knn_purity_separated_vs_random(rng):
    emb, g = _blobs(rng)
    assert knn_purity(emb, g, k=5) == pytest.approx(1.0)
    noise = rng.normal(size=emb.shape)
    assert abs(knn_purity(noise, g, k=5) - chance_purity(g)) < 0.15


def test_chance_purity():
    assert chance_purity(["a", "a", "b", "b"]) == pytest.approx(1 / 3)
    assert chance_purity(["a"] * 5) == pytest.approx(1.0)


def test_single_label():
    labels = pd.DataFrame(
        {"Edema": [1, 1, 0, 0, np.nan], "No Finding": [0, 1, 1, 0, 1]},
        index=["i0", "i1", "i2", "i3", "i4"],
    )
    s = single_label(labels)
    assert s.to_dict() == {"i0": "Edema", "i2": "No Finding"}


def test_dataset_auroc(rng):
    emb, g = _blobs(rng)
    assert dataset_auroc(emb, g) > 0.99
    assert dataset_auroc(rng.normal(size=emb.shape), g) < 0.75
    with pytest.raises(ValueError, match="two groups"):
        dataset_auroc(emb, np.array(["a", "b", "c"] * 26 + ["a", "b"]))


def test_clustering_table(rng):
    emb, ds = _blobs(rng)
    labels = pd.DataFrame(
        {"Edema": np.tile([1, 0], 40), "No Finding": np.tile([0, 1], 40)}, dtype=float
    )
    t = clustering_table(emb, ds, labels, k=5)
    assert list(t["grouping"]) == ["dataset", "diagnosis", "diagnosis", "diagnosis"]
    assert list(t["subset"]) == ["all", "all", "a", "b"]
    row = t.iloc[0]
    assert row["knn_purity"] == pytest.approx(1.0) and row["dataset_auroc"] > 0.99
    assert t.loc[2, "n"] == 40 and t.loc[2, "n_groups"] == 2
    assert np.isnan(t.loc[1, "dataset_auroc"])


def _write(tmp_path, enc, ds, split, ids, emb, revision="r1"):
    meta = dict(encoder=enc, revision=revision, dataset=ds, split=split, corruption="clean",
                severity=0, seed=0)  # fmt: skip
    path = tmp_path / enc / ds / split / "clean.parquet"
    save_embeddings(path, ids, emb, **meta)
    record(tmp_path / "manifest.csv", path, emb, **meta)


def test_load_clean_balances_and_centers(tmp_path, rng):
    _write(tmp_path, "e", "cx", "train", [f"t{i}" for i in range(30)], np.full((30, 4), 5.0))
    _write(tmp_path, "e", "cx", "test", [f"c{i}" for i in range(50)], rng.normal(size=(50, 4)))
    _write(tmp_path, "e", "iu", "test", [f"u{i}" for i in range(20)], rng.normal(size=(20, 4)))
    m = tmp_path / "manifest.csv"
    center = {"dataset": "cx", "split": "train"}
    ids, emb, ds = load_clean(m, "e", ["cx", "iu"], "test", None, center)
    assert emb.shape == (40, 4) and (ds == "cx").sum() == 20 and (ds == "iu").sum() == 20
    assert emb.mean() < -4  # train mean of 5 subtracted
    assert len(set(ids)) == 40
    again, _, _ = load_clean(m, "e", ["cx", "iu"], "test", None, center)
    assert list(again) == list(ids)
    with pytest.raises(ValueError, match="fewer than"):
        load_clean(m, "e", ["cx", "iu"], "test", 30)


def test_load_clean_checks_revision(tmp_path, rng):
    _write(tmp_path, "e", "cx", "test", ["c0", "c1"], rng.normal(size=(2, 4)))
    _write(tmp_path, "e", "iu", "test", ["u0", "u1"], rng.normal(size=(2, 4)), revision="r2")
    with pytest.raises(ValueError, match="mix revisions"):
        load_clean(tmp_path / "manifest.csv", "e", ["cx", "iu"], "test", None)


def test_plot_umap(rng):
    xy = rng.normal(size=(6, 2))
    ds = np.array(["a", "a", "a", "b", "b", "b"])
    dx = np.array(["Edema", None, "No Finding", None, "Edema", None], dtype=object)
    fig = plot_umap({"e1": xy, "e2": xy}, {"e1": ds, "e2": ds}, {"e1": dx, "e2": dx})
    assert len(fig.axes) == 4
