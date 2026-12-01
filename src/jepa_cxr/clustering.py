"""Aim 1: do clean embeddings group by dataset or by diagnosis?"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from jepa_cxr.embeddings import load_embeddings
from jepa_cxr.extract import read_manifest
from jepa_cxr.stability import _clean_row, neighbours


def knn_purity(emb: np.ndarray, groups, k: int = 10) -> float:
    """Mean fraction of each row's k cosine neighbours that share its group."""
    g = np.asarray(groups)
    idx, _ = neighbours(emb, k)
    return float((g[idx] == g[:, None]).mean())


def chance_purity(groups) -> float:
    """Expected knn_purity if neighbours were drawn at random from the other rows."""
    n = np.unique(np.asarray(groups), return_counts=True)[1].astype(float)
    return float((n * (n - 1)).sum() / (n.sum() * (n.sum() - 1)))


def single_label(labels: pd.DataFrame) -> pd.Series:
    """Name of the one positive label, for rows with exactly one positive and no missing labels."""
    keep = (labels == 1).sum(axis=1).eq(1) & labels.notna().all(axis=1)
    return labels[keep].eq(1).idxmax(axis=1)


def dataset_auroc(emb: np.ndarray, groups, seed: int = 0, folds: int = 5) -> float:
    """Cross-validated AUROC of a logistic regression telling two groups apart."""
    g = np.asarray(groups)
    classes = np.unique(g)
    if len(classes) != 2:
        raise ValueError(f"Need exactly two groups, got {list(classes)}")
    y = (g == classes[1]).astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    p = cross_val_predict(model, emb, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def grouping_scores(emb: np.ndarray, groups, k: int = 10) -> dict:
    """kNN purity, its chance level and cosine silhouette for one grouping."""
    g = np.asarray(groups)
    return {
        "n": len(g),
        "n_groups": len(np.unique(g)),
        "knn_purity": knn_purity(emb, g, k),
        "chance_purity": chance_purity(g),
        "silhouette": float(silhouette_score(emb, g, metric="cosine")),
    }


def load_clean(
    manifest: str | Path,
    encoder: str,
    datasets: list[str],
    split: str,
    per_dataset: int | None,
    center: dict | None = None,
    seed: int = 0,
) -> tuple[pd.Index, np.ndarray, np.ndarray]:
    """Clean embeddings of `split` for each dataset, subsampled to `per_dataset` rows each.

    `per_dataset` None means the size of the smallest dataset. `center` ({dataset, split})
    names the clean file whose mean is subtracted. Returns ids, embeddings and dataset names.
    """
    root = Path(manifest).parent
    m = read_manifest(manifest)
    rows = {ds: _clean_row(m, encoder, ds, split) for ds in datasets}
    c_row = _clean_row(m, encoder, center["dataset"], center["split"]) if center else None
    revs = {str(r["revision"]) for r in [*rows.values(), *([c_row] if center else [])]}
    if len(revs) > 1:
        raise ValueError(f"{encoder} files mix revisions: {sorted(revs)}")
    loaded = {ds: load_embeddings(root / r["path"]) for ds, r in rows.items()}
    n = per_dataset or min(len(ids) for ids, _ in loaded.values())
    rng = np.random.default_rng(seed)
    ids, embs, names = [], [], []
    for ds, (i, e) in loaded.items():
        if n > len(i):
            raise ValueError(f"{encoder}/{ds}/{split} has {len(i)} rows, fewer than {n}")
        pick = np.sort(rng.choice(len(i), n, replace=False))
        ids += [i[j] for j in pick]
        embs.append(e[pick])
        names += [ds] * n
    emb = np.concatenate(embs)
    if center:
        emb = emb - load_embeddings(root / c_row["path"])[1].mean(axis=0)
    return pd.Index(ids), emb, np.array(names)


def clustering_table(
    emb: np.ndarray, datasets, labels: pd.DataFrame, k: int = 10, seed: int = 0
) -> pd.DataFrame:
    """Scores for grouping by dataset, and by diagnosis pooled and within each dataset.

    Diagnosis uses only rows with exactly one positive label. `labels` is row-aligned to `emb`.
    """
    ds = np.asarray(datasets)
    rows = [
        {"grouping": "dataset", "subset": "all"}
        | grouping_scores(emb, ds, k)
        | {"dataset_auroc": dataset_auroc(emb, ds, seed)}
    ]
    diag = single_label(labels.reset_index(drop=True))
    pos = diag.index.to_numpy()
    rows.append({"grouping": "diagnosis", "subset": "all"} | grouping_scores(emb[pos], diag, k))
    for name in np.unique(ds):
        sel = pos[ds[pos] == name]
        rows.append(
            {"grouping": "diagnosis", "subset": name} | grouping_scores(emb[sel], diag.loc[sel], k)
        )
    return pd.DataFrame(rows)


def plot_umap(coords: dict, datasets: dict, diagnosis: dict):
    """One row per encoder: 2-D points coloured by dataset, then by single-label diagnosis.

    Each dict is keyed by encoder. `diagnosis` holds a label name or None per point.
    """
    import matplotlib.pyplot as plt

    encs = list(coords)
    fig, axes = plt.subplots(len(encs), 2, figsize=(11, 5 * len(encs)), squeeze=False)
    for (a_ds, a_dx), enc in zip(axes, encs, strict=True):
        xy, ds = coords[enc], np.asarray(datasets[enc])
        dx = pd.Series(diagnosis[enc])
        for name in np.unique(ds):
            s = ds == name
            a_ds.scatter(xy[s, 0], xy[s, 1], s=2, alpha=0.4, label=name)
        has = dx.notna().to_numpy()
        a_dx.scatter(xy[~has, 0], xy[~has, 1], s=1, c="lightgrey", alpha=0.3)
        for name in sorted(dx[has].unique()):
            s = (dx == name).to_numpy()
            a_dx.scatter(xy[s, 0], xy[s, 1], s=3, alpha=0.6, label=name)
        a_ds.set_title(f"{enc} · by dataset")
        a_dx.set_title(f"{enc} · by diagnosis (single-label images)")
        for ax in (a_ds, a_dx):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.legend(fontsize=7, markerscale=4)
    fig.tight_layout()
    return fig
