"""Aim 2: classifier performance and uncertainty across corrupted test conditions."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jepa_cxr.compare import SUMMARY_KEYS
from jepa_cxr.embeddings import load_embeddings
from jepa_cxr.extract import read_manifest
from jepa_cxr.metrics import _observed, evaluate, image_brier, performance, shift_auroc
from jepa_cxr.uncertainty import UncertaintyMethod


@dataclass(frozen=True)
class Condition:
    corruption: str
    severity: int
    path: Path

    @property
    def name(self) -> str:
        return "clean" if self.corruption == "clean" else f"{self.corruption}_s{self.severity}"


def find_files(
    manifest: str | Path,
    encoder: str,
    dataset: str,
    train: str,
    val: str,
    test: str,
    test_dataset: str | None = None,
) -> tuple[Path, Path, list[Condition]]:
    """Clean train and val paths, and every test condition (clean first) for one encoder.

    Train and val come from `dataset`, test conditions from `test_dataset` (default `dataset`).
    Raises if a clean split is missing or recorded more than once, if the files were made
    with different encoder revisions, or if one dataset's files mix seeds.
    """
    test_dataset = test_dataset or dataset
    root = Path(manifest).parent
    m = read_manifest(manifest)
    m = m[m["encoder"] == encoder]
    src, tgt = m[m["dataset"] == dataset], m[m["dataset"] == test_dataset]
    for ds, rows in ((dataset, src), (test_dataset, tgt)):
        if rows.empty:
            raise ValueError(f"No {encoder}/{ds} embeddings in {manifest}")

    def clean(rows: pd.DataFrame, ds: str, split: str) -> Path:
        rows = rows[(rows["split"] == split) & (rows["corruption"] == "clean")]
        if len(rows) != 1:
            raise ValueError(f"Expected one clean {encoder}/{ds}/{split}, got {len(rows)}")
        return root / rows.iloc[0]["path"]

    train_path, val_path = clean(src, dataset, train), clean(src, dataset, val)
    test_clean = clean(tgt, test_dataset, test)
    used = pd.concat([src[src["split"].isin([train, val])], tgt[tgt["split"] == test]])
    if used["revision"].astype(str).nunique() > 1:
        raise ValueError(f"{encoder} files mix revisions: {sorted(set(used['revision']))}")
    for ds, g in used.groupby("dataset"):
        if g["seed"].astype(str).nunique() > 1:
            raise ValueError(f"{encoder}/{ds} files mix seeds: {sorted(set(g['seed']))}")

    corrupted = tgt[(tgt["split"] == test) & (tgt["corruption"] != "clean")]
    conditions = [Condition("clean", 0, test_clean)] + [
        Condition(r["corruption"], int(r["severity"]), root / r["path"])
        for _, r in corrupted.sort_values(["corruption", "severity"]).iterrows()
    ]
    return train_path, val_path, conditions


def load_split(path: str | Path, labels: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Embeddings and their label rows, in file order. Raises if any image has no labels."""
    ids, X = load_embeddings(path)
    missing = pd.Index(ids).difference(labels.index)
    if len(missing):
        raise ValueError(f"{len(missing)} images in {path} have no labels, e.g. {missing[0]}")
    return X, labels.loc[ids]


def referral_threshold(uncertainty, rate: float) -> float:
    """Uncertainty above which a fraction `rate` of cases is referred."""
    if not 0 < rate < 1:
        raise ValueError(f"rate must be in (0, 1), got {rate}")
    return float(np.quantile(np.asarray(uncertainty, dtype=float), 1 - rate))


def fixed_threshold_referral(loss, uncertainty, threshold: float) -> tuple[float, float]:
    """(fraction referred, mean loss on the cases kept) for a fixed uncertainty threshold.

    Images with no observed labels are left out of both. Loss is NaN if nothing is kept.
    """
    loss, uncertainty = _observed(loss, uncertainty)
    refer = uncertainty > threshold
    kept = loss[~refer]
    return float(refer.mean()), float(kept.mean()) if len(kept) else float("nan")


def run_sweep(
    methods: list[UncertaintyMethod],
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    conditions: list[Condition],
    load_test,
    referral_rates: tuple[float, ...] = (0.1, 0.2),
) -> pd.DataFrame:
    """Fit each method once on clean data, then evaluate it on every test condition.

    `load_test(condition)` returns (X, Y). Conditions are loaded one at a time so the whole
    grid never sits in memory. Referral thresholds are set on clean validation uncertainty
    (one per rate) and held fixed across conditions, as a deployed system would; the
    `referred@r` columns show how the referral rate drifts under corruption.
    """
    thresholds = {}
    for method in methods:
        method.fit(*train, *val)
        _, unc_val = method.predict(val[0])
        thresholds[method.name] = {r: referral_threshold(unc_val, r) for r in referral_rates}

    if conditions[0].corruption != "clean":
        raise ValueError("The first condition must be the clean test set")
    rows, clean_unc = [], {}
    for cond in conditions:
        X, Y = load_test(cond)
        for method in methods:
            probs, unc = method.predict(X)
            clean_unc.setdefault(method.name, unc)
            res = evaluate(Y, probs, unc)
            row = {"method": method.name, "corruption": cond.corruption,
                   "severity": cond.severity, "n_images": len(X)}  # fmt: skip
            row |= {k: res[k] for k in SUMMARY_KEYS}
            row["shift_auroc"] = shift_auroc(clean_unc[method.name], unc)
            loss = image_brier(Y, probs)
            for r, t in thresholds[method.name].items():
                row[f"referred@{r:g}"], row[f"kept_brier@{r:g}"] = fixed_threshold_referral(
                    loss, unc, t
                )
            rows.append(row)
    return pd.DataFrame(rows)


def dataset_shift(
    methods: list[UncertaintyMethod],
    source: tuple[np.ndarray, np.ndarray],
    target: tuple[np.ndarray, np.ndarray],
) -> pd.DataFrame:
    """Per fitted method: macro AUROC on clean source and target test sets, and how well its
    uncertainty separates target images from source ones (`dataset_shift_auroc`)."""
    rows = []
    for method in methods:
        p_src, u_src = method.predict(source[0])
        p_tgt, u_tgt = method.predict(target[0])
        rows.append({
            "method": method.name,
            "source_macro_auroc": performance(source[1], p_src)["macro_auroc"],
            "target_macro_auroc": performance(target[1], p_tgt)["macro_auroc"],
            "dataset_shift_auroc": shift_auroc(u_src, u_tgt),
        })  # fmt: skip
    return pd.DataFrame(rows)


PLOT_METRICS = ("macro_auroc", "ece", "aurc", "loss_spearman", "shift_auroc", "referred@0.2")


def plot_sweep(table: pd.DataFrame, metrics=PLOT_METRICS, title: str = ""):
    """One column per corruption, one row per metric, one line per method.

    The clean result is drawn at severity 0 on every panel.
    """
    import matplotlib.pyplot as plt

    metrics = [m for m in metrics if m in table.columns]
    clean = table[table["corruption"] == "clean"]
    corruptions = sorted(set(table["corruption"]) - {"clean"})
    fig, axes = plt.subplots(
        len(metrics), len(corruptions), squeeze=False, sharey="row",
        figsize=(3.2 * len(corruptions), 2.6 * len(metrics)),
    )  # fmt: skip
    for j, corr in enumerate(corruptions):
        sub = pd.concat([clean, table[table["corruption"] == corr]])
        for i, metric in enumerate(metrics):
            ax = axes[i, j]
            for method, g in sub.groupby("method", sort=True):
                g = g.sort_values("severity")
                ax.plot(g["severity"], g[metric], marker="o", ms=3, label=method)
            ax.set_xticks(range(0, 6))
            if i == 0:
                ax.set_title(corr)
            if i == len(metrics) - 1:
                ax.set_xlabel("severity")
            if j == 0:
                ax.set_ylabel(metric)
    axes[0, -1].legend(fontsize=7)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
