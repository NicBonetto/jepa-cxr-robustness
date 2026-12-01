"""Compare clean-trained vs. mild-corruption-augmented linear probes on existing Parquet embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from jepa_cxr.chexpert import CHEXPERT_LABELS, read_chexpert_csv, split_by_patient
from jepa_cxr.classifiers import fit_logistic, fit_temperature, nll, select_l2
from jepa_cxr.metrics import ece, performance

DEFAULT_CORRUPTIONS = [
    "contrast",
    "gaussian_blur",
    "gaussian_noise",
    "jpeg",
    "poisson",
]
DEFAULT_EVAL_SEVERITIES = [1, 2, 3, 4, 5]
DEFAULT_TRAIN_SEVERITIES = [1, 2]


def find_parquet(
    emb_dir: Path,
    encoder: str,
    dataset: str,
    split: str,
    corruption: str,
    severity: int,
) -> Path:
    split_dir = emb_dir / encoder / dataset / split
    filename = "clean.parquet" if corruption == "clean" else f"{corruption}_s{severity}.parquet"
    path = split_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Could not find existing embedding: {path}")
    return path


def load_embeddings_df(path: Path) -> pd.DataFrame:
    """Read only image_id and embedding columns from a Parquet file, indexed by image_id."""
    df = pd.read_parquet(path, columns=["image_id", "embedding"])
    return df.drop_duplicates(subset="image_id").set_index("image_id")


def to_matrix(df: pd.DataFrame, image_ids: pd.Index) -> np.ndarray:
    """Align embeddings to image_ids and stack into a 2D float32 array (N, D)."""
    aligned = df.loc[image_ids, "embedding"]
    return np.vstack(aligned.to_numpy()).astype(np.float32)


def evaluate_head(head, X: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    probs = head.predict_proba(X)
    return {
        "macro_auroc": float(performance(Y, probs)["macro_auroc"]),
        "nll": float(nll(head, X, Y)),
        "ece": float(ece(Y, probs)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean vs. corruption-augmented linear probe using existing Parquet embeddings."
    )
    parser.add_argument("--encoder", required=True, help="Encoder name (e.g. radjepa)")
    parser.add_argument("--dataset", default="chexpert", help="Dataset name (default: chexpert)")
    parser.add_argument("--labels-csv", type=Path, required=True, help="Path to CheXpert CSV (e.g. train.csv)")
    parser.add_argument("--emb-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--source-split", default="test", help="Embedding subfolder containing clean + corrupted parquets")
    parser.add_argument("--corruptions", nargs="+", default=DEFAULT_CORRUPTIONS)
    parser.add_argument("--severities", nargs="+", type=int, default=DEFAULT_EVAL_SEVERITIES, help="Severities to evaluate on")
    parser.add_argument("--train-severities", nargs="+", type=int, default=DEFAULT_TRAIN_SEVERITIES, help="Severities to include in augmented training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("results/augmentation_probe"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_sev_set = set(args.train_severities)

    # 1. Load CheXpert labels (indexed by image_id, with patient_id column)
    labels_df = read_chexpert_csv(args.labels_csv, frontal_only=False)

    # 2. Load clean embeddings and intersect with available labels
    clean_path = find_parquet(args.emb_dir, args.encoder, args.dataset, args.source_split, "clean", 0)
    clean_df = load_embeddings_df(clean_path)

    common_ids = clean_df.index.intersection(labels_df.index)
    if len(common_ids) == 0:
        raise ValueError(
            f"No overlapping image_ids between {clean_path} and {args.labels_csv}."
        )

    X_clean = to_matrix(clean_df, common_ids)
    Y = labels_df.loc[common_ids, list(CHEXPERT_LABELS)].to_numpy(dtype=float)
    patients = labels_df.loc[common_ids, "patient_id"]

    # 3. Leak-free in-memory patient split (60% train / 20% val / 20% test)
    split = split_by_patient(patients, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=args.seed)
    tr = (split == "train").to_numpy()
    va = (split == "val").to_numpy()
    te = (split == "test").to_numpy()

    print(
        f"Loaded {clean_path} | N={len(common_ids)}, D={X_clean.shape[1]} | "
        f"train={tr.sum()}, val={va.sum()}, test={te.sum()}"
    )

    # 4. Load all corrupted embeddings aligned to common_ids
    corrupted: dict[tuple[str, int], np.ndarray] = {}
    for corr in args.corruptions:
        for sev in args.severities:
            p = find_parquet(args.emb_dir, args.encoder, args.dataset, args.source_split, corr, sev)
            corrupted[(corr, sev)] = to_matrix(load_embeddings_df(p), common_ids)

    # 5. Train & calibrate Probe A (clean-only)
    l2_clean = select_l2(X_clean[tr], Y[tr], X_clean[va], Y[va])
    head_clean = fit_logistic(X_clean[tr], Y[tr], l2=l2_clean)
    head_clean = fit_temperature(head_clean, X_clean[va], Y[va])

    # 6. Train & calibrate Probe B (clean + only train_severities, e.g. s1 & s2)
    train_corrupted = [X_c for (_, sev), X_c in corrupted.items() if sev in train_sev_set]
    X_aug_tr = np.concatenate([X_clean[tr]] + [X_c[tr] for X_c in train_corrupted], axis=0)
    Y_aug_tr = np.concatenate([Y[tr]] * (1 + len(train_corrupted)), axis=0)

    X_aug_va = np.concatenate([X_clean[va]] + [X_c[va] for X_c in train_corrupted], axis=0)
    Y_aug_va = np.concatenate([Y[va]] * (1 + len(train_corrupted)), axis=0)

    l2_aug = select_l2(X_aug_tr, Y_aug_tr, X_aug_va, Y_aug_va)
    head_aug = fit_logistic(X_aug_tr, Y_aug_tr, l2=l2_aug)
    head_aug = fit_temperature(head_aug, X_aug_va, Y[va] if not train_corrupted else Y_aug_va)

    print(
        f"Clean probe: l2={l2_clean}, T={head_clean.temperature:.3f} | "
        f"Aug probe (severities {sorted(train_sev_set)}): l2={l2_aug}, T={head_aug.temperature:.3f}"
    )

    # 7. Evaluate both probes on held-out test patients across ALL severities
    rows = []
    eval_sets = [("clean", 0, X_clean[te])] + [
        (corr, sev, X_c[te]) for (corr, sev), X_c in corrupted.items()
    ]
    for corr, sev, X_eval in eval_sets:
        m_clean = evaluate_head(head_clean, X_eval, Y[te])
        m_aug = evaluate_head(head_aug, X_eval, Y[te])
        rows.append(
            {
                "corruption": corr,
                "severity": sev,
                "seen_in_aug_train": sev in train_sev_set or corr == "clean",
                "clean_auroc": m_clean["macro_auroc"],
                "aug_auroc": m_aug["macro_auroc"],
                "delta_auroc": m_aug["macro_auroc"] - m_clean["macro_auroc"],
                "clean_nll": m_clean["nll"],
                "aug_nll": m_aug["nll"],
                "clean_ece": m_clean["ece"],
                "aug_ece": m_aug["ece"],
            }
        )

    results_df = pd.DataFrame(rows)
    print("\n" + results_df.to_string(index=False))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sev_tag = "".join(str(s) for s in sorted(train_sev_set))
    out_csv = args.out_dir / f"{args.encoder}_{args.dataset}_{args.source_split}_train_s{sev_tag}.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nSaved results to {out_csv}")


if __name__ == "__main__":
    main()
