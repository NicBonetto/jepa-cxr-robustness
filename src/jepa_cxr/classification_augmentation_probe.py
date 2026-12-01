"""Read-only probe script: uses EXISTING embeddings on disk (zero writes/overwrites),
performs a subject-grouped train/val/test split on the corrupted split (e.g. 'test'
where corruptions already exist), pools severities 1-2 of gaussian_noise, gaussian_blur,
and poisson into one augmented training group, and compares Clean vs. Augmented probes.

Usage:
    uv run python -m jepa_cxr.classification_augmentation_probe \
      --encoder radjepa \
      --dataset vindr
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from jepa_cxr.classifiers import fit_logistic, fit_temperature, nll, select_l2

TRAIN_CORRUPTIONS = ("gaussian_noise", "gaussian_blur", "poisson")
TRAIN_SEVERITIES = (1, 2)


# ---------------------------------------------------------------------------
# 1. Read-Only Embedding & Metadata Loaders
# ---------------------------------------------------------------------------
def load_embedding_file(emb_path: Path) -> tuple[np.ndarray, list[str]]:
    """Load (N, D) embeddings saved by save_embeddings() (torch.save or np.savez)."""
    if not emb_path.exists():
        raise FileNotFoundError(f"Missing existing embedding file: {emb_path}")

    # save_embeddings() writes PyTorch zip archives with a .npz extension
    try:
        obj = torch.load(emb_path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            emb_raw = obj.get("embeddings", obj.get("emb", obj.get("X")))
            if emb_raw is None:
                # Pick first tensor/ndarray value
                emb_raw = next(v for v in obj.values() if isinstance(v, (torch.Tensor, np.ndarray)))
            ids_raw = obj.get("ids", obj.get("stems", obj.get("paths", [])))
            emb = emb_raw.detach().cpu().numpy() if isinstance(emb_raw, torch.Tensor) else np.asarray(emb_raw)
            ids = [Path(str(x)).stem for x in ids_raw] if len(ids_raw) > 0 else []
            return emb.astype(np.float32), ids
        if isinstance(obj, (torch.Tensor, np.ndarray)):
            emb = obj.detach().cpu().numpy() if isinstance(obj, torch.Tensor) else np.asarray(obj)
            return emb.astype(np.float32), []
    except Exception:
        pass

    # Fallback: true NumPy .npz archive
    with np.load(emb_path, allow_pickle=False) as d:
        key = "embeddings" if "embeddings" in d else d.files[0]
        emb = np.asarray(d[key], dtype=np.float32)
        ids = [Path(str(x)).stem for x in d["ids"]] if "ids" in d else []
        return emb, ids


def find_existing_file(emb_dir: Path, encoder: str, dataset: str, split: str, corruption: str, severity: int) -> Path:
    """Locate existing embedding file matching standard naming conventions."""
    base = emb_dir / encoder / dataset
    if corruption == "clean":
        candidates = [
            base / f"{split}_clean.npz",
            base / f"{split}.npz",
            base / "clean" / f"{split}.npz",
        ]
    else:
        candidates = [
            base / f"{split}_{corruption}_s{severity}.npz",
            base / f"{split}_{corruption}_{severity}.npz",
            base / f"{corruption}_s{severity}" / f"{split}.npz",
            base / corruption / f"s{severity}" / f"{split}.npz",
        ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find existing embedding for ({encoder}, {dataset}, {split}, {corruption}, s={severity}). "
        f"Checked: {[str(c) for c in candidates]}"
    )


def load_split_metadata(
    data_dir: Path, split: str, n_rows: int, image_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load multi-label Y (N, L) and subject_ids (N,) for a split without modifying files."""
    candidates = [
        data_dir / f"{split}.csv",
        data_dir / "labels.csv",
        data_dir / "metadata.csv",
    ]
    csv_path = next((p for p in candidates if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError(f"No metadata CSV found in {data_dir} (checked {[c.name for c in candidates]})")

    df = pd.read_csv(csv_path)
    if "split" in df.columns and csv_path.name != f"{split}.csv":
        df = df[df["split"] == split].reset_index(drop=True)

    id_col = next((c for c in ("image_id", "stem", "id", "path", "filename") if c in df.columns), None)
    if image_ids and id_col is not None:
        df = df.copy()
        df["_stem"] = df[id_col].astype(str).map(lambda s: Path(s).stem)
        df = df.set_index("_stem").loc[image_ids].reset_index()

    subj_col = next(
        (c for c in ("subject_id", "patient_id", "PatientID", "patient", "subject") if c in df.columns),
        None,
    )
    if subj_col is None:
        raise KeyError(
            f"Could not find a patient/subject ID column in {csv_path}. "
            f"Columns found: {list(df.columns)}"
        )
    subject_ids = df[subj_col].astype(str).to_numpy()

    ignore = {
        "image_id", "stem", "id", "path", "filename", "split",
        "subject_id", "patient_id", "PatientID", "patient", "subject",
    }
    label_cols = [c for c in df.columns if c not in ignore]
    Y = df[label_cols].to_numpy(dtype=np.float32)

    assert len(Y) == n_rows, f"Row mismatch for {split}: {len(Y)} labels vs {n_rows} embeddings"
    return Y, subject_ids, label_cols


# ---------------------------------------------------------------------------
# 2. Subject-Grouped Split (In-Memory Copy Only)
# ---------------------------------------------------------------------------
def make_subject_splits(
    subject_ids: np.ndarray, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """60/20/20 train/val/test index split grouped strictly by subject_id."""
    idx = np.arange(len(subject_ids))

    # 80% train+val vs 20% test
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(idx, groups=subject_ids))

    # Of the 80%, take 25% (= 20% of total) for val -> 60/20/20 overall
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1)
    tr_rel, val_rel = next(gss_val.split(trainval_idx, groups=subject_ids[trainval_idx]))
    train_idx = trainval_idx[tr_rel]
    val_idx = trainval_idx[val_rel]

    # Strict zero-leakage assertions
    s_tr, s_val, s_te = set(subject_ids[train_idx]), set(subject_ids[val_idx]), set(subject_ids[test_idx])
    assert s_tr.isdisjoint(s_val), "LEAKAGE: train and val share subjects!"
    assert s_tr.isdisjoint(s_te), "LEAKAGE: train and test share subjects!"
    assert s_val.isdisjoint(s_te), "LEAKAGE: val and test share subjects!"
    return train_idx, val_idx, test_idx


# ---------------------------------------------------------------------------
# 3. Evaluation Helper
# ---------------------------------------------------------------------------
def evaluate(head, X: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    probs = head.predict_proba(X)
    aurocs, auprcs = [], []
    for j in range(Y.shape[1]):
        keep = ~np.isnan(Y[:, j])
        y_true, y_score = Y[keep, j], probs[keep, j]
        if len(np.unique(y_true)) < 2:
            continue
        aurocs.append(roc_auc_score(y_true, y_score))
        auprcs.append(average_precision_score(y_true, y_score))
    return {
        "NLL": nll(head, X, Y),
        "AUROC": float(np.mean(aurocs)),
        "AUPRC": float(np.mean(auprcs)),
    }


# ---------------------------------------------------------------------------
# 4. Main Read-Only Experiment
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/embeddings.yaml"))
    p.add_argument("--encoder", default="radjepa")
    p.add_argument("--dataset", default="vindr", help="Dataset with existing corruptions (e.g. vindr, iu, chexpert)")
    p.add_argument("--source-split", default="test", help="Existing split that has both clean and corrupted embeddings")
    p.add_argument("--emb-dir", type=Path, default=None, help="Default: out_dir from configs/embeddings.yaml")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    emb_dir = args.emb_dir or Path(cfg["out_dir"])
    data_root = Path(cfg["datasets"][args.dataset]["images"]).parent

    # 1. Load existing clean embeddings + labels + subject IDs (read-only)
    clean_path = find_existing_file(emb_dir, args.encoder, args.dataset, args.source_split, "clean", 0)
    X_clean_all, ids_clean = load_embedding_file(clean_path)
    Y_all, subject_ids, label_cols = load_split_metadata(
        data_root, args.source_split, len(X_clean_all), ids_clean
    )
    print(f"Loaded clean {args.source_split}: {X_clean_all.shape} across {len(set(subject_ids))} unique subjects")

    # 2. Create leak-free subject-grouped 60/20/20 split in memory
    tr_idx, val_idx, te_idx = make_subject_splits(subject_ids, seed=args.seed)
    print(
        f"Subject-grouped split (0 overlap): "
        f"train={len(tr_idx)} imgs ({len(set(subject_ids[tr_idx]))} subjs), "
        f"val={len(val_idx)} imgs ({len(set(subject_ids[val_idx]))} subjs), "
        f"test={len(te_idx)} imgs ({len(set(subject_ids[te_idx]))} subjs)"
    )

    X_tr_clean, Y_tr_clean = X_clean_all[tr_idx].copy(), Y_all[tr_idx].copy()
    X_val, Y_val = X_clean_all[val_idx].copy(), Y_all[val_idx].copy()
    X_test, Y_test = X_clean_all[te_idx].copy(), Y_all[te_idx].copy()

    # 3. Load all 6 existing corruption slices and combine ONLY train_idx into one group
    X_tr_pool = [X_tr_clean]
    Y_tr_pool = [Y_tr_clean]
    X_te_corr_pool = []
    Y_te_corr_pool = []

    for corr in TRAIN_CORRUPTIONS:
        for sev in TRAIN_SEVERITIES:
            c_path = find_existing_file(emb_dir, args.encoder, args.dataset, args.source_split, corr, sev)
            X_c, ids_c = load_embedding_file(c_path)
            if ids_c and ids_clean:
                assert ids_c == ids_clean, f"Row order mismatch in {c_path}"
            assert len(X_c) == len(X_clean_all), f"Length mismatch in {c_path}"

            # Only train subjects go into training pool; test subjects go into test robustness pool
            X_tr_pool.append(X_c[tr_idx].copy())
            Y_tr_pool.append(Y_all[tr_idx].copy())
            X_te_corr_pool.append(X_c[te_idx].copy())
            Y_te_corr_pool.append(Y_all[te_idx].copy())

    X_tr_aug = np.vstack(X_tr_pool)
    Y_tr_aug = np.vstack(Y_tr_pool)
    X_test_corr_all = np.vstack(X_te_corr_pool)
    Y_test_corr_all = np.vstack(Y_te_corr_pool)
    n_views = len(X_tr_pool)  # 1 clean + 6 corrupted = 7 views per training image

    print(f"Combined training matrix: {X_tr_aug.shape} (1 clean + {n_views - 1} pooled corruptions)")

    # 4. Train Model 1: Clean-only baseline
    l2_clean = select_l2(X_tr_clean, Y_tr_clean, X_val, Y_val)
    head_clean = fit_temperature(fit_logistic(X_tr_clean, Y_tr_clean, l2=l2_clean), X_val, Y_val)

    # 5. Train Model 2: Pooled-corruptions augmented probe
    scaled_grid = tuple(g / n_views for g in (1e-4, 1e-3, 1e-2, 1e-1, 1.0))
    l2_aug = select_l2(X_tr_aug, Y_tr_aug, X_val, Y_val, grid=scaled_grid)
    head_aug = fit_temperature(fit_logistic(X_tr_aug, Y_tr_aug, l2=l2_aug), X_val, Y_val)

    # 6. Evaluate both models on held-out clean test AND held-out pooled corrupted test
    res_clean_on_clean = evaluate(head_clean, X_test, Y_test)
    res_aug_on_clean = evaluate(head_aug, X_test, Y_test)

    res_clean_on_corr = evaluate(head_clean, X_test_corr_all, Y_test_corr_all)
    res_aug_on_corr = evaluate(head_aug, X_test_corr_all, Y_test_corr_all)

    print("\n=== Held-Out Clean Test Results ===")
    print(f"{'Model':<24} {'L2':<10} {'Temp':<8} {'NLL':<8} {'AUROC':<8} {'AUPRC':<8}")
    print("-" * 68)
    print(
        f"{'Clean baseline':<24} {l2_clean:<10.2e} {head_clean.temperature:<8.3f} "
        f"{res_clean_on_clean['NLL']:<8.4f} {res_clean_on_clean['AUROC']:<8.4f} {res_clean_on_clean['AUPRC']:<8.4f}"
    )
    print(
        f"{'Pooled-corrupt (s1-2)':<24} {l2_aug:<10.2e} {head_aug.temperature:<8.3f} "
        f"{res_aug_on_clean['NLL']:<8.4f} {res_aug_on_clean['AUROC']:<8.4f} {res_aug_on_clean['AUPRC']:<8.4f}"
    )

    print("\n=== Held-Out Corrupted Test Results (Pooled s1-2) ===")
    print(f"{'Model':<24} {'NLL':<8} {'AUROC':<8} {'AUPRC':<8}")
    print("-" * 50)
    print(
        f"{'Clean baseline':<24} "
        f"{res_clean_on_corr['NLL']:<8.4f} {res_clean_on_corr['AUROC']:<8.4f} {res_clean_on_corr['AUPRC']:<8.4f}"
    )
    print(
        f"{'Pooled-corrupt (s1-2)':<24} "
        f"{res_aug_on_corr['NLL']:<8.4f} {res_aug_on_corr['AUROC']:<8.4f} {res_aug_on_corr['AUPRC']:<8.4f}"
    )


if __name__ == "__main__":
    main()
