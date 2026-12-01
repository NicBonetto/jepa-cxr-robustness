"""End-to-end test script: extracts/loads train corruptions (sev 1-2 of
gaussian_noise, gaussian_blur, poisson), trains the logistic probe with zero
subject leakage, and evaluates clean vs. augmented performance.

Usage:
    uv run python scripts/run_corrupt_aug_probe.py --encoder radjepa --dataset chexpert
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from jepa_cxr.classifiers import fit_logistic, fit_temperature, nll, select_l2
from jepa_cxr.embeddings import (
    DEVICES,
    get_device,
    load_encoder,
    load_encoder_config,
    save_embeddings,
)
from jepa_cxr.extract import embed_paths, is_done, read_manifest, record

TRAIN_CORRUPTIONS = ("gaussian_noise", "gaussian_blur", "poisson")
TRAIN_SEVERITIES = (1, 2)


# ---------------------------------------------------------------------------
# 1. File / Label Loaders (adapt paths/column names here if needed)
# ---------------------------------------------------------------------------
def load_embedding_array(emb_path: Path) -> tuple[np.ndarray, list[str]]:
    """Load (N, D) embeddings and image stems from save_embeddings() output."""
    if emb_path.suffix == ".npz" and emb_path.exists():
        d = np.load(emb_path, allow_pickle=True)
        emb = d["embeddings"] if "embeddings" in d else d[d.files[0]]
        ids = [str(x) for x in d["ids"]] if "ids" in d else []
        return np.asarray(emb, dtype=np.float32), ids

    npy_path = emb_path.with_suffix(".npy")
    if npy_path.exists():
        return np.load(npy_path).astype(np.float32), []

    raise FileNotFoundError(f"Could not find embedding file at {emb_path} or {npy_path}")


def load_split_metadata(
    data_dir: Path, split: str, n_rows: int, image_ids: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Load multi-label Y (N, L) and subject_ids (N,) for a split.

    Looks for <data_dir>/<split>.csv (or labels.csv filtered by split).
    """
    csv_path = data_dir / f"{split}.csv"
    if not csv_path.exists():
        csv_path = data_dir / "labels.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Expected metadata CSV at {data_dir / f'{split}.csv'} or {data_dir / 'labels.csv'}"
        )

    df = pd.read_csv(csv_path)
    if "split" in df.columns and csv_path.name == "labels.csv":
        df = df[df["split"] == split].reset_index(drop=True)

    # Align by image stem if IDs are stored in the embedding file
    id_col = next((c for c in ("image_id", "stem", "id", "path") if c in df.columns), None)
    if image_ids and id_col is not None:
        df["_stem"] = df[id_col].astype(str).map(lambda s: Path(s).stem)
        df = df.set_index("_stem").loc[image_ids].reset_index()

    subj_col = next(
        (c for c in ("subject_id", "patient_id", "PatientID", "patient") if c in df.columns),
        None,
    )
    subject_ids = (
        df[subj_col].astype(str).to_numpy()
        if subj_col is not None
        else np.array([f"{split}_{i}" for i in range(len(df))])
    )

    ignore = {"image_id", "stem", "id", "path", "split", "subject_id", "patient_id", "PatientID", "patient"}
    label_cols = [c for c in df.columns if c not in ignore]
    Y = df[label_cols].to_numpy(dtype=np.float32)

    assert len(Y) == n_rows, f"Row mismatch for {split}: {len(Y)} labels vs {n_rows} embeddings"
    return Y, subject_ids


# ---------------------------------------------------------------------------
# 2. Ensure Required Train Corruptions Exist on Disk
# ---------------------------------------------------------------------------
def ensure_embeddings(
    cfg: dict,
    encoders_cfg_path: Path,
    out_dir: Path,
    encoder: str,
    dataset: str,
    conditions: list[tuple[str, str, int]],  # (split, corruption, severity)
    device_choice: str,
    limit: int | None = None,
) -> dict[tuple[str, str, int], Path]:
    """Extract any missing (split, corruption, severity) embeddings using your existing pipeline."""
    manifest = out_dir / "manifest.csv"
    done = read_manifest(manifest)

    paths_map: dict[tuple[str, str, int], Path] = {}
    missing: list[tuple[str, str, int, Path]] = []

    for split, corruption, severity in conditions:
        tag = "clean" if corruption == "clean" else f"{corruption}_s{severity}"
        out_path = out_dir / encoder / dataset / f"{split}_{tag}.npz"
        paths_map[(split, corruption, severity)] = out_path
        if not out_path.exists() and not is_done(done, out_path, manifest):
            missing.append((split, corruption, severity, out_path))

    if not missing:
        return paths_map

    print(f"Extracting {len(missing)} missing embedding slice(s)...")
    device = get_device(device_choice)
    enc_cfg = load_encoder_config(encoder, encoders_cfg_path)
    model = load_encoder(
        enc_cfg["hf_name"], enc_cfg["revision"], enc_cfg["trust_remote_code"], device
    )

    for split, corruption, severity, out_path in missing:
        src = Path(cfg["datasets"][dataset]["images"]) / split
        img_paths = sorted(src.glob("*.png"))[:limit]
        if not img_paths:
            raise FileNotFoundError(f"No PNGs found in {src}")

        emb = embed_paths(
            model,
            img_paths,
            enc_cfg,
            corruption,
            severity,
            cfg["seed"],
            cfg["batch_size"],
            cfg["chunk_size"],
        )
        meta = dict(
            encoder=encoder,
            revision=enc_cfg["revision"],
            dataset=dataset,
            split=split,
            corruption=corruption,
            severity=severity,
            seed=cfg["seed"],
        )
        save_embeddings(out_path, [p.stem for p in img_paths], emb, **meta)
        record(manifest, out_path, emb, **meta)
        print(f"  Saved {emb.shape} -> {out_path}")

    return paths_map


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
# 4. Main End-to-End Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/embeddings.yaml"))
    p.add_argument("--encoders-config", type=Path, default=Path("configs/encoders.yaml"))
    p.add_argument("--encoder", default="radjepa")
    p.add_argument("--dataset", default="chexpert")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--device", choices=DEVICES, default="auto")
    p.add_argument("--limit", type=int, default=None, help="Optional cap for fast smoke tests")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    out_dir = args.out_dir or Path(cfg["out_dir"])
    data_root = Path(cfg["datasets"][args.dataset]["images"]).parent

    # Conditions needed: clean train/val/test + 6 train corruptions (3 types x 2 severities)
    train_aug_specs = [
        ("train", corr, sev)
        for corr in TRAIN_CORRUPTIONS
        for sev in TRAIN_SEVERITIES
    ]
    needed = [("train", "clean", 0), ("val", "clean", 0), ("test", "clean", 0)] + train_aug_specs

    paths_map = ensure_embeddings(
        cfg, args.encoders_config, out_dir, args.encoder, args.dataset,
        needed, args.device, args.limit,
    )

    # Load clean splits
    X_tr_clean, ids_tr = load_embedding_array(paths_map[("train", "clean", 0)])
    Y_tr_clean, subj_tr = load_split_metadata(data_root, "train", len(X_tr_clean), ids_tr)

    X_val, ids_val = load_embedding_array(paths_map[("val", "clean", 0)])
    Y_val, subj_val = load_split_metadata(data_root, "val", len(X_val), ids_val)

    X_test, ids_test = load_embedding_array(paths_map[("test", "clean", 0)])
    Y_test, subj_test = load_split_metadata(data_root, "test", len(X_test), ids_test)

    # Hard guard against patient/subject leakage across splits
    assert set(subj_tr).isdisjoint(subj_val), "LEAKAGE: overlapping subjects in train & val!"
    assert set(subj_tr).isdisjoint(subj_test), "LEAKAGE: overlapping subjects in train & test!"
    assert set(subj_val).isdisjoint(subj_test), "LEAKAGE: overlapping subjects in val & test!"
    print(
        f"Verified zero subject leakage "
        f"(train={len(set(subj_tr))}, val={len(set(subj_val))}, test={len(set(subj_test))} subjects)"
    )

    # Stack clean train + corrupted train views (only from train subjects)
    X_parts, Y_parts = [X_tr_clean], [Y_tr_clean]
    for spec in train_aug_specs:
        X_c, ids_c = load_embedding_array(paths_map[spec])
        if ids_c and ids_tr:
            assert ids_c == ids_tr, f"Image order mismatch in {spec}"
        X_parts.append(X_c)
        Y_parts.append(Y_tr_clean)

    X_tr_aug = np.vstack(X_parts)
    Y_tr_aug = np.vstack(Y_parts)
    n_views = len(X_parts)
    print(f"Training matrix: clean={X_tr_clean.shape} -> augmented={X_tr_aug.shape} ({n_views} views)")

    # --- Model 1: Clean Baseline ---
    l2_clean = select_l2(X_tr_clean, Y_tr_clean, X_val, Y_val)
    head_clean = fit_temperature(fit_logistic(X_tr_clean, Y_tr_clean, l2=l2_clean), X_val, Y_val)
    res_clean_test = evaluate(head_clean, X_test, Y_test)

    # --- Model 2: Corruption-Augmented Probe ---
    # Rescale L2 grid by 1/n_views so regularization strength matches clean sample scale
    scaled_grid = tuple(g / n_views for g in (1e-4, 1e-3, 1e-2, 1e-1, 1.0))
    l2_aug = select_l2(X_tr_aug, Y_tr_aug, X_val, Y_val, grid=scaled_grid)
    head_aug = fit_temperature(fit_logistic(X_tr_aug, Y_tr_aug, l2=l2_aug), X_val, Y_val)
    res_aug_test = evaluate(head_aug, X_test, Y_test)

    # Also evaluate robustness on corrupted test slices (if present on disk)
    corr_scores_clean, corr_scores_aug = [], []
    for corr in TRAIN_CORRUPTIONS:
        for sev in TRAIN_SEVERITIES:
            test_corr_path = out_dir / args.encoder / args.dataset / f"test_{corr}_s{sev}.npz"
            if test_corr_path.exists():
                X_tc, _ = load_embedding_array(test_corr_path)
                corr_scores_clean.append(evaluate(head_clean, X_tc, Y_test)["AUPRC"])
                corr_scores_aug.append(evaluate(head_aug, X_tc, Y_test)["AUPRC"])

    # --- Print Summary ---
    print("\n=== Test Results ===")
    print(f"{'Model':<22} {'L2':<10} {'Temp':<8} {'NLL':<8} {'AUROC':<8} {'AUPRC':<8}")
    print("-" * 66)
    print(
        f"{'Clean baseline':<22} {l2_clean:<10.2e} {head_clean.temperature:<8.3f} "
        f"{res_clean_test['NLL']:<8.4f} {res_clean_test['AUROC']:<8.4f} {res_clean_test['AUPRC']:<8.4f}"
    )
    print(
        f"{'Corrupt-aug (sev 1-2)':<22} {l2_aug:<10.2e} {head_aug.temperature:<8.3f} "
        f"{res_aug_test['NLL']:<8.4f} {res_aug_test['AUROC']:<8.4f} {res_aug_test['AUPRC']:<8.4f}"
    )
    if corr_scores_clean:
        print(
            f"\nMean Corrupted-Test AUPRC (sev 1-2): "
            f"Clean={np.mean(corr_scores_clean):.4f} vs. Augmented={np.mean(corr_scores_aug):.4f}"
        )


if __name__ == "__main__":
    main()
