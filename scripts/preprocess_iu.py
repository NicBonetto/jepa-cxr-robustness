"""Convert IU Chest X-ray PNGs and write label, split and config files (see docs/data.md)."""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

from jepa_cxr.chexpert import CHEXPERT_LABELS, split_by_patient
from jepa_cxr.images import load_gray, save_png
from jepa_cxr.labels import CHEXPERT_MAP, to_shared

IU_TO_CHEXPERT = {
    "No Finding": ["normal"],
    "Enlarged Cardiomediastinum": ["mediastinum", "cardiomediastin"],
    "Cardiomegaly": ["cardiomegaly"],
    "Lung Opacity": ["opacity", "infiltrate", "airspace disease"],
    "Lung Lesion": ["nodule", "mass", "granuloma", "lesion"],
    "Edema": ["edema", "congestion"],
    "Consolidation": ["consolidation"],
    "Pneumonia": ["pneumonia"],
    "Atelectasis": ["atelectasis"],
    "Pneumothorax": ["pneumothorax"],
    "Pleural Effusion": ["effusion"],
    "Pleural Other": ["pleural thickening", "pleural"],
    "Fracture": ["fracture"],
    "Support Devices": ["catheter", "tube", "pacemaker", "implanted", "surgical instruments"],
}


def read_iu_labels(root: Path, frontal_only: bool = True) -> pd.DataFrame:
    proj = pd.read_csv(root / "indiana_projections.csv")
    rep = pd.read_csv(root / "indiana_reports.csv")
    df = proj.merge(rep[["uid", "Problems", "MeSH"]], on="uid", how="inner")
    if frontal_only:
        df = df[df["projection"].str.lower() == "frontal"].copy()

    df["image_id"] = df["filename"].map(lambda f: Path(f).stem)
    df["patient_id"] = df["uid"].astype(str)

    text = (df["Problems"].fillna("") + ";" + df["MeSH"].fillna("")).str.lower()
    for label in CHEXPERT_LABELS:
        keywords = IU_TO_CHEXPERT.get(label, [label.lower()])
        df[label] = text.apply(lambda t: int(any(k in t for k in keywords)))

    other = [l for l in CHEXPERT_LABELS if l != "No Finding"]
    df.loc[df[other].sum(axis=1) > 0, "No Finding"] = 0
    return df.set_index("image_id")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Folder with images/images_normalized/, indiana_projections.csv, indiana_reports.csv",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    p.add_argument(
        "--limit", type=int, default=None, help="Process only the first N images per split"
    )
    args = p.parse_args()

    all_cfg = yaml.safe_load(args.config.read_text())
    cfg = all_cfg.get("iu", all_cfg["chexpert"])

    all_df = read_iu_labels(args.root, cfg.get("frontal_only", True))
    all_df["split"] = split_by_patient(all_df["patient_id"], cfg["split"], cfg["seed"])

    frames = []
    for split, group in all_df.groupby("split", sort=False):
        labels = group.iloc[: args.limit]
        for image_id, row in tqdm(labels.iterrows(), total=len(labels), desc=split):
            out = args.out / "images" / split / f"{image_id}.png"
            if not out.exists():
                src = args.root / "images" / "images_normalized" / row["filename"]
                save_png(load_gray(src, cfg["image_size"]), out)
        frames.append(labels)

    df = pd.concat(frames)
    df[list(CHEXPERT_LABELS)].to_csv(args.out / "labels.csv")
    shared = to_shared(df, CHEXPERT_MAP)
    shared.to_csv(args.out / "labels_shared.csv")
    df[["patient_id", "split"]].to_csv(args.out / "splits.csv")
    (args.out / "config.yaml").write_text(yaml.safe_dump({"iu": cfg}))
    print(shared.groupby(df["split"]).sum().T.astype(int).to_string())
    print(f"Saved {len(df)} images to {args.out}")


if __name__ == "__main__":
    main()
