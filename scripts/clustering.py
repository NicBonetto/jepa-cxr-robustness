"""Aim 1: do clean embeddings group by dataset (CheXpert vs IU) or by diagnosis?

Writes scores.csv and umap.png.

Example:
    uv run python scripts/clustering.py
    uv run python scripts/clustering.py --encoder radjepa --out-dir /tmp/clustering
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import yaml

from jepa_cxr.clustering import clustering_table, load_clean, plot_umap, single_label
from jepa_cxr.labels import read_labels


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/clustering.yaml"))
    p.add_argument("--out-dir", type=Path, default=None, help="Default: from --config")
    p.add_argument("--encoder", action="append", help="Only this encoder, repeatable")
    args = p.parse_args()

    from umap import UMAP

    cfg = yaml.safe_load(args.config.read_text())
    cfg["out_dir"] = str(args.out_dir or cfg["out_dir"])
    cfg["encoders"] = args.encoder or cfg["encoders"]
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = read_labels(cfg["labels"])

    tables, coords, datasets, diagnosis = [], {}, {}, {}
    for enc in cfg["encoders"]:
        ids, emb, ds = load_clean(
            cfg["manifest"], enc, cfg["datasets"], cfg["split"], cfg["per_dataset"],
            cfg["center"], cfg["seed"],
        )  # fmt: skip
        lab = labels.loc[ids]
        t = clustering_table(emb, ds, lab, cfg["k"], cfg["seed"])
        t.insert(0, "encoder", enc)
        tables.append(t)
        print(t.round(3).to_string(index=False), "\n")
        coords[enc] = UMAP(random_state=cfg["seed"], **cfg["umap"]).fit_transform(emb)
        datasets[enc] = ds
        diagnosis[enc] = single_label(lab).reindex(ids).to_numpy()

    pd.concat(tables, ignore_index=True).to_csv(out_dir / "scores.csv", index=False)
    plot_umap(coords, datasets, diagnosis).savefig(out_dir / "umap.png", dpi=150)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    print(f"Saved scores.csv, umap.png and config.yaml to {out_dir}")


if __name__ == "__main__":
    main()
