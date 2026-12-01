"""Bootstrap CIs over test images for macro AUROC, ECE, loss Spearman and IU shift AUROC.

Encoder differences are paired (same resampled images); CheXpert-to-IU drops resample the
two test sets independently. Writes ci.csv.

Example:
    uv run python scripts/bootstrap_ci.py
    uv run python scripts/bootstrap_ci.py --n-boot 200 --out-dir /tmp/boot
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from jepa_cxr.bootstrap import bootstrap, percentile_ci
from jepa_cxr.labels import frequent_labels, read_labels
from jepa_cxr.metrics import ece, image_brier, loss_spearman, performance, shift_auroc
from jepa_cxr.sweep import find_files, load_split
from jepa_cxr.uncertainty import METHODS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/bootstrap.yaml"))
    p.add_argument("--out-dir", type=Path, default=None, help="Default: from --config")
    p.add_argument("--n-boot", type=int, default=None, help="Default: from --config")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    cfg["out_dir"] = str(args.out_dir or cfg["out_dir"])
    cfg["n_boot"] = args.n_boot or cfg["n_boot"]
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    min_pos = yaml.safe_load(Path(cfg["data_config"]).read_text())["labels"]["min_positives"]
    labels = read_labels(cfg["labels"])
    src, tgt, sp, encs = cfg["dataset"], cfg["test_dataset"], cfg["splits"], cfg["encoders"]
    seeds = {src: cfg["seed"], tgt: cfg["seed"] + 1}

    preds, keep = {}, None
    for enc in encs:
        tr, va, tgt_conds = find_files(
            cfg["manifest"], enc, src, sp["train"], sp["val"], sp["test"], tgt
        )
        _, _, src_conds = find_files(cfg["manifest"], enc, src, sp["train"], sp["val"], sp["test"])
        tests = {
            src: load_split(src_conds[0].path, labels),
            tgt: load_split(tgt_conds[0].path, labels),
        }
        k = frequent_labels([L for _, L in tests.values()], min_pos)
        if keep is not None and k != keep:
            raise ValueError(f"Kept labels differ across encoders: {keep} vs {k}")
        keep = k
        X_tr, L_tr = load_split(tr, labels)
        X_va, L_va = load_split(va, labels)
        methods = [
            METHODS[n](reduce=cfg["reduce"]) if METHODS[n].per_label else METHODS[n]()
            for n in cfg["methods"]
        ]
        for m in methods:
            m.fit(X_tr, L_tr[keep].to_numpy(float), X_va, L_va[keep].to_numpy(float))
        for ds, (X, L) in tests.items():
            order = np.argsort(L.index.to_numpy())
            out = {"ids": L.index.to_numpy()[order], "Y": L[keep].to_numpy(float)[order]}
            for m in methods:
                out[m.name] = m.predict(X[order])
            preds[enc, ds] = out
        print(f"[{enc}] fitted {cfg['methods']}; labels {keep}")
    for ds in (src, tgt):
        if any(not np.array_equal(preds[e, ds]["ids"], preds[encs[0], ds]["ids"]) for e in encs):
            raise ValueError(f"{ds} test images differ across encoders")

    n_boot, level, perf = cfg["n_boot"], cfg["level"], cfg["performance_method"]
    rows, auroc = [], {}

    def add(estimate, smp, **meta):
        lo, hi = percentile_ci(smp, level)
        rows.append(meta | {"estimate": estimate, "lo": lo, "hi": hi})

    for enc in encs:
        for ds in (src, tgt):
            d = preds[enc, ds]
            Y, n = d["Y"], len(d["Y"])
            probs = d[perf][0]
            for metric, fn in (
                ("macro_auroc", lambda Y, p: performance(Y, p)["macro_auroc"]),
                ("ece", ece),
            ):
                est = fn(Y, probs)
                smp = bootstrap(
                    lambda i, fn=fn, Y=Y, probs=probs: fn(Y[i], probs[i]),
                    (n,),
                    (seeds[ds],),
                    n_boot,
                )
                if metric == "macro_auroc":
                    auroc[enc, ds] = (est, smp)
                add(est, smp, metric=metric, encoder=enc, dataset=ds, method=perf)
            for m in cfg["methods"]:
                pm, um = d[m]
                loss = image_brier(Y, pm)
                smp = bootstrap(
                    lambda i, loss=loss, um=um: loss_spearman(loss[i], um[i]),
                    (n,),
                    (seeds[ds],),
                    n_boot,
                )
                add(loss_spearman(loss, um), smp, metric="loss_spearman", encoder=enc,
                    dataset=ds, method=m)  # fmt: skip
        for m in cfg["methods"]:
            u_s, u_t = preds[enc, src][m][1], preds[enc, tgt][m][1]
            smp = bootstrap(
                lambda i, j, u_s=u_s, u_t=u_t: shift_auroc(u_s[i], u_t[j]),
                (len(u_s), len(u_t)), (seeds[src], seeds[tgt]), n_boot,
            )  # fmt: skip
            add(shift_auroc(u_s, u_t), smp, metric="dataset_shift_auroc", encoder=enc,
                dataset=f"{src}->{tgt}", method=m)  # fmt: skip
        (a, sa), (b, sb) = auroc[enc, src], auroc[enc, tgt]
        add(a - b, sa - sb, metric="macro_auroc_drop", encoder=enc, dataset=f"{src}->{tgt}",
            method=perf)  # fmt: skip

    if len(encs) == 2:
        e0, e1 = encs
        for ds in (src, tgt):
            (a, sa), (b, sb) = auroc[e1, ds], auroc[e0, ds]
            add(a - b, sa - sb, metric="macro_auroc_diff", encoder=f"{e1} - {e0}", dataset=ds,
                method=perf)  # fmt: skip

    table = pd.DataFrame(rows)
    table["n_boot"], table["level"] = n_boot, level
    table.to_csv(out_dir / "ci.csv", index=False)
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg | {"min_positives": min_pos, "labels_kept": keep})
    )
    print(table.round(3).to_string(index=False))
    print(f"\nSaved ci.csv and config.yaml to {out_dir}")


if __name__ == "__main__":
    main()
