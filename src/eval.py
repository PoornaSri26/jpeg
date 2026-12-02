"""Per-fold, per-algorithm, per-QF evaluation of a trained steganalysis checkpoint.

`python -m src.eval --run reports/runs/alaska2_seed0 --checkpoint checkpoints/alaska2_seed0/fold00_seed0.pt`

Adds the tables a steganalysis claim needs and most papers omit: the operating-point table
(FAR vs PMD), the per-algorithm breakdown (does the model actually distinguish the embedder,
or is it just detecting "something changed"?), and a scores CSV so thresholds can be audited.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import StegoDataset, collate, ensure_data, make_folds, rows_for
from .metrics import detection_report, per_group_report
from .model import build_model
from .utils import load_config, save_json, set_seed, torch_device, write_csv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run)
    cfg = load_config(str(run_dir / "config.yaml"))
    set_seed(0)
    device = torch_device()
    rows = ensure_data(cfg)
    folds = make_folds(rows, cfg.get("split", {}), Path("splits"))
    test_rows = rows_for(rows, set(folds[args.fold]["test"]))

    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    loader = torch.utils.data.DataLoader(
        StegoDataset(test_rows, cfg["data"]["root"]),
        batch_size=int(cfg["train"].get("batch_size", 32)), collate_fn=collate,
    )
    meta, scores, labels = [], [], []
    with torch.no_grad():
        for batch in loader:
            out = model(batch["image"].to(device))
            scores.append(F.softmax(out["binary_logits"], dim=-1)[:, 1].cpu().numpy())
            labels.append(batch["label"].numpy())
            meta.extend(batch["meta"])
    scores = np.concatenate(scores)
    labels = np.concatenate(labels)

    overall = detection_report(labels, scores)
    by_algo = per_group_report(meta, scores, "algorithm")
    by_qf = per_group_report(meta, scores, "qf")

    # per-algorithm conditional accuracy: does the 4-class head actually say *which* embedder?
    algo_acc = None
    with torch.no_grad():
        logits = []
        for batch in loader:
            logits.append(model(batch["image"].to(device))["algo_logits"].cpu())
        algo_logits = torch.cat(logits)
    stego_mask = torch.tensor([m["label"] == "stego" for m in meta])
    algo_true = torch.tensor([max(0, ["juniward", "mipod", "uerd"].index(m["algorithm"]))
                              if m["algorithm"] in ("juniward", "mipod", "uerd") else 0
                              for m in meta])
    if stego_mask.any():
        pred = algo_logits[stego_mask].argmax(1)
        algo_acc = float((pred == algo_true[stego_mask]).float().mean())

    operating = []
    for far in (0.01, 0.02, 0.05, 0.10, 0.20):
        rep = detection_report(labels, scores)
        thr = np.quantile(scores[labels == 0], 1 - far)
        operating.append({"target_far": far, "threshold": float(thr),
                          "empirical_far": float((scores[labels == 0] >= thr).mean()),
                          "pmd": float((scores[labels == 1] < thr).mean())})

    payload_bins = []
    for lo, hi in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.7), (0.7, 1.0)):
        sel = [i for i, m in enumerate(meta)
               if (m["label"] == "cover") or lo <= m["payload_bpnzac"] < hi]
        if len(sel) > 4:
            rep = detection_report(labels[sel], scores[sel])
            payload_bins.append({"payload_lo": lo, "payload_hi": hi, "n": rep["n"],
                                 "auc": rep["auc"], "pauc@5%far": rep["pauc@5%far"]})

    report = {
        "run_id": run_dir.name,
        "fold": args.fold,
        "overall": overall,
        "by_algorithm": by_algo,
        "by_qf": by_qf,
        "algorithm_classification_accuracy": algo_acc,
        "operating_points": operating,
        "payload_bins": payload_bins,
        "caveat": "synthetic covers/stegos unless data.root points at ALASKA2; pAUC is not the "
                  "challenge's wAUC -- take that weight function from Alaska-2 Revised",
    }
    save_json(report, run_dir / f"test_report_fold{args.fold}.json")
    write_csv(by_algo, run_dir / f"by_algorithm_fold{args.fold}.csv")
    write_csv(by_qf, run_dir / f"by_qf_fold{args.fold}.csv")
    write_csv(
        [{"image_id": m["image_id"], "cover_id": m["cover_id"], "label": int(l),
          "score": float(s), "algorithm": m["algorithm"], "qf": m["qf"],
          "payload_bpnzac": m["payload_bpnzac"]}
         for m, l, s in zip(meta, labels, scores)],
        run_dir / f"scores_fold{args.fold}.csv",
    )
    print(f"fold {args.fold}: AUC {overall['auc']:.3f} pAUC@5%FA {overall['pauc@5%far']:.3f} "
          f"PMD@5%FA {overall['pmd@5%far']:.3f} algo-acc {algo_acc}")
    for row in by_algo:
        print(f"  {row['algorithm']:>9}: pAUC {row['pauc@5%far']:.3f} PMD {row['pmd@5%far']:.3f}")
    for row in by_qf:
        print(f"  QF {row['qf']}: pAUC {row['pauc@5%far']:.3f}")


if __name__ == "__main__":
    main()
