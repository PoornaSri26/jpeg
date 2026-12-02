"""Cover-grouped K-fold training: `python -m src.train --config configs/alaska2_grouped_cv.yaml`.

The selection metric is **pAUC over FAR <= 5%**, not accuracy: the operating point that
matters forensically is the low false-alarm region. The test fold is scored once, after the
best epoch (by validation pAUC) is restored.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CoverPairBatchSampler, StegoDataset, collate, ensure_data, make_folds, rows_for
from .metrics import detection_report
from .model import build_model
from .utils import (
    git_commit,
    load_config,
    mean_std,
    save_json,
    set_seed,
    sha1_file,
    torch_device,
    write_csv,
)


@torch.no_grad()
def score_rows(model, loader, device) -> tuple[list[dict], np.ndarray, np.ndarray]:
    model.eval()
    meta, scores, labels = [], [], []
    for batch in loader:
        out = model(batch["image"].to(device))
        p = F.softmax(out["binary_logits"], dim=-1)[:, 1].cpu().numpy()
        scores.append(p)
        labels.append(batch["label"].numpy())
        meta.extend(batch["meta"])
    return meta, np.concatenate(scores), np.concatenate(labels)


def evaluate(model, rows, root, device, batch_size: int) -> dict:
    loader = torch.utils.data.DataLoader(
        StegoDataset(rows, root), batch_size=batch_size, collate_fn=collate
    )
    meta, scores, labels = score_rows(model, loader, device)
    rep = detection_report(labels, scores)
    rep["rows"] = meta
    rep["scores"] = scores
    return rep


def train_one(cfg: dict, seed: int, run_name: str | None = None) -> Path:
    set_seed(seed)
    device = torch_device()
    rows = ensure_data(cfg)
    folds = make_folds(rows, cfg.get("split", {}), Path("splits"))

    t = cfg["train"]
    epochs = int(t.get("epochs", 8))
    batch_size = int(t.get("batch_size", 32))
    n_pairs = int(t.get("pairs_per_batch", 8))
    steps = int(t.get("steps_per_epoch", 40))

    run_id = run_name or f"{Path(cfg['_config_path']).stem}_seed{seed}"
    run_dir = Path("reports") / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg["_config_path"], run_dir / "config.yaml")
    ckpt_dir = Path("checkpoints") / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    fold_rows = []
    for fold in folds:
        train_rows = rows_for(rows, set(fold["train"]))
        val_rows = rows_for(rows, set(fold["val"]))
        test_rows = rows_for(rows, set(fold["test"]))
        train_ds = StegoDataset(train_rows, cfg["data"]["root"], train=True)
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_sampler=CoverPairBatchSampler(train_rows, n_pairs, steps, seed=seed),
            collate_fn=collate,
        )
        val_loader = torch.utils.data.DataLoader(
            StegoDataset(val_rows, cfg["data"]["root"]), batch_size=batch_size, collate_fn=collate
        )

        model = build_model(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(t.get("lr", 2e-3)),
                                weight_decay=float(t.get("weight_decay", 1e-2)))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)

        best = {"pauc": -1.0, "epoch": -1}
        for epoch in range(1, epochs + 1):
            model.train()
            for batch in train_loader:
                out = model(batch["image"].to(device))
                loss = F.cross_entropy(out["binary_logits"], batch["label"].to(device))
                stego = batch["label"].to(device) == 1
                if stego.any():
                    loss = loss + float(t.get("algo_weight", 0.5)) * F.cross_entropy(
                        out["algo_logits"][stego], batch["algorithm"].to(device)[stego]
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()

            meta, scores, labels = score_rows(model, val_loader, device)
            val_rep = detection_report(labels, scores)
            # pAUC is the selection metric; fall back to AUC (and then to the first epoch) so a
            # degenerate validation fold cannot silently prevent any checkpoint being saved
            key = val_rep["pauc@5%far"]
            if not np.isfinite(key):
                key = val_rep["auc"] if np.isfinite(val_rep["auc"]) else 0.0
            if best["epoch"] == -1 or key > best["pauc"]:
                best = {"pauc": key, "epoch": epoch}
                torch.save({"model": model.state_dict(), "cfg": cfg},
                           ckpt_dir / f"fold{fold['fold']:02d}_seed{seed}.pt")

        state = torch.load(ckpt_dir / f"fold{fold['fold']:02d}_seed{seed}.pt",
                           map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        test = evaluate(model, test_rows, cfg["data"]["root"], device, batch_size)
        row = {"fold": fold["fold"], "seed": seed, "best_epoch": best["epoch"],
               "best_val_pauc": best["pauc"], "n_test": test["n"], **{
                   k: test[k] for k in ("auc", "pauc@5%far", "pmd@5%far")}}
        fold_rows.append(row)
        print(f"[{run_id}] fold {fold['fold']} pAUC {test['pauc@5%far']:.3f} "
              f"AUC {test['auc']:.3f} PMD@5%FA {test['pmd@5%far']:.3f}")

    write_csv(fold_rows, run_dir / "folds.csv")
    metrics = {
        "run_id": run_id,
        "seed": seed,
        "config": cfg["_config_path"],
        "git_commit": git_commit(),
        "split_hash": sha1_file(Path("splits") / "folds.json"),
        "grouping": "cover_id (a cover and its stegos share a fold)",
        "summary": {k: mean_std(r[k] for r in fold_rows)
                    for k in ("auc", "pauc@5%far", "pmd@5%far")},
        "n_params": sum(p.numel() for p in build_model(cfg).parameters()),
        "wall_seconds": round(time.time() - started, 1),
        "caveat": "synthetic covers/stegos unless data.root points at ALASKA2",
    }
    save_json(metrics, run_dir / "metrics.json")
    print(f"[{run_id}] AUC {metrics['summary']['auc']['mean']:.3f} | "
          f"pAUC@5%FA {metrics['summary']['pauc@5%far']['mean']:.3f}")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--folds", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = args.epochs
    if args.folds is not None:
        cfg.setdefault("split", {})["folds"] = args.folds
    train_one(cfg, args.seed, args.run_name)


if __name__ == "__main__":
    main()
