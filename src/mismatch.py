"""Cover-source mismatch (CSM) experiment: train on one pipeline, test on another.

`python -m src.mismatch --run reports/runs/alaska2_seed0 --checkpoint checkpoints/alaska2_seed0/fold00_seed0.pt`

What it does
------------
1. Builds a **shifted corpus** with a different JPEG pipeline and different sensor noise --
   the cheap, reproducible version of "images from a different camera".
2. Scores the checkpoint on the source test fold (in-distribution) and on the shifted corpus,
   and reports the drop in pAUC@5%FA.
3. Runs a **TADA-style magnitude alignment**: map the target's |DCT coefficients| onto the
   source distribution using unlabeled target images, then re-score. This is the simplest
   unsupervised target adaptation; it is not the full TADA emulator (which also models
   resizing and nonlinear processing), so treat the gain as an upper-hint, not a result.

The `regret` column is the honest headline: how much worse than a model trained directly on
the target source. Without it, "adapted to target" claims are not comparable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import ALGORITHMS, _smooth_cover, embed, ensure_data, make_folds, rows_for
from .jpeg import decode_nonrounded, encode, quant_table
from .metrics import detection_report
from .model import build_model
from .utils import load_config, save_json, set_seed, torch_device, write_csv

SHIFT = {"qfs": (80, 88, 97), "noise": 0.03, "texture": 1.6}


def build_shifted_corpus(root: str | Path, *, n_covers: int = 120, image_size: int = 64,
                         payload_bpnzac: float = 0.4, seed: int = 7) -> list[dict]:
    """Same cover/stego structure, different post-capture pipeline."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, coeffs, qf_list = [], [], []
    for i in range(n_covers):
        qf = int(SHIFT["qfs"][i % len(SHIFT["qfs"])])
        cover = _smooth_cover(image_size, rng) * SHIFT["texture"]
        cover = cover + rng.normal(0.0, SHIFT["noise"], cover.shape)
        cover = np.clip(cover, 0.0, 1.0).astype(np.float32)
        q, _ = encode(cover, qf)
        cover_id = f"t{i:05d}"
        rows.append({"image_id": f"{cover_id}_cover", "cover_id": cover_id, "qf": qf,
                     "label": "cover", "algorithm": "none", "payload_bpnzac": 0.0,
                     "row": len(coeffs)})
        coeffs.append(q)
        qf_list.append(qf)
        for alg in ALGORITHMS:
            qs, got = embed(q, alg, payload_bpnzac, rng)
            rows.append({"image_id": f"{cover_id}_{alg}", "cover_id": cover_id, "qf": qf,
                         "label": "stego", "algorithm": alg,
                         "payload_bpnzac": got / max(1, int((q[1:, :] != 0).sum())),
                         "row": len(coeffs)})
            coeffs.append(qs)
            qf_list.append(qf)
    np.save(root / "coeffs.npy", np.stack(coeffs).astype(np.int16))
    np.save(root / "qf.npy", np.array(qf_list, dtype=np.int16))
    write_csv(rows, root / "index.csv")
    return rows


def magnitude_align(q: np.ndarray, reference_magnitudes: np.ndarray) -> np.ndarray:
    """Quantile-map |coefficients| onto the source distribution, preserving sign."""
    flat = q.astype(np.float64).ravel()
    mag = np.abs(flat)
    order = np.argsort(mag)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(mag.size)
    cdf = (ranks + 0.5) / mag.size
    mapped = np.quantile(reference_magnitudes, cdf)
    out = np.sign(flat) * mapped
    return np.rint(out).reshape(q.shape).astype(np.int16)


@torch.no_grad()
def score_corpus(model, rows, root, device, *, reference_magnitudes=None, batch: int = 32):
    coeffs = np.load(Path(root) / "coeffs.npy", mmap_mode="r")
    scores, labels, meta = [], [], []
    for start in range(0, len(rows), batch):
        chunk = rows[start : start + batch]
        imgs = []
        for r in chunk:
            q = np.asarray(coeffs[r["row"]], dtype=np.int16)
            if reference_magnitudes is not None:
                q = magnitude_align(q, reference_magnitudes)
            imgs.append(decode_nonrounded(q, quant_table(r["qf"])))
        x = torch.from_numpy(np.stack(imgs)).float().unsqueeze(1).to(device)
        logits = model(x)["binary_logits"]
        scores.append(F.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        labels.append(np.array([1 if r["label"] == "stego" else 0 for r in chunk]))
        meta.extend(chunk)
    return meta, np.concatenate(scores), np.concatenate(labels)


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
    source_test = rows_for(rows, set(folds[args.fold]["test"]))

    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False)["model"])
    model.eval()

    shifted_root = Path(cfg["data"]["root"]).parent / "shifted"
    shifted = build_shifted_corpus(shifted_root, seed=int(cfg["data"].get("seed", 0)) + 101)
    ref_mag = np.abs(np.asarray(np.load(Path(cfg["data"]["root"]) / "coeffs.npy")).ravel()).astype(np.float64)

    _, s_src, y_src = score_corpus(model, source_test, cfg["data"]["root"], device)
    _, s_mis, y_mis = score_corpus(model, shifted, shifted_root, device)
    _, s_ali, y_ali = score_corpus(model, shifted, shifted_root, device,
                                   reference_magnitudes=ref_mag)
    # detection_report takes (labels, scores) -- getting this backwards is a silent NaN
    src = detection_report(y_src, s_src)
    mis = detection_report(y_mis, s_mis)
    aligned = detection_report(y_ali, s_ali)

    table = [
        {"condition": "source test (in-distribution)", **{k: src[k] for k in ("auc", "pauc@5%far", "pmd@5%far")}},
        {"condition": "shifted pipeline (CSM)", **{k: mis[k] for k in ("auc", "pauc@5%far", "pmd@5%far")}},
        {"condition": "shifted + magnitude alignment", **{k: aligned[k] for k in ("auc", "pauc@5%far", "pmd@5%far")}},
    ]
    save_json(
        {
            "run_id": run_dir.name,
            "fold": args.fold,
            "shift": SHIFT,
            "table": table,
            "drop_in_pauc": src["pauc@5%far"] - mis["pauc@5%far"],
            "recovered_by_alignment": aligned["pauc@5%far"] - mis["pauc@5%far"],
            "note": "regret vs a model trained on the target cannot be computed here; that "
                    "needs a second training run on the shifted corpus. Reported pAUC values "
                    "are the unambiguous metrics, not the challenge wAUC.",
        },
        run_dir / f"mismatch_fold{args.fold}.json",
    )
    write_csv(table, run_dir / f"mismatch_fold{args.fold}.csv")
    for row in table:
        print(f"{row['condition']:<34} pAUC {row['pauc@5%far']:.3f}  AUC {row['auc']:.3f}")


if __name__ == "__main__":
    main()
