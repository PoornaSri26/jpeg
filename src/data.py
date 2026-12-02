"""Synthetic ALASKA2-shaped corpus: covers + three embedders, grouped by cover.

Real data contract
------------------
ALASKA2 (Kaggle / ALASKA challenge): 75,000 covers and stego versions from **J-UNIWARD,
J-MiPOD and UERD** at JPEG quality factors 75/90/95, average payload ~0.4 bpnzac, scored with
the challenge's weighted AUC (emphasis on the low false-alarm region). Your post says 80,000
photos; the published description is 75,000 covers per class -- use the paper's numbers.

Manifest columns (`index.csv`): image_id, cover_id, qf, label (cover|stego), algorithm,
payload_bpnzac, row. `coeffs.npy` is (N, 64, 64) int16 quantised DCT coefficients; `qf.npy`
holds each row's QF. Covers and their stego versions share `cover_id` -- that is the only
grouping the splitter may use.

The generator below embeds with three deliberately different selection rules so the
multi-class head has something real to learn:
  * `juniward`-ish: low/mid frequencies weighted by 1/(1+u+v), the classic embedding cost;
  * `mipod`-ish: mid-band preference (3 <= u+v <= 7);
  * `uerd`-ish: uniform over usable coefficients.
This is a stand-in for the real embedders, not a reimplementation of them.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .jpeg import decode_nonrounded, encode, quant_table
from .utils import save_json, sha1_file, write_csv

ALGORITHMS = ("juniward", "mipod", "uerd")
QFS = (75, 90, 95)


# ---------------------------------------------------------------------------
# covers
# ---------------------------------------------------------------------------


def _smooth_cover(size: int, rng: np.random.Generator) -> np.ndarray:
    """Low-frequency texture + a couple of blobs: a stand-in for a camera image."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = 0.45 + 0.10 * rng.standard_normal()
    for _ in range(int(rng.integers(3, 7))):
        fx, fy = rng.uniform(0.5, 6.0, 2)
        ph = rng.uniform(0, 2 * np.pi)
        img = img + rng.uniform(0.02, 0.09) * np.sin(2 * np.pi * (fx * xx + fy * yy) + ph)
    for _ in range(int(rng.integers(1, 4))):
        cy, cx = rng.uniform(0.2, 0.8, 2)
        r = rng.uniform(0.05, 0.2)
        img = img + rng.uniform(-0.25, 0.25) * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))
    img = img + rng.normal(0.0, 0.01, img.shape)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _ac_mask(shape) -> np.ndarray:
    """True for AC positions of every 8x8 block (DC sits at [0::8, 0::8])."""
    mask = np.ones(shape, dtype=bool)
    mask[::8, ::8] = False
    return mask


def _frequency_band(shape) -> np.ndarray:
    """u+v per coefficient, computed per 8x8 block, for the whole coefficient image."""
    u = (np.arange(shape[0]) % 8)[:, None]
    v = (np.arange(shape[1]) % 8)[None, :]
    return (u + v).astype(np.float64)


def _select_indices(q: np.ndarray, algorithm: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Choose `n` usable (|c| >= 2, AC) coefficient positions according to the embedder."""
    band = _frequency_band(q.shape)
    usable = (np.abs(q) >= 2) & _ac_mask(q.shape)
    flat = np.flatnonzero(usable)
    if flat.size == 0:
        return flat
    n = min(n, flat.size)
    bu, bv = band.ravel()[flat], band.ravel()[flat]
    if algorithm == "juniward":
        w = 1.0 / (1.0 + bu + bv)
    elif algorithm == "mipod":
        w = np.exp(-((bu + bv - 5.0) ** 2) / 6.0)
    elif algorithm == "uerd":
        w = np.ones_like(bu, dtype=np.float64)
    else:
        raise ValueError(algorithm)
    w = w / w.sum()
    return rng.choice(flat, size=n, replace=False, p=w)


def embed(q: np.ndarray, algorithm: str, payload_bpnzac: float,
          rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """+-1 embedding in the quantised coefficient domain, direction away from zero."""
    q2 = q.copy()
    nz = int(((q != 0) & _ac_mask(q.shape)).sum())
    n_bits = max(1, int(round(payload_bpnzac * nz)))
    idx = _select_indices(q2, algorithm, n_bits, rng)
    flat = q2.reshape(-1)
    for i in idx:
        c = int(flat[i])
        flat[i] = c + 1 if c > 0 else c - 1
    return q2, int(idx.size)


def build_synthetic(
    root: str | Path,
    *,
    n_covers: int = 300,
    image_size: int = 64,
    payload_bpnzac: float = 0.4,
    seed: int = 0,
    qfs: Sequence[int] = QFS,
) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    rows: List[dict] = []
    coeffs: List[np.ndarray] = []
    qf_list: List[int] = []
    for i in range(n_covers):
        qf = int(qfs[i % len(qfs)])
        cover = _smooth_cover(image_size, rng)
        q, _ = encode(cover, qf)
        cover_id = f"c{i:05d}"
        row_c = len(coeffs)
        coeffs.append(q)
        qf_list.append(qf)
        rows.append({"image_id": f"{cover_id}_cover", "cover_id": cover_id, "qf": qf,
                     "label": "cover", "algorithm": "none", "payload_bpnzac": 0.0,
                     "row": row_c})
        for alg in ALGORITHMS:
            qs, got = embed(q, alg, payload_bpnzac, rng)
            coeffs.append(qs)
            qf_list.append(qf)
            rows.append({"image_id": f"{cover_id}_{alg}", "cover_id": cover_id, "qf": qf,
                         "label": "stego", "algorithm": alg,
                         "payload_bpnzac": got / max(1, int(((q != 0) & _ac_mask(q.shape)).sum())),
                         "row": len(coeffs) - 1})

    np.save(root / "coeffs.npy", np.stack(coeffs).astype(np.int16))
    np.save(root / "qf.npy", np.array(qf_list, dtype=np.int16))
    write_csv(rows, root / "index.csv")
    save_json({"n_covers": n_covers, "algorithms": list(ALGORITHMS),
               "qfs": list(map(int, qfs)), "payload_bpnzac": payload_bpnzac, "seed": seed},
              root / "meta.json")


def load_index(root: str | Path) -> List[dict]:
    root = Path(root)
    with open(root / "index.csv", "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["row"] = int(r["row"])
        r["qf"] = int(r["qf"])
        r["payload_bpnzac"] = float(r["payload_bpnzac"])
    return rows


def ensure_data(cfg: dict) -> List[dict]:
    root = Path(cfg["data"]["root"])
    if not (root / "index.csv").exists():
        print(f"[data] no manifest at {root} -> generating synthetic covers/stegos")
        build_synthetic(
            root,
            n_covers=int(cfg["data"].get("n_covers", 300)),
            image_size=int(cfg["data"].get("image_size", 64)),
            payload_bpnzac=float(cfg["data"].get("payload_bpnzac", 0.4)),
            seed=int(cfg["data"].get("seed", 0)),
        )
    return load_index(root)


# ---------------------------------------------------------------------------
# splits: grouped by cover
# ---------------------------------------------------------------------------


def make_folds(rows: Sequence[dict], cfg: dict, out_dir: str | Path) -> List[Dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    covers = sorted({r["cover_id"] for r in rows})
    rng = random.Random(int(cfg.get("seed", 0)))
    rng.shuffle(covers)
    k = int(cfg.get("folds", 5))
    chunks = np.array_split(np.array(covers, dtype=object), k)
    folds = []
    for i, test_covers in enumerate(chunks):
        test = set(map(str, test_covers))
        rest = [c for c in covers if c not in test]
        val = set(rest[: max(2, len(rest) // 5)])
        train = set(rest) - val
        assert not (train & test) and not (val & test) and not (train & val)
        folds.append({"fold": i, "train": sorted(train), "val": sorted(val),
                      "test": sorted(test)})
        write_csv(
            [{"cover_id": c, "split": "train"} for c in sorted(train)]
            + [{"cover_id": c, "split": "val"} for c in sorted(val)]
            + [{"cover_id": c, "split": "test"} for c in sorted(test)],
            out_dir / f"fold{i:02d}.csv",
        )
    save_json({"folds": folds, "n_folds": k, "grouping": "cover_id",
               "hash": sha1_file(out_dir / "fold00.csv"),
               "note": "a cover and all of its stego versions always share a fold"},
              out_dir / "folds.json")
    return folds


def rows_for(rows: Sequence[dict], cover_ids: set[str]) -> List[dict]:
    return [r for r in rows if r["cover_id"] in cover_ids]


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------


class StegoDataset(Dataset):
    """Dequantises + IDCTs on the fly; keeps QF as model metadata (never resizes)."""

    def __init__(self, rows, root, *, train: bool = False):
        self.rows = list(rows)
        self.root = Path(root)
        self.coeffs = np.load(self.root / "coeffs.npy", mmap_mode="r")
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        q = np.asarray(self.coeffs[r["row"]], dtype=np.float32)
        Q = quant_table(r["qf"])
        img = decode_nonrounded(q.astype(np.int16), Q)
        if self.train:
            if torch.rand(1).item() < 0.5:          # block-aligned flips only
                img = img[:, ::-1].copy()
            if torch.rand(1).item() < 0.5:
                img = img[::-1, :].copy()
        return {
            "image": torch.from_numpy(img).unsqueeze(0),
            "label": torch.tensor(1 if r["label"] == "stego" else 0, dtype=torch.long),
            "algorithm": torch.tensor(
                ALGORITHMS.index(r["algorithm"]) if r["algorithm"] in ALGORITHMS else -1,
                dtype=torch.long,
            ),
            "qf": torch.tensor(r["qf"], dtype=torch.long),
            "meta": {"image_id": r["image_id"], "cover_id": r["cover_id"],
                     "label": r["label"], "algorithm": r["algorithm"],
                     "qf": r["qf"], "payload_bpnzac": r["payload_bpnzac"]},
        }


class CoverPairBatchSampler(torch.utils.data.Sampler):
    """Batch = P covers, each with its cover image and one of its stego versions.

    Cover and stego always land in the same batch; combined with cover-grouped folds this is
    what stops the network from learning "this cover's noise pattern" instead of "embedding".
    """

    def __init__(self, rows, n_pairs: int, n_batches: int, seed: int = 0):
        self.n_pairs, self.n_batches, self.seed = n_pairs, n_batches, seed
        self.by_cover: Dict[str, Dict[str, List[int]]] = {}
        for idx, r in enumerate(rows):
            self.by_cover.setdefault(r["cover_id"], {"cover": [], "stego": []})[
                "cover" if r["label"] == "cover" else "stego"
            ].append(idx)
        self.covers = [c for c, v in self.by_cover.items() if v["cover"]]

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = random.Random(self.seed)
        for _ in range(self.n_batches):
            batch = []
            for cover_id in rng.sample(self.covers, min(self.n_pairs, len(self.covers))):
                entry = self.by_cover[cover_id]
                batch.append(entry["cover"][0])
                if entry["stego"]:
                    batch.append(rng.choice(entry["stego"]))
            yield batch


def collate(batch: Sequence[dict]) -> dict:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "algorithm": torch.stack([b["algorithm"] for b in batch]),
        "qf": torch.stack([b["qf"] for b in batch]),
        "meta": [b["meta"] for b in batch],
    }
