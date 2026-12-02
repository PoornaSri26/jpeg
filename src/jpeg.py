"""Grayscale JPEG in the coefficient domain, plus non-rounded decoding.

Two details from the ALASKA2 write-up are implemented here because they are cheap and worth
+0.05..+0.10 weighted AUC:

1. **work in DCT coefficients**, never resized pixels (resizing destroys the stego signal);
2. **decompress without rounding** -- IDCT the dequantized coefficients and keep the float
   pixels. Rounding to uint8 quantises away part of the embedding.

Quantisation follows ITU T.81 Annex K (the standard luminance table). Chroma is out of scope:
ALASKA2 is grayscale, and mixing colour pipelines is a separate experiment.
"""

from __future__ import annotations

import numpy as np

Q_LUMA = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float32,
)


def dct_matrix(n: int = 8) -> np.ndarray:
    D = np.zeros((n, n), dtype=np.float32)
    for u in range(n):
        alpha = np.sqrt(1.0 / n) if u == 0 else np.sqrt(2.0 / n)
        for x in range(n):
            D[u, x] = alpha * np.cos((2 * x + 1) * u * np.pi / (2 * n))
    return D


_D = dct_matrix(8)


def quant_table(qf: int) -> np.ndarray:
    """Standard quality-factor scaling, clipped to [1, 255]."""
    qf = int(np.clip(qf, 1, 100))
    scale = 5000.0 / qf if qf < 50 else 200.0 - 2.0 * qf
    return np.clip(np.floor((Q_LUMA * scale + 50.0) / 100.0), 1, 255).astype(np.float32)


def tile_quant(Q: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Repeat the 8x8 quantisation table over the whole image so dequantising is elementwise."""
    if Q.shape == shape:
        return Q
    if Q.shape != (8, 8):
        raise ValueError(f"expected an 8x8 table, got {Q.shape}")
    return np.tile(Q, (shape[0] // 8, shape[1] // 8))


def to_blocks(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    if h % 8 or w % 8:
        raise ValueError("image sides must be multiples of 8")
    return img.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)


def from_blocks(blocks: np.ndarray) -> np.ndarray:
    by, bx, _, _ = blocks.shape
    return blocks.transpose(0, 2, 1, 3).reshape(by * 8, bx * 8)


def encode(img01: np.ndarray, qf: int) -> tuple[np.ndarray, np.ndarray]:
    """float image in [0,1] -> (quantised int16 coefficients, quantisation table).

    Coefficients are returned in **image layout** (H, W), not block layout: every downstream
    consumer indexes them as an image (and the embedding cost model needs u+v per 8x8 block,
    which is `[::8, ::8]`-style indexing, not a 4-D tensor).
    """
    img = img01.astype(np.float32) * 255.0
    blocks = to_blocks(img)
    coeffs = np.einsum("uy,...yx,vx->...uv", _D, blocks, _D)
    Q = quant_table(qf)
    q = np.rint(coeffs / Q).astype(np.int16)
    return from_blocks(q), tile_quant(Q, img01.shape)


def decode_nonrounded(q: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Dequantise + IDCT, keeping float pixels (no uint8 round trip)."""
    blocks = to_blocks(q.astype(np.float32) * tile_quant(Q, q.shape))
    # inverse of C = D B D^T is B = D^T C D; handwritten einsum is where this usually goes
    # wrong, so verify with a round-trip test before trusting any downstream metric
    out = np.einsum("yu,...uv,vx->...yx", _D.T, blocks, _D)
    return np.clip(from_blocks(out) / 255.0, 0.0, 1.0)


def rounded_pixels(q: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """The conventional decode (rounding to 8-bit), for an ablation on the non-rounded trick."""
    return np.rint(decode_nonrounded(q, Q) * 255.0).astype(np.uint8)


def ac_mask(shape) -> np.ndarray:
    """AC positions of every 8x8 block; DC is at [0::8, 0::8], not [0, 0] of the image only."""
    mask = np.ones(shape, dtype=bool)
    mask[::8, ::8] = False
    return mask


def payload_capacity(q: np.ndarray) -> int:
    """Non-zero AC coefficients usable by +-1 embedding (|c| >= 2, DC excluded)."""
    return int(((np.abs(q) >= 2) & ac_mask(q.shape)).sum())


def remaining_capacity(q: np.ndarray) -> int:
    """How many more +-1 changes this image can take before saturating at |c| = 1."""
    return int(((np.abs(q) >= 2) & ac_mask(q.shape) & (np.abs(q) < 2 ** 15 - 1)).sum())
