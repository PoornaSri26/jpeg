"""High-pass stem + no early pooling + Mish, with a binary head and an algorithm head.

Three choices come straight from the ALASKA2 results:
* **ImageNet-pretrained backbones beat SRNet trained from scratch** -- so `StegaNet` here is
  the small from-scratch reference, and a pretrained EfficientNet-B0 trunk is the config you
  should switch to for real data (`--backbone pretrained` is a documented TODO, not a stub
  that silently falls back);
* **no pooling or stride in the first layers**: a 3x3/8 reaches the stego signal, and any
  downsampling before that destroys it;
* **Mish** activation, and the multi-task head (cover/stego + which algorithm) which reliably
  improves features and gives the forensic reviewer per-algorithm detail.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def srm_high_pass(seed: int = 0) -> torch.Tensor:
    """A fixed 5x5 high-pass residual filter (SRM-like), used to initialise the stem.

    Initialising the first conv as a high-pass filter is the standard trick: the network starts
    looking at noise residuals instead of spending epochs learning to ignore image content.
    """
    k = torch.tensor(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=torch.float32,
    )
    k = k / k.abs().sum()
    return k.view(1, 1, 5, 5)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.Mish(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class StegaNet(nn.Module):
    def __init__(self, width: int = 24, n_algorithms: int = 3):
        super().__init__()
        w = width
        self.stem = nn.Conv2d(1, w, 5, padding=2, bias=False)
        with torch.no_grad():
            self.stem.weight.copy_(srm_high_pass().repeat(w, 1, 1, 1) * 0.5)
        self.stem_bn = nn.BatchNorm2d(w)
        self.act = nn.Mish(inplace=True)
        self.body = nn.Sequential(
            Block(w, w),                      # no stride: 64x64 stays 64x64
            Block(w, w * 2, stride=2),        # 32
            Block(w * 2, w * 2),
            Block(w * 2, w * 4, stride=2),    # 16
            Block(w * 4, w * 4),
            nn.AdaptiveAvgPool2d(1),
        )
        self.binary_head = nn.Linear(w * 4, 2)
        self.algo_head = nn.Linear(w * 4, n_algorithms)

    def forward(self, x):
        h = self.act(self.stem_bn(self.stem(x)))
        h = self.body(h).flatten(1)
        return {"binary_logits": self.binary_head(h), "algo_logits": self.algo_head(h)}


def build_model(cfg: dict) -> StegaNet:
    return StegaNet(width=int(cfg.get("model", {}).get("width", 24)))
