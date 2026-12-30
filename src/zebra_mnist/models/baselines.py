"""Published MNIST SOTA reference architectures for exact 1-core CPU latency & MACs comparison.

Includes:
  - EfficientCapsNet (Mazzia et al., Scientific Reports 2021) — exact 161,824 params
  - ByerlyHVC2021    (Byerly et al., Neurocomputing 2021)     — 3-branch zero-pool HVC
  - An2020SimpleCNN  (An et al., arXiv:2008.10400)            — M3, M5, M7 zero-pool CNNs
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def squash(v: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    norm = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + eps)
    return (1.0 - 1.0 / torch.exp(norm)) * (v / (norm + eps))


class SelfAttentionRoutingCaps(nn.Module):
    """Non-iterative Self-Attention Routing DigitCaps layer (16x8 -> 10x16 = 20,640 params)."""

    def __init__(self, n_in: int = 16, d_in: int = 8, n_out: int = 10, d_out: int = 16) -> None:
        super().__init__()
        self.n_in, self.d_in, self.n_out, self.d_out = n_in, d_in, n_out, d_out
        self.scale = math.sqrt(float(d_out))
        self.W = nn.Parameter(torch.empty(n_out, n_in, d_in, d_out))
        nn.init.kaiming_normal_(self.W, nonlinearity="linear")
        self.b = nn.Parameter(torch.zeros(n_out, n_in, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u_hat = torch.matmul(x.unsqueeze(1).unsqueeze(3), self.W.unsqueeze(0)).squeeze(3)
        attn = torch.matmul(u_hat, u_hat.transpose(-1, -2)) / self.scale
        c = F.softmax(attn.sum(dim=-1), dim=1).unsqueeze(-1)
        s = ((c + self.b.unsqueeze(0)) * u_hat).sum(dim=2)
        return squash(s)


class EfficientCapsNet(nn.Module):
    """Exact 161,824-parameter Efficient-CapsNet (Mazzia et al., 2021)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=3, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
        )
        self.primary_dw = nn.Conv2d(128, 128, kernel_size=9, padding=0, groups=128, bias=True)
        self.digit_caps = SelfAttentionRoutingCaps(16, 8, num_classes, 16)

    def forward_caps(self, x: torch.Tensor) -> torch.Tensor:
        pc = squash(self.primary_dw(self.features(x)).view(x.shape[0], 16, 8))
        return self.digit_caps(pc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        caps = self.forward_caps(x)
        return torch.sqrt((caps * caps).sum(dim=-1) + 1e-7)


class ByerlyHVCBranch(nn.Module):
    """Homogeneous Vector Capsule (HVC) branch (Byerly et al., 2021)."""

    def __init__(self, in_ch: int, spatial: int, n_caps: int = 10, cap_dim: int = 16) -> None:
        super().__init__()
        self.n_primary = in_ch // cap_dim
        self.n_caps = n_caps
        self.cap_dim = cap_dim
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=spatial, groups=in_ch, bias=True)
        self.w = nn.Parameter(torch.empty(self.n_primary, n_caps, cap_dim))
        nn.init.xavier_uniform_(self.w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = F.relu(self.dw(x)).view(x.size(0), self.n_primary, self.cap_dim)
        caps = torch.einsum("bpd,pkd->bkd", p, self.w)
        return torch.sqrt((caps * caps).sum(dim=-1) + 1e-7)


class ByerlyHVC2021(nn.Module):
    """3-branch zero-pool Homogeneous Vector Capsule CNN (Byerly et al., 2021)."""

    def __init__(self) -> None:
        super().__init__()

        def block(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=0, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        self.b1 = nn.Sequential(block(1, 32), block(32, 48), block(48, 64))
        self.b2 = nn.Sequential(block(64, 80), block(80, 96), block(96, 112))
        self.b3 = nn.Sequential(block(112, 128), block(128, 144), block(144, 160))
        self.h1 = ByerlyHVCBranch(64, 22, 10, 16)
        self.h2 = ByerlyHVCBranch(112, 16, 10, 16)
        self.h3 = ByerlyHVCBranch(160, 10, 10, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.b1(x)
        f2 = self.b2(f1)
        f3 = self.b3(f2)
        return (self.h1(f1) + self.h2(f2) + self.h3(f3)) / 3.0


class An2020SimpleCNN(nn.Module):
    """M3 / M5 / M7 zero-pool CNNs (An et al., 2020, MnistSimpleCNN)."""

    def __init__(self, variant: str = "M5") -> None:
        super().__init__()
        if variant == "M3":
            k, ch, spatial = 3, [32, 48, 64, 80, 96, 112, 128, 144, 160, 176], 8
        elif variant == "M5":
            k, ch, spatial = 5, [32, 64, 96, 128, 160], 8
        elif variant == "M7":
            k, ch, spatial = 7, [48, 96, 144, 192], 4
        else:
            raise ValueError(f"Unknown variant: {variant}")
        layers = []
        cin = 1
        for cout in ch:
            layers += [
                nn.Conv2d(cin, cout, k, padding=0, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            ]
            cin = cout
        self.convs = nn.Sequential(*layers)
        self.fc = nn.Linear(cin * spatial * spatial, 10, bias=False)
        self.bn_fc = nn.BatchNorm1d(10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn_fc(self.fc(self.convs(x).flatten(1)))
