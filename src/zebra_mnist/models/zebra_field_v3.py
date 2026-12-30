"""ZebraField-v3: Stage-1 Fast Gatekeeper (14,506 params, 356 us C99 on 1 CPU core)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from zebra_mnist.field_ops_v3 import N_FIELD_CH, N_INV, extract_analytic_fields_c99


class ZebraFieldV3(nn.Module):
    """No-Early-Pool Dense 3x3 + GroupNorm + Homogeneous Filter Capsules (14,506 params)."""

    def __init__(
        self,
        num_classes: int = 10,
        dropout: float = 0.10,
        deskew_strength: float = 0.85,
    ) -> None:
        super().__init__()
        self.deskew_strength = deskew_strength

        # Stage 1: Full native resolution (28 -> 26 -> 24, ZERO early pooling)
        self.s28 = nn.Sequential(
            nn.Conv2d(N_FIELD_CH, 12, kernel_size=1, bias=False),
            nn.GroupNorm(4, 12),
            nn.SiLU(inplace=True),
            nn.Conv2d(12, 16, kernel_size=3, padding=0, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 20, kernel_size=3, padding=0, bias=False),
            nn.GroupNorm(4, 20),
            nn.SiLU(inplace=True),
        )

        # Stage 2: 12x12 + CoordConv -> 10 -> 8
        c12 = torch.linspace(-1.0, 1.0, 12)
        gy12, gx12 = torch.meshgrid(c12, c12, indexing="ij")
        self.register_buffer(
            "coord12", torch.stack([gx12, gy12], dim=0).unsqueeze(0), persistent=False
        )
        self.s12 = nn.Sequential(
            nn.Conv2d(22, 20, kernel_size=3, padding=0, bias=False),
            nn.GroupNorm(4, 20),
            nn.SiLU(inplace=True),
            nn.Conv2d(20, 22, kernel_size=3, padding=0, bias=False),
            nn.GroupNorm(2, 22),
            nn.SiLU(inplace=True),
        )

        # Stage 3: Compact Homogeneous Filter Capsule on 4x4 (2 spatial templates / channel)
        self.cap_sp = nn.Conv2d(22, 44, kernel_size=4, groups=22, bias=True)
        self.cap_norm = nn.LayerNorm(44)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(44 + 22 + N_INV, num_classes),
        )

    def forward_from_fields(self, fields: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
        B = fields.shape[0]
        h = self.s28(fields)
        h = 0.5 * F.max_pool2d(h, 2) + 0.5 * F.avg_pool2d(h, 2)
        h = self.s12(torch.cat([h, self.coord12.expand(B, -1, -1, -1)], dim=1))
        h4 = 0.5 * F.max_pool2d(h, 2) + 0.5 * F.avg_pool2d(h, 2)
        cap = F.silu(self.cap_norm(self.cap_sp(h4).flatten(1)))
        gmax = h.amax(dim=(2, 3))
        return self.head(torch.cat([cap, gmax, inv], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fields, inv = extract_analytic_fields_c99(
            x, augment=False, deskew_strength=self.deskew_strength
        )
        return self.forward_from_fields(fields, inv)
