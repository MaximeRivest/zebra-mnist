"""ZebraHVC: Zero-Pool Multi-Branch Homogeneous Vector Capsules on White-Box Physics & Topology Fields."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from zebra_mnist.field_ops_v4 import N_FIELD_CH_V4, N_INV_V4, extract_fields_v4_c99


def _norm(c: int, use_bn: bool = False) -> nn.Module:
    if use_bn:
        return nn.BatchNorm2d(c)
    for g in (8, 4, 2, 1):
        if c % g == 0 and c // g >= 2:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


class SharedSpatialHVCHead(nn.Module):
    """Data-efficient shared spatial capsule readout (2 full-canvas templates per channel)."""

    def __init__(
        self,
        in_ch: int,
        in_size: int,
        num_classes: int = 10,
        proj_k: int = 1,
        proj_s: int = 1,
        k_cap: int = 2,
        n_inv: int = 0,
        dropout: float = 0.10,
        use_bn: bool = False,
    ) -> None:
        super().__init__()
        out_size = (in_size - proj_k) // proj_s + 1
        if proj_k > 1 or proj_s > 1:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=proj_k, stride=proj_s, groups=in_ch, bias=False),
                _norm(in_ch, use_bn),
                nn.SiLU(inplace=True),
            )
        else:
            self.down = nn.Identity()

        self.cap_sp = nn.Conv2d(in_ch, in_ch * k_cap, kernel_size=out_size, groups=in_ch, bias=True)
        self.cap_norm = nn.LayerNorm(in_ch * k_cap)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_ch * k_cap + in_ch + n_inv, num_classes),
        )

    def forward(self, x: torch.Tensor, inv: torch.Tensor | None = None) -> torch.Tensor:
        gmax = x.amax(dim=(2, 3))
        h = self.down(x)
        cap = F.silu(self.cap_norm(self.cap_sp(h).flatten(1)))
        feats = [cap, gmax] if inv is None else [cap, gmax, inv]
        return self.head(torch.cat(feats, dim=1))


class SpatialHVCHead(nn.Module):
    """Per-class Spatial Homogeneous Vector Capsule readout."""

    def __init__(
        self,
        in_ch: int,
        in_size: int,
        cap_dim: int = 8,
        num_classes: int = 10,
        proj_k: int = 1,
        proj_s: int = 1,
        n_inv: int = 0,
        dropout: float = 0.10,
        use_bn: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.cap_dim = cap_dim
        out_size = (in_size - proj_k) // proj_s + 1
        self.out_size = out_size

        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, num_classes * cap_dim, kernel_size=proj_k, stride=proj_s, bias=False),
            nn.BatchNorm2d(num_classes * cap_dim) if use_bn else nn.GroupNorm(num_classes, num_classes * cap_dim),
            nn.SiLU(inplace=True),
        )
        self.hvc = nn.Conv2d(
            num_classes * cap_dim,
            num_classes * cap_dim,
            kernel_size=out_size,
            groups=num_classes * cap_dim,
            bias=True,
        )
        self.norm = nn.LayerNorm(cap_dim)
        self.drop = nn.Dropout(dropout)
        self.cls_w = nn.Parameter(torch.empty(num_classes, cap_dim))
        nn.init.kaiming_normal_(self.cls_w, nonlinearity="linear")
        self.cls_b = nn.Parameter(torch.zeros(num_classes))
        self.inv_head = nn.Linear(n_inv, num_classes) if n_inv > 0 else None

    def forward(self, x: torch.Tensor, inv: torch.Tensor | None = None) -> torch.Tensor:
        h = self.proj(x)
        v = self.hvc(h).view(x.shape[0], self.num_classes, self.cap_dim)
        v = self.drop(F.silu(self.norm(v)))
        logits = (v * self.cls_w.unsqueeze(0)).sum(dim=-1) + self.cls_b.unsqueeze(0)
        if self.inv_head is not None and inv is not None:
            logits = logits + self.inv_head(inv)
        return logits


HVC_PRESETS: dict[str, tuple[int, int, int, int, int]] = {
    "mini":    (12, 16, 18, 20, 4),
    "compact": (16, 20, 24, 24, 6),  # 97,974 params (BN) / 54,422 params (shared-head GN)
    "medium":  (20, 24, 28, 32, 8),  # 149,426 params
}


class ZebraHVC(nn.Module):
    """Zero-Pool Multi-Branch Homogeneous Vector Capsules on v4 White-Box Physics Fields."""

    def __init__(
        self,
        scale: str = "compact",
        num_classes: int = 10,
        dropout: float = 0.06,
        deskew_strength: float = 0.85,
        canon_mode: int = 0,
        use_bn: bool = True,
        shared_heads: bool = False,
        raw_ch_only: bool = False,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.deskew_strength = deskew_strength
        self.canon_mode = canon_mode
        self.use_bn = use_bn
        self.shared_heads = shared_heads
        self.raw_ch_only = raw_ch_only
        c1, c2, c3, c4, d = HVC_PRESETS[scale]

        g28 = torch.linspace(-1.0, 1.0, 28)
        gy28, gx28 = torch.meshgrid(g28, g28, indexing="ij")
        self.register_buffer("coord28", torch.stack([gx28, gy28], dim=0).unsqueeze(0), persistent=False)

        in_fields = 1 if raw_ch_only else N_FIELD_CH_V4
        in_inv = 0 if raw_ch_only else N_INV_V4

        self.stem = nn.Sequential(
            nn.Conv2d(in_fields + 2, c1, kernel_size=1, bias=False),
            _norm(c1, use_bn),
            nn.SiLU(inplace=True),
        )
        # Stage 1 (ZERO pooling): 28 -> 22
        self.stage1 = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=0, bias=False),
            _norm(c1, use_bn),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=3, padding=0, bias=False),
            _norm(c2, use_bn),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, padding=0, bias=False),
            _norm(c2, use_bn),
            nn.SiLU(inplace=True),
        )
        # Stage 2 (ZERO pooling): 22 -> 16
        self.stage2 = nn.Sequential(
            nn.Conv2d(c2, c2, kernel_size=3, padding=0, bias=False),
            _norm(c2, use_bn),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2, c3, kernel_size=3, padding=0, bias=False),
            _norm(c3, use_bn),
            nn.SiLU(inplace=True),
            nn.Conv2d(c3, c3, kernel_size=3, padding=0, bias=False),
            _norm(c3, use_bn),
            nn.SiLU(inplace=True),
        )
        # Stage 3 (ZERO pooling): 16 -> 8
        self.stage3 = nn.Sequential(
            nn.Conv2d(c3, c3, kernel_size=3, padding=0, bias=False),
            _norm(c3, use_bn),
            nn.SiLU(inplace=True),
            nn.Conv2d(c3, c4, kernel_size=3, padding=0, bias=False),
            _norm(c4, use_bn),
            nn.SiLU(inplace=True),
            nn.Conv2d(c4, c4, kernel_size=3, padding=0, bias=False),
            _norm(c4, use_bn),
            nn.SiLU(inplace=True),
            nn.Conv2d(c4, c4, kernel_size=3, padding=0, bias=False),
            _norm(c4, use_bn),
            nn.SiLU(inplace=True),
        )

        if shared_heads:
            self.head1 = SharedSpatialHVCHead(c2, 22, num_classes=num_classes, proj_k=4, proj_s=3, k_cap=2, n_inv=0, dropout=dropout, use_bn=use_bn)
            self.head2 = SharedSpatialHVCHead(c3, 16, num_classes=num_classes, proj_k=4, proj_s=2, k_cap=2, n_inv=in_inv, dropout=dropout, use_bn=use_bn)
            self.head3 = SharedSpatialHVCHead(c4, 8, num_classes=num_classes, proj_k=1, proj_s=1, k_cap=2, n_inv=in_inv, dropout=dropout, use_bn=use_bn)
        else:
            self.head1 = SpatialHVCHead(c2, 22, cap_dim=d, num_classes=num_classes, proj_k=4, proj_s=3, n_inv=0, dropout=dropout, use_bn=use_bn)
            self.head2 = SpatialHVCHead(c3, 16, cap_dim=d, num_classes=num_classes, proj_k=4, proj_s=2, n_inv=in_inv, dropout=dropout, use_bn=use_bn)
            self.head3 = SpatialHVCHead(c4, 8, cap_dim=d, num_classes=num_classes, proj_k=1, proj_s=1, n_inv=in_inv, dropout=dropout, use_bn=use_bn)

    def forward_branches(
        self, fields: torch.Tensor, inv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = fields.shape[0]
        f_in = fields[:, :1] if self.raw_ch_only else fields
        i_in = None if self.raw_ch_only else inv
        h = self.stem(torch.cat([f_in, self.coord28.expand(B, -1, -1, -1)], dim=1))
        h1 = self.stage1(h)
        z1 = self.head1(h1)
        h2 = self.stage2(h1)
        z2 = self.head2(h2, i_in)
        h3 = self.stage3(h2)
        z3 = self.head3(h3, i_in)
        return z1, z2, z3

    def forward_from_fields(self, fields: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
        z1, z2, z3 = self.forward_branches(fields, inv)
        return (z1 + z2 + z3) / 3.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fields, inv = extract_fields_v4_c99(
            x, deskew_strength=self.deskew_strength, canon_mode=self.canon_mode, augment=False
        )
        return self.forward_from_fields(fields.to(x.device), inv.to(x.device))
