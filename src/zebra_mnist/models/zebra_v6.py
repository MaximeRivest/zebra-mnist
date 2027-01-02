"""Zebra-v6 QAT PyTorch Models (1-to-1 exact parity with src/zebraocr/csrc/zebra_v6_engine.c).

Includes:
  - Bit-exact FP16-scale STE fake quantizers (INT8_CH, NF4_G32, INT4_G32)
  - ZebraV6Tier1: L1-resident fast gatekeeper (DW-Sep 28x28 + Dense 12x12 + opt Topology FiLM + HVC)
  - ZebraV6HVC: Compact NF4_G32 QAT Zero-Pool Multi-Branch Homogeneous Vector Capsules
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zebra_mnist.v6_engine import (
    INT4_LUT,
    NF4_LUT,
    ZV6_QT_FP16,
    ZV6_QT_FP32,
    ZV6_QT_INT4_G32,
    ZV6_QT_INT8_CH,
    ZV6_QT_NF4_G32,
    ZV6_T1_DWSEP,
    ZV6_T1_ZFV3,
    extract_v3_fields_np,
    extract_v4_fields_np,
)

QMODE_TO_CODE = {
    "fp32": ZV6_QT_FP32,
    "fp16": ZV6_QT_FP16,
    "int8_ch": ZV6_QT_INT8_CH,
    "nf4_g32": ZV6_QT_NF4_G32,
    "int4_g32": ZV6_QT_INT4_G32,
}

_NF4_T = torch.tensor(NF4_LUT, dtype=torch.float32)
_NF4_MIDS = 0.5 * (_NF4_T[:-1] + _NF4_T[1:])
_INT4_T = torch.tensor(INT4_LUT, dtype=torch.float32)
_INT4_MIDS = 0.5 * (_INT4_T[:-1] + _INT4_T[1:])
_LUT_DEV_CACHE: dict[tuple[str, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_lut_mids(qmode: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (qmode, device)
    pair = _LUT_DEV_CACHE.get(key)
    if pair is None:
        if qmode == "nf4_g32":
            pair = (_NF4_T.to(device), _NF4_MIDS.to(device))
        else:
            pair = (_INT4_T.to(device), _INT4_MIDS.to(device))
        _LUT_DEV_CACHE[key] = pair
    return pair


def fake_quant_weight(w: torch.Tensor, qmode: str) -> torch.Tensor:
    """Bit-exact FP16-scale STE fake quantization matching zebra_v6_engine.c."""
    if qmode == "fp32":
        return w
    if qmode == "fp16":
        deq = w.to(torch.float16).to(torch.float32)
        return w + (deq - w).detach()
    if qmode == "int8_ch":
        dim0 = w.shape[0]
        rows = w.reshape(dim0, -1)
        amax = rows.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (amax / 127.0).to(torch.float16).to(torch.float32).clamp(min=1e-12)
        q = torch.clamp(torch.round(rows / scale), -127.0, 127.0)
        deq = (q * scale).view_as(w)
        return w + (deq - w).detach()
    if qmode in ("nf4_g32", "int4_g32"):
        lut, mids = _get_lut_mids(qmode, w.device)
        flat = w.reshape(-1)
        numel = flat.numel()
        ng = (numel + 31) // 32
        pad = ng * 32 - numel
        if pad > 0:
            flat = F.pad(flat, (0, pad))
        g = flat.view(ng, 32)
        amax = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = amax.to(torch.float16).to(torch.float32).clamp(min=1e-12)
        normed = (g / scale).clamp(-1.0, 1.0)
        idx = torch.bucketize(normed, mids)
        deq = (lut[idx] * scale).view(-1)[:numel].view_as(w)
        return w + (deq - w).detach()
    raise ValueError(f"Unknown qmode: {qmode}")


class QConv2d(nn.Conv2d):
    def __init__(self, *args, qmode: str = "fp32", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.qmode = qmode
        self.qat_active = (qmode != "fp32")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_weight(self.weight, self.qmode) if self.qat_active else self.weight
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


class QLinear(nn.Linear):
    def __init__(self, *args, qmode: str = "fp32", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.qmode = qmode
        self.qat_active = (qmode != "fp32")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_weight(self.weight, self.qmode) if self.qat_active else self.weight
        return F.linear(x, w, self.bias)


def set_qat_active(module: nn.Module, active: bool) -> None:
    for m in module.modules():
        if isinstance(m, (QConv2d, QLinear)):
            m.qat_active = bool(active and m.qmode != "fp32")
        elif hasattr(m, "qat_active") and hasattr(m, "cls_qmode"):
            m.qat_active = bool(active and m.cls_qmode != "fp32")


def _gn_groups(c: int) -> int:
    for g in (8, 4, 2, 1):
        if c % g == 0 and c // g >= 2:
            return g
    return 1


def _make_norm(c: int, use_bn: bool = False, groups: int | None = None) -> tuple[nn.Module, int]:
    if use_bn:
        return nn.BatchNorm2d(c), 0
    g = _gn_groups(c) if groups is None else groups
    return nn.GroupNorm(g, c), g


# =========================================================================
# Tier-1 Fast L1-Resident Gatekeeper (DW-Sep 28x28 + Dense 12x12 + FiLM + HVC)
# =========================================================================

class ZebraV6Tier1(nn.Module):
    """L1d-resident Tier-1 gatekeeper (~8-15 KB quantized, ~85-125 us 1-core C99 AVX2)."""

    def __init__(
        self,
        arch: str = "dwsep",
        channels: tuple[int, int, int, int, int] = (16, 20, 24, 24, 24),
        dw_mode: int = 0,
        use_bn: bool = False,
        has_film: bool = True,
        k_cap: int = 2,
        canon_mode: int = 0,
        deskew_strength: float = 0.85,
        field_mode: int = 0,
        dropout: float = 0.08,
        w_qmode: str = "nf4_g32",
        dw_qmode: str = "int8_ch",
        head_qmode: str = "int8_ch",
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.channels = channels
        self.dw_mode = dw_mode
        self.use_bn = use_bn
        self.has_film = has_film
        self.k_cap = k_cap
        self.canon_mode = canon_mode
        self.deskew_strength = deskew_strength
        self.field_mode = field_mode
        self.w_qmode = w_qmode
        self.dw_qmode = dw_qmode
        self.head_qmode = head_qmode

        c0, c1, c2, c3, c4 = channels
        in_ch = 20 if field_mode == 2 else (17 if field_mode == 1 else 16)
        n_inv = 16 if field_mode == 2 else 10
        self.in_ch = in_ch
        self.n_inv = n_inv

        n0, g0 = _make_norm(c0, use_bn, 4 if (not use_bn and c0 % 4 == 0) else None)
        n1, g1 = _make_norm(c1, use_bn, 4 if (not use_bn and c1 % 4 == 0) else None)
        n2, g2 = _make_norm(c2, use_bn, 4 if (not use_bn and c2 % 4 == 0) else None)
        n3, g3 = _make_norm(c3, use_bn, 4 if (not use_bn and c3 % 4 == 0) else None)
        n4, g4 = _make_norm(c4, use_bn, 4 if (not use_bn and c4 % 4 == 0) else (2 if (not use_bn and c4 % 2 == 0) else None))
        self.norm_groups = (g0, g1, g2, g3, g4)

        if arch == "zfv3":
            self.s28 = nn.Sequential(
                QConv2d(in_ch, c0, kernel_size=1, bias=False, qmode=w_qmode), n0, nn.SiLU(inplace=True),
                QConv2d(c0, c1, kernel_size=3, padding=0, bias=False, qmode=w_qmode), n1, nn.SiLU(inplace=True),
                QConv2d(c1, c2, kernel_size=3, padding=0, bias=False, qmode=w_qmode), n2, nn.SiLU(inplace=True),
            )
        elif arch == "dwsep":
            self.stem = nn.Sequential(
                QConv2d(in_ch, c0, kernel_size=1, bias=False, qmode=w_qmode), n0, nn.SiLU(inplace=True),
            )
            self.dw1 = QConv2d(c0, c0, kernel_size=3, padding=0, groups=c0, bias=False, qmode=dw_qmode)
            self.dw1_norm = _make_norm(c0, use_bn, g0 if not use_bn else None)[0] if dw_mode == 1 else None
            self.pw1 = QConv2d(c0, c1, kernel_size=1, bias=False, qmode=w_qmode)
            self.n1 = n1

            self.dw2 = QConv2d(c1, c1, kernel_size=3, padding=0, groups=c1, bias=False, qmode=dw_qmode)
            self.dw2_norm = _make_norm(c1, use_bn, g1 if not use_bn else None)[0] if dw_mode == 1 else None
            self.pw2 = QConv2d(c1, c2, kernel_size=1, bias=False, qmode=w_qmode)
            self.n2 = n2
        else:
            raise ValueError(f"Unknown arch={arch}")

        c12 = torch.linspace(-1.0, 1.0, 12)
        gy12, gx12 = torch.meshgrid(c12, c12, indexing="ij")
        self.register_buffer("coord12", torch.stack([gx12, gy12], dim=0).unsqueeze(0), persistent=False)

        self.s12 = nn.Sequential(
            QConv2d(c2 + 2, c3, kernel_size=3, padding=0, bias=False, qmode=w_qmode), n3, nn.SiLU(inplace=True),
            QConv2d(c3, c4, kernel_size=3, padding=0, bias=False, qmode=w_qmode), n4, nn.SiLU(inplace=True),
        )

        if has_film:
            self.film = nn.Sequential(
                QLinear(n_inv, c4, qmode=head_qmode),
                nn.SiLU(inplace=True),
                QLinear(c4, 2 * c4, qmode=head_qmode),
            )
        else:
            self.film = None

        self.cap_sp = QConv2d(c4, c4 * k_cap, kernel_size=4, groups=c4, bias=True, qmode=head_qmode)
        self.cap_norm = nn.LayerNorm(c4 * k_cap)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            QLinear(c4 * k_cap + c4 + n_inv, num_classes, qmode=head_qmode),
        )

    def forward_from_fields(self, fields: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
        B = fields.shape[0]
        if self.arch == "zfv3":
            h = self.s28(fields)
        else:
            h = self.stem(fields)
            h = self.dw1(h)
            if self.dw1_norm is not None:
                h = F.silu(self.dw1_norm(h), inplace=True)
            h = F.silu(self.n1(self.pw1(h)), inplace=True)
            h = self.dw2(h)
            if self.dw2_norm is not None:
                h = F.silu(self.dw2_norm(h), inplace=True)
            h = F.silu(self.n2(self.pw2(h)), inplace=True)

        h = 0.5 * F.max_pool2d(h, 2) + 0.5 * F.avg_pool2d(h, 2)
        h = self.s12(torch.cat([h, self.coord12.expand(B, -1, -1, -1)], dim=1))
        if self.film is not None:
            gb = self.film(inv)
            c4 = h.shape[1]
            sc = (1.0 + 0.5 * torch.tanh(gb[:, :c4])).view(B, c4, 1, 1)
            bi = (0.5 * gb[:, c4:]).view(B, c4, 1, 1)
            h = h * sc + bi
        h4 = 0.5 * F.max_pool2d(h, 2) + 0.5 * F.avg_pool2d(h, 2)
        cap = F.silu(self.cap_norm(self.cap_sp(h4).flatten(1)))
        gmax = h.amax(dim=(2, 3))
        return self.head(torch.cat([cap, gmax, inv], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_np = x.detach().cpu().float().numpy()
        if self.field_mode == 2:
            f, i = extract_v4_fields_np(x_np, self.deskew_strength, self.canon_mode, True, None, 4)
        else:
            f, i = extract_v3_fields_np(x_np, self.deskew_strength, self.canon_mode, self.field_mode == 1, None, 4)
        return self.forward_from_fields(torch.from_numpy(f).to(x.device), torch.from_numpy(i).to(x.device))

    def export_cfg(self) -> dict:
        c0, c1, c2, c3, c4 = self.channels
        g0, g1, g2, g3, g4 = self.norm_groups
        return {
            "arch": ZV6_T1_ZFV3 if self.arch == "zfv3" else ZV6_T1_DWSEP,
            "canon_mode": self.canon_mode,
            "deskew_strength": self.deskew_strength,
            "field_mode": self.field_mode,
            "c0": c0, "c1": c1, "c2": c2, "c3": c3, "c4": c4,
            "g0": g0, "g1": g1, "g2": g2, "g3": g3, "g4": g4,
            "dw_mode": self.dw_mode,
            "has_film": self.has_film,
            "k_cap": self.k_cap,
        }


# =========================================================================
# Stage-2/3 Compact NF4_G32 QAT Zero-Pool ZebraV6HVC
# =========================================================================

V6_HVC_PRESETS: dict[str, tuple[int, int, int, int, int]] = {
    "v6_mini":    (12, 16, 18, 20, 4),  # ~57k params (SpatialHVC) -> ~34 KB NF4_G32
    "v6_narrow":  (14, 16, 20, 22, 4),  # ~66k params (SpatialHVC) -> ~39 KB NF4_G32
    "v6_med":     (14, 18, 22, 24, 5),  # ~79k params (SpatialHVC) -> ~46 KB NF4_G32
    "v6_shvc":    (16, 20, 24, 24, 2),  # ~54k params (SharedHVC)  -> ~33 KB NF4_G32
    "v6_shvc_m":  (16, 20, 24, 28, 2),  # ~61k params (SharedHVC)  -> ~36 KB NF4_G32
    "compact":    (16, 20, 24, 24, 6),  # ~98k params (SpatialHVC) -> ~58 KB NF4_G32
}


class QSharedSpatialHVCHead(nn.Module):
    def __init__(
        self, in_ch: int, in_size: int, num_classes: int = 10,
        proj_k: int = 1, proj_s: int = 1, k_cap: int = 2, n_inv: int = 0,
        dropout: float = 0.08, use_bn: bool = False, qmode: str = "nf4_g32",
        sens_qmode: str | None = None,
    ) -> None:
        super().__init__()
        sq = qmode if sens_qmode is None else sens_qmode
        out_size = (in_size - proj_k) // proj_s + 1
        if proj_k > 1 or proj_s > 1:
            norm, _ = _make_norm(in_ch, use_bn)
            self.down = nn.Sequential(
                QConv2d(in_ch, in_ch, kernel_size=proj_k, stride=proj_s, groups=in_ch, bias=False, qmode=sq),
                norm,
                nn.SiLU(inplace=True),
            )
        else:
            self.down = nn.Identity()
        self.cap_sp = QConv2d(in_ch, in_ch * k_cap, kernel_size=out_size, groups=in_ch, bias=True, qmode=sq)
        self.cap_norm = nn.LayerNorm(in_ch * k_cap)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            QLinear(in_ch * k_cap + in_ch + n_inv, num_classes, qmode=sq),
        )

    def forward(self, x: torch.Tensor, inv: torch.Tensor | None = None) -> torch.Tensor:
        gmax = x.amax(dim=(2, 3))
        h = self.down(x)
        cap = F.silu(self.cap_norm(self.cap_sp(h).flatten(1)))
        feats = [cap, gmax] if inv is None else [cap, gmax, inv]
        return self.head(torch.cat(feats, dim=1))


class QSpatialHVCHead(nn.Module):
    def __init__(
        self, in_ch: int, in_size: int, cap_dim: int = 4, num_classes: int = 10,
        proj_k: int = 1, proj_s: int = 1, n_inv: int = 0,
        dropout: float = 0.06, use_bn: bool = True, qmode: str = "nf4_g32",
        sens_qmode: str | None = None,
    ) -> None:
        super().__init__()
        sq = qmode if sens_qmode is None else sens_qmode
        self.num_classes = num_classes
        self.cap_dim = cap_dim
        self.cls_qmode = sq
        self.qat_active = (sq != "fp32")
        out_size = (in_size - proj_k) // proj_s + 1
        self.proj = nn.Sequential(
            QConv2d(in_ch, num_classes * cap_dim, kernel_size=proj_k, stride=proj_s, bias=False, qmode=qmode),
            nn.BatchNorm2d(num_classes * cap_dim) if use_bn else nn.GroupNorm(num_classes, num_classes * cap_dim),
            nn.SiLU(inplace=True),
        )
        self.hvc = QConv2d(
            num_classes * cap_dim, num_classes * cap_dim,
            kernel_size=out_size, groups=num_classes * cap_dim, bias=True, qmode=sq,
        )
        self.norm = nn.LayerNorm(cap_dim)
        self.drop = nn.Dropout(dropout)
        self.cls_w = nn.Parameter(torch.empty(num_classes, cap_dim))
        nn.init.kaiming_normal_(self.cls_w, nonlinearity="linear")
        self.cls_b = nn.Parameter(torch.zeros(num_classes))
        self.inv_head = QLinear(n_inv, num_classes, qmode=sq) if n_inv > 0 else None

    def forward(self, x: torch.Tensor, inv: torch.Tensor | None = None) -> torch.Tensor:
        h = self.proj(x)
        v = self.hvc(h).view(x.shape[0], self.num_classes, self.cap_dim)
        v = self.drop(F.silu(self.norm(v)))
        cw = fake_quant_weight(self.cls_w, self.cls_qmode) if self.qat_active else self.cls_w
        logits = (v * cw.unsqueeze(0)).sum(dim=-1) + self.cls_b.unsqueeze(0)
        if self.inv_head is not None and inv is not None:
            logits = logits + self.inv_head(inv)
        return logits


class ZebraV6HVC(nn.Module):
    """Compact NF4_G32 QAT Zero-Pool Multi-Branch Homogeneous Vector Capsules."""

    def __init__(
        self,
        scale: str = "v6_mini",
        num_classes: int = 10,
        dropout: float = 0.06,
        deskew_strength: float = 0.85,
        canon_mode: int = 0,
        use_bn: bool = True,
        shared_heads: bool = False,
        raw_ch_only: bool = False,
        qmode: str = "nf4_g32",
        head_qmode: str | None = None,
        sens_qmode: str | None = None,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.deskew_strength = deskew_strength
        self.canon_mode = canon_mode
        self.use_bn = use_bn
        self.shared_heads = shared_heads
        self.raw_ch_only = raw_ch_only
        self.qmode = qmode
        hq = qmode if head_qmode is None else head_qmode
        sq = hq if sens_qmode is None else sens_qmode
        self.head_qmode = hq
        self.sens_qmode = sq
        c1, c2, c3, c4, d = V6_HVC_PRESETS[scale]
        self.dims = (c1, c2, c3, c4, d)

        g28 = torch.linspace(-1.0, 1.0, 28)
        gy28, gx28 = torch.meshgrid(g28, g28, indexing="ij")
        self.register_buffer("coord28", torch.stack([gx28, gy28], dim=0).unsqueeze(0), persistent=False)

        in_fields = 1 if raw_ch_only else 20
        in_inv = 0 if raw_ch_only else 16

        def bn_or_gn(c: int) -> nn.Module:
            return _make_norm(c, use_bn)[0]

        self.stem = nn.Sequential(
            QConv2d(in_fields + 2, c1, kernel_size=1, bias=False, qmode=sq),
            bn_or_gn(c1), nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            QConv2d(c1, c1, kernel_size=3, padding=0, bias=False, qmode=qmode), bn_or_gn(c1), nn.SiLU(inplace=True),
            QConv2d(c1, c2, kernel_size=3, padding=0, bias=False, qmode=qmode), bn_or_gn(c2), nn.SiLU(inplace=True),
            QConv2d(c2, c2, kernel_size=3, padding=0, bias=False, qmode=qmode), bn_or_gn(c2), nn.SiLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            QConv2d(c2, c2, kernel_size=3, padding=0, bias=False, qmode=qmode), bn_or_gn(c2), nn.SiLU(inplace=True),
            QConv2d(c2, c3, kernel_size=3, padding=0, bias=False, qmode=qmode), bn_or_gn(c3), nn.SiLU(inplace=True),
            QConv2d(c3, c3, kernel_size=3, padding=0, bias=False, qmode=qmode), bn_or_gn(c3), nn.SiLU(inplace=True),
        )
        self.stage3 = nn.Sequential(
            QConv2d(c3, c3, kernel_size=3, padding=0, bias=False, qmode=qmode), bn_or_gn(c3), nn.SiLU(inplace=True),
            QConv2d(c3, c4, kernel_size=3, padding=0, bias=False, qmode=qmode), bn_or_gn(c4), nn.SiLU(inplace=True),
            QConv2d(c4, c4, kernel_size=3, padding=0, bias=False, qmode=qmode), bn_or_gn(c4), nn.SiLU(inplace=True),
            QConv2d(c4, c4, kernel_size=3, padding=0, bias=False, qmode=qmode), bn_or_gn(c4), nn.SiLU(inplace=True),
        )

        if shared_heads:
            self.head1 = QSharedSpatialHVCHead(c2, 22, num_classes, 4, 3, d, 0, dropout, use_bn, hq, sq)
            self.head2 = QSharedSpatialHVCHead(c3, 16, num_classes, 4, 2, d, in_inv, dropout, use_bn, hq, sq)
            self.head3 = QSharedSpatialHVCHead(c4, 8, num_classes, 1, 1, d, in_inv, dropout, use_bn, hq, sq)
        else:
            self.head1 = QSpatialHVCHead(c2, 22, d, num_classes, 4, 3, 0, dropout, use_bn, hq, sq)
            self.head2 = QSpatialHVCHead(c3, 16, d, num_classes, 4, 2, in_inv, dropout, use_bn, hq, sq)
            self.head3 = QSpatialHVCHead(c4, 8, d, num_classes, 1, 1, in_inv, dropout, use_bn, hq, sq)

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

    def export_cfg(self, tier: int = 2, view_weight: float = 1.0) -> dict:
        c1, c2, c3, c4, d = self.dims
        return {
            "canon_mode": self.canon_mode,
            "deskew_strength": self.deskew_strength,
            "use_bn": self.use_bn,
            "shared_heads": self.shared_heads,
            "raw_ch_only": self.raw_ch_only,
            "c1": c1, "c2": c2, "c3": c3, "c4": c4,
            "cap_dim": d,
            "tier": tier,
            "view_weight": view_weight,
        }
