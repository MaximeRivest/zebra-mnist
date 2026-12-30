"""High-level ZebraHVC-v5 Cascade inference wrapper (Stage-1 C99 -> Stage-2 Zero-Pool HVC)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from zebra_mnist.field_ops_v3 import ZebraFieldV3C99Runner
from zebra_mnist.field_ops_v4 import _load_v4_lib, extract_fields_v4_c99
from zebra_mnist.models import ZebraFieldV3, ZebraHVC


DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"

# Locked 8-view balanced multi-geometry Stage-2 committee specification:
#   (name, scale, use_bn, shared_heads, deskew_strength, canon_mode, seed, lr)
STAGE2_SPECS: list[tuple[str, str, bool, bool, float, int, int, float]] = [
    ("hvc_d85_bn",  "compact", True,  False, 0.85, 0,   42, 1.4e-3),
    ("hvc_d00_bn",  "compact", True,  False, 0.00, 0,  123, 1.4e-3),
    ("hvc_raw_bn",  "compact", True,  False, 0.00, 1,  777, 1.4e-3),
    ("shvc_d45_gn", "compact", False, True,  0.45, 0, 2026, 1.6e-3),
    ("shvc_d85_gn", "compact", False, True,  0.85, 0,  999, 1.6e-3),
    ("hvc_d45_bn",  "compact", True,  False, 0.45, 0, 3141, 1.4e-3),
    ("hvc_raw_bn2", "compact", True,  False, 0.00, 1, 2718, 1.4e-3),
    ("hvc_d85_med", "medium",  True,  False, 0.85, 0, 1618, 1.3e-3),
]


class ZebraCascade:
    """Two-stage Zebra Cascade: 356 us C99 Stage-1 exits 98.8% of digits; 1.2% route to Stage-2."""

    def __init__(
        self,
        stage1: ZebraFieldV3,
        stage2_models: dict[str, ZebraHVC],
        margin_threshold: float = 0.85,
    ) -> None:
        self.stage1 = stage1.eval()
        self.stage1_c99 = ZebraFieldV3C99Runner(self.stage1)
        _load_v4_lib()  # Eagerly compile/load C99 v4 engine at load time (never during inference!)
        self.stage2_models = {k: v.eval() for k, v in stage2_models.items()}
        self.margin_threshold = float(margin_threshold)

        # Group Stage-2 models by unique (deskew, canon_mode) so routed digits extract ONLY 4 fields!
        self.grouped_views: dict[tuple[float, int], list[ZebraHVC]] = {}
        for name, _, _, _, dsk, cm, _, _ in STAGE2_SPECS:
            if name in self.stage2_models:
                self.grouped_views.setdefault((dsk, cm), []).append(self.stage2_models[name])

    @classmethod
    def from_pretrained(
        cls,
        weights_dir: Path = DEFAULT_WEIGHTS_DIR,
        margin_threshold: float = 0.85,
    ) -> "ZebraCascade":
        weights_dir = Path(weights_dir)
        s1 = ZebraFieldV3(deskew_strength=0.85)
        s1.load_state_dict(torch.load(weights_dir / "ZebraFieldV3_d85.pt", map_location="cpu", weights_only=True))
        s1.eval()

        s2: dict[str, ZebraHVC] = {}
        for name, scale, use_bn, shared_heads, dsk, cm, _, _ in STAGE2_SPECS:
            m = ZebraHVC(
                scale=scale,
                dropout=0.06 if use_bn else 0.08,
                deskew_strength=dsk,
                canon_mode=cm,
                use_bn=use_bn,
                shared_heads=shared_heads,
            )
            m.load_state_dict(torch.load(weights_dir / f"ZebraHVCv5_{name}.pt", map_location="cpu", weights_only=True))
            m.eval()
            s2[name] = m
        return cls(s1, s2, margin_threshold=margin_threshold)

    @torch.no_grad()
    def predict_single(self, img_28x28: np.ndarray | torch.Tensor) -> tuple[int, bool]:
        """Classify a single 28x28 float32 image in [0, 1]. Returns (digit, routed_to_stage2)."""
        if isinstance(img_28x28, torch.Tensor):
            x_np = np.ascontiguousarray(img_28x28.detach().cpu().float().numpy().reshape(1, 1, 28, 28))
        else:
            x_np = np.ascontiguousarray(np.asarray(img_28x28, dtype=np.float32).reshape(1, 1, 28, 28))

        l1 = self.stage1_c99(x_np, num_threads=1)[0]
        l1_shift = l1 - float(l1.max())
        e1 = np.exp(l1_shift)
        p1 = e1 / float(e1.sum())
        top1_i = int(np.argmax(p1))
        top1_v = float(p1[top1_i])
        p1[top1_i] = -1.0
        top2_v = float(p1.max())

        if (top1_v - top2_v) >= self.margin_threshold:
            return top1_i, False

        x_t = torch.from_numpy(x_np)
        lp_sum = None
        for (dsk, cm), mods in self.grouped_views.items():
            f4, inv4 = extract_fields_v4_c99(x_t, deskew_strength=dsk, canon_mode=cm)
            for mod in mods:
                lp = F.log_softmax(mod.forward_from_fields(f4, inv4), dim=1)
                lp_sum = lp if lp_sum is None else (lp_sum + lp)
        return int(lp_sum.argmax(1).item()), True

    @torch.no_grad()
    def predict_batch(self, x: torch.Tensor, num_threads: int = 1) -> tuple[torch.Tensor, float]:
        """Classify a batch [N, 1, 28, 28]. Returns (predictions [N], routed_fraction)."""
        l1 = torch.from_numpy(self.stage1_c99(x, num_threads=num_threads))
        p1 = F.softmax(l1, dim=1)
        top2 = p1.topk(2, dim=1).values
        route = (top2[:, 0] - top2[:, 1]) < self.margin_threshold
        preds = l1.argmax(1).clone()

        n_routed = int(route.sum().item())
        if n_routed > 0:
            x_hard = x[route]
            lp_sum = None
            for (dsk, cm), mods in self.grouped_views.items():
                f4, inv4 = extract_fields_v4_c99(x_hard, deskew_strength=dsk, canon_mode=cm)
                for mod in mods:
                    lp = F.log_softmax(mod.forward_from_fields(f4, inv4), dim=1)
                    lp_sum = lp if lp_sum is None else (lp_sum + lp)
            preds[route] = lp_sum.argmax(1)
        return preds, n_routed / max(len(x), 1)
