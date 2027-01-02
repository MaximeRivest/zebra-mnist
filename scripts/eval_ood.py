"""Zero-shot OOD stress suite & system printed-font transfer evaluation (Zebra-v6 & v5 vs Efficient-CapsNet)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from zebra_mnist import ZebraCascade, ZebraV6
from zebra_mnist.data import DATA_ROOT, build_ood_suite, discover_and_render_system_fonts, load_mnist
from zebra_mnist.models import EfficientCapsNet


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"


@torch.no_grad()
def eval_ecaps(model: EfficientCapsNet, x: torch.Tensor, y: torch.Tensor) -> float:
    outs = [model(x[i : i + 512]) for i in range(0, len(x), 512)]
    return float((torch.cat(outs, dim=0).argmax(1) == y).float().mean().item() * 100.0)


def main() -> None:
    _, _, test_x, test_y = load_mnist(DATA_ROOT)
    suite = build_ood_suite(test_x, test_y, DATA_ROOT)

    v6 = ZebraV6.from_pretrained(WEIGHTS_DIR / "zebra_v6.zv6")
    cascade = ZebraCascade.from_pretrained(WEIGHTS_DIR, margin_threshold=0.85)
    ec = EfficientCapsNet().eval()
    ec.load_state_dict(torch.load(WEIGHTS_DIR / "EfficientCapsNet_s42.pt", map_location="cpu", weights_only=True))

    print("=== Zero-Shot OOD Stress Suite (Trained ONLY on Official MNIST) ===")
    print(f"  {'Benchmark':20s} | {'Zebra-v6 (Pure C99)':>19s} | {'Zebra-v5 Cascade':>16s} | {'Eff-CapsNet':>11s} | {'v6 Routed':>9s}")
    print("  " + "-" * 86)
    for k, (ex, ey) in suite.items():
        d6, t6, _ = v6.predict_batch(ex.numpy(), num_threads=8)
        v6_acc = float(np.mean(d6 == ey.numpy()) * 100.0)
        v6_rt = float(np.mean(t6 > 1) * 100.0)
        preds, _ = cascade.predict_batch(ex, num_threads=8)
        z_acc = float((preds == ey).float().mean().item() * 100.0)
        e_acc = eval_ecaps(ec, ex, ey)
        print(f"  {k:20s} | {v6_acc:18.2f}% | {z_acc:15.2f}% | {e_acc:10.2f}% | {v6_rt:8.2f}%")

    print("\n=== Zero-Shot Unseen System Printed Fonts (Discovered Automatically on Your OS) ===")
    names, fc_x, fc_y, fw_x, fw_y = discover_and_render_system_fonts()
    print(f"  Discovered {len(names)} distinct Latin fonts ({len(fc_x)} clean, {len(fw_x)} wild samples)")
    for tag, fx, fy in [("fonts_clean", fc_x, fc_y), ("fonts_wild", fw_x, fw_y)]:
        d6, t6, _ = v6.predict_batch(fx.numpy(), num_threads=8)
        v6_acc = float(np.mean(d6 == fy.numpy()) * 100.0)
        v6_rt = float(np.mean(t6 > 1) * 100.0)
        preds, _ = cascade.predict_batch(fx, num_threads=8)
        z_acc = float((preds == fy).float().mean().item() * 100.0)
        e_acc = eval_ecaps(ec, fx, fy)
        err_ratio = (100.0 - e_acc) / max(100.0 - v6_acc, 1e-4)
        print(f"  {tag:20s} | {v6_acc:18.2f}% | {z_acc:15.2f}% | {e_acc:10.2f}% | {v6_rt:8.2f}%  ({err_ratio:.1f}x fewer errors!)")
    v6.close()


if __name__ == "__main__":
    main()
