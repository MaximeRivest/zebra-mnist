"""Zero-shot OOD stress suite & system printed-font transfer evaluation (Zebra Cascade vs Efficient-CapsNet)."""

from __future__ import annotations

from pathlib import Path
import torch

from zebra_mnist import ZebraCascade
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

    cascade = ZebraCascade.from_pretrained(WEIGHTS_DIR, margin_threshold=0.85)
    ec = EfficientCapsNet().eval()
    ec.load_state_dict(torch.load(WEIGHTS_DIR / "EfficientCapsNet_s42.pt", map_location="cpu", weights_only=True))

    print("=== Zero-Shot OOD Stress Suite (Trained ONLY on Official MNIST) ===")
    print(f"  {'Benchmark':22s} | {'ZebraHVC-v5 Cascade':>20s} | {'Efficient-CapsNet':>18s} | {'Routed %':>8s}")
    print("  " + "-" * 78)
    for k, (ex, ey) in suite.items():
        preds, r_frac = cascade.predict_batch(ex, num_threads=8)
        z_acc = float((preds == ey).float().mean().item() * 100.0)
        e_acc = eval_ecaps(ec, ex, ey)
        print(f"  {k:22s} | {z_acc:19.2f}% | {e_acc:17.2f}% | {r_frac*100:7.2f}%")

    print("\n=== Zero-Shot Unseen System Printed Fonts (Discovered Automatically on Your OS) ===")
    names, fc_x, fc_y, fw_x, fw_y = discover_and_render_system_fonts()
    print(f"  Discovered {len(names)} distinct Latin fonts ({len(fc_x)} clean, {len(fw_x)} wild samples)")
    for tag, fx, fy in [("fonts_clean", fc_x, fc_y), ("fonts_wild", fw_x, fw_y)]:
        preds, r_frac = cascade.predict_batch(fx, num_threads=8)
        z_acc = float((preds == fy).float().mean().item() * 100.0)
        e_acc = eval_ecaps(ec, fx, fy)
        err_ratio = (100.0 - e_acc) / max(100.0 - z_acc, 1e-4)
        print(f"  {tag:22s} | {z_acc:19.2f}% | {e_acc:17.2f}% | {r_frac*100:7.2f}%  ({err_ratio:.1f}x fewer errors!)")


if __name__ == "__main__":
    main()
