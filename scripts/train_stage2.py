"""Train Stage-2 ZebraHVC-v5 views from scratch on official MNIST (zero test peeking).

Uses exact physical 4x4 pen-skip erasure upstream of persistent homology & 2D SDF extraction,
Byerly-style horizontal width compression, pure float32 precision, and EMA 0.999.

Usage:
    uv run python scripts/train_stage2.py --view hvc_d85_bn
    uv run python scripts/train_stage2.py --all
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from zebra_mnist.cascade import STAGE2_SPECS
from zebra_mnist.data import DATA_ROOT, load_mnist
from zebra_mnist.field_ops_v4 import extract_fields_v4_c99, sample_aug_params_v4
from zebra_mnist.models import ZebraHVC


ROOT = Path(__file__).resolve().parents[1]


def apply_pen_skip_erasure(x: torch.Tensor, rng: np.random.Generator, prob: float = 0.70, patch: int = 4) -> torch.Tensor:
    """Physically simulate pen-lift / stroke breaks on raw ink BEFORE persistent homology & SDF."""
    out = x.clone()
    arr = out.numpy()
    N = arr.shape[0]
    mask = rng.random(N) < prob
    rs = rng.integers(4, 24 - patch + 1, size=N)
    cs = rng.integers(4, 24 - patch + 1, size=N)
    for i in np.nonzero(mask)[0]:
        r0, c0 = int(rs[i]), int(cs[i])
        arr[i, 0, r0 : r0 + patch, c0 : c0 + patch] = 0.0
    return out


def sample_physics_aug(n: int, deskew: float, canon_mode: int, rng: np.random.Generator) -> np.ndarray:
    max_shear = 0.14 if (canon_mode == 1 or deskew < 0.2) else 0.10
    ap = sample_aug_params_v4(
        n,
        max_angle_deg=16.0,
        max_aspect_jitter=0.05,
        elastic_std=0.0,
        gamma_range=(0.88, 1.14),
        max_shift=0.10 if canon_mode == 1 else 0.05,
        max_shear=max_shear,
        max_nib=0.0,
        rng=rng,
    )
    ap[:, 1] = rng.uniform(0.75, 1.06, size=n).astype(np.float32)  # 0-25% width compression
    nib = rng.uniform(-0.14, 0.14, size=n).astype(np.float32)
    ap[:, 39] = nib * (rng.random(size=n) < 0.20)
    return np.ascontiguousarray(ap, dtype=np.float32)


def train_view(
    name: str,
    scale: str,
    use_bn: bool,
    shared_heads: bool,
    deskew: float,
    canon_mode: int,
    seed: int,
    lr: float,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    epochs: int,
    batch_size: int,
    device: str,
    out_dir: Path,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    ty = train_y.to(dev)
    N = len(train_x)

    model = ZebraHVC(
        scale=scale,
        dropout=0.06 if use_bn else 0.08,
        deskew_strength=deskew,
        canon_mode=canon_mode,
        use_bn=use_bn,
        shared_heads=shared_heads,
    ).to(dev)
    ema = copy.deepcopy(model)
    ema_ps, m_ps = list(ema.parameters()), list(model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr, foreach=True)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.982)
    g = torch.Generator(device=dev).manual_seed(seed)

    clean_f, clean_inv = extract_fields_v4_c99(train_x, deskew_strength=deskew, canon_mode=canon_mode)
    clean_f_g, clean_inv_g = clean_f.to(dev, non_blocking=True), clean_inv.to(dev, non_blocking=True)

    def _extract_ep(ep_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        lrng = np.random.default_rng(ep_seed)
        x_aug = apply_pen_skip_erasure(train_x, lrng, prob=0.70, patch=4)
        ap = sample_physics_aug(N, deskew, canon_mode, lrng)
        ef, ei = extract_fields_v4_c99(x_aug, deskew_strength=deskew, canon_mode=canon_mode, augment=True, aug_params=ap)
        torch.nan_to_num_(ef, nan=0.0, posinf=0.0, neginf=0.0)
        torch.nan_to_num_(ei, nan=0.0, posinf=0.0, neginf=0.0)
        return ef, ei

    ep_seeds = rng.integers(0, 2**31 - 1, size=epochs).tolist()
    t0 = time.perf_counter()
    model.train()

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_extract_ep, ep_seeds[0])
        for ep in range(epochs):
            ep_f, ep_inv = fut.result()
            fut = pool.submit(_extract_ep, ep_seeds[ep + 1]) if ep + 1 < epochs else None
            ep_f_g, ep_inv_g = ep_f.to(dev, non_blocking=True), ep_inv.to(dev, non_blocking=True)

            perm = torch.randperm(N, generator=g, device=dev)
            ep_loss = torch.zeros((), device=dev)
            nb = 0
            cur_alpha = 0.02 if ep < 5 else 0.001

            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                if len(idx) < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                z1, z2, z3 = model.forward_branches(ep_f_g[idx], ep_inv_g[idx])
                z_avg = (z1 + z2 + z3) / 3.0
                by = ty[idx]
                loss = (
                    0.20 * F.cross_entropy(z1, by)
                    + 0.30 * F.cross_entropy(z2, by)
                    + 0.35 * F.cross_entropy(z3, by)
                    + 1.00 * F.cross_entropy(z_avg, by)
                ) / 1.85
                loss.backward()
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(ema_ps, m_ps, cur_alpha)
                ep_loss += loss.detach()
                nb += 1

            sched.step()
            if (ep + 1) % 30 == 0 or ep == epochs - 1:
                print(
                    f"  [{name:11s}] ep {ep+1:3d}/{epochs} | loss={float(ep_loss.item())/max(nb,1):.5f} "
                    f"| lr={opt.param_groups[0]['lr']:.2e} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    if use_bn:
        ema.train()
        with torch.no_grad():
            for i in range(0, N, 256):
                _ = ema.forward_from_fields(clean_f_g[i : i + 256], clean_inv_g[i : i + 256])

    ema.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ZebraHVCv5_{name}.pt"
    torch.save(ema.state_dict(), out_path)
    print(f"Saved {out_path} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 ZebraHVC-v5 view(s) from scratch.")
    parser.add_argument("--view", choices=[s[0] for s in STAGE2_SPECS], help="Single view name to train.")
    parser.add_argument("--all", action="store_true", help="Train all 8 views sequentially.")
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "weights_retrained")
    args = parser.parse_args()

    if not args.view and not args.all:
        parser.error("Specify --view <name> or --all")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_x, train_y, _, _ = load_mnist(DATA_ROOT)
    specs = STAGE2_SPECS if args.all else [s for s in STAGE2_SPECS if s[0] == args.view]
    for name, scale, use_bn, shared_heads, dsk, cm, seed, lr in specs:
        train_view(name, scale, use_bn, shared_heads, dsk, cm, seed, lr, train_x, train_y, args.epochs, args.batch_size, device, args.out_dir)


if __name__ == "__main__":
    main()
