"""Train Stage-1 ZebraField-v3 (14,506 params) from scratch on official MNIST (zero test peeking)."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from zebra_mnist.data import DATA_ROOT, load_mnist
from zebra_mnist.field_ops_v3 import extract_analytic_fields_c99, sample_canonical_aug_params
from zebra_mnist.models import ZebraFieldV3


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-1 ZebraField-v3 (14.5k params) from scratch.")
    parser.add_argument("--deskew", type=float, default=0.85)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--out", type=Path, default=ROOT / "weights" / "ZebraFieldV3_d85_retrained.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Strictly load ONLY training data during training (test set discarded!)
    train_x, train_y, _, _ = load_mnist(DATA_ROOT)
    N = len(train_x)
    dev = torch.device(device)
    ty = train_y.to(dev)

    model = ZebraFieldV3(dropout=0.10, deskew_strength=args.deskew).to(dev)
    ema = copy.deepcopy(model)
    ema_ps, m_ps = list(ema.parameters()), list(model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    g = torch.Generator(device=dev).manual_seed(args.seed)

    clean_f, clean_inv = extract_analytic_fields_c99(train_x, augment=False, deskew_strength=args.deskew)
    t0 = time.perf_counter()
    model.train()

    for ep in range(args.epochs):
        if ep < args.epochs - 10:
            ap = sample_canonical_aug_params(
                N, max_angle_deg=11.0, max_aspect_jitter=0.09, elastic_std=0.032,
                gamma_range=(0.82, 1.22), max_shift=0.055, max_shear=0.14, rng=rng,
            )
            ep_f, ep_inv = extract_analytic_fields_c99(train_x, augment=True, aug_params=ap, deskew_strength=args.deskew)
            torch.nan_to_num_(ep_f, nan=0.0, posinf=0.0, neginf=0.0)
            torch.nan_to_num_(ep_inv, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            ep_f, ep_inv = clean_f, clean_inv

        if ep < 3:
            for pg in opt.param_groups:
                pg["lr"] = args.lr * float(ep + 1) / 3.0

        perm = torch.randperm(N, generator=g, device=dev)
        perm_c = perm.cpu()
        ep_loss, nb = 0.0, 0
        alpha_ema = 0.010 if ep < 10 else 0.003

        for i in range(0, N, args.batch_size):
            idx_c, idx_g = perm_c[i : i + args.batch_size], perm[i : i + args.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(
                model.forward_from_fields(ep_f[idx_c].to(dev), ep_inv[idx_c].to(dev)),
                ty[idx_g],
                label_smoothing=0.03,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_ps, m_ps, alpha_ema)
            ep_loss += float(loss.item())
            nb += 1

        if ep >= 3:
            sched.step()
        if (ep + 1) % 25 == 0 or ep == args.epochs - 1:
            print(f"[ZebraFieldV3] ep {ep+1:3d}/{args.epochs} | loss={ep_loss/max(nb,1):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    ema.eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ema.state_dict(), args.out)
    print(f"Saved Stage-1 checkpoint to {args.out}")


if __name__ == "__main__":
    main()
