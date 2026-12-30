"""Datasets: Official MNIST, OOD stress suite (Slant, Rotate, Scale+Shift, StrokeWidth, USPS),
stratified k-shot splits, and system printed-font discovery/rendering."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import matplotlib.font_manager as fm
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
from torchvision import datasets


DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

SKIP_FONT_KEYWORDS = [
    "emoji", "symbol", "dingbat", "webding", "wingding", "awesome", "devicons",
    "octicons", "pomicons", "codicon", "material", "weather", "braille",
    "omarchy", "powerline", "propo", "nerd", "math", "unifont_csur", "unifont_upper",
    "hebrew", "arabic", "thai", "lao", "khmer", "myanmar", "tibetan", "cjk",
]


def load_mnist(
    data_dir: Path = DATA_ROOT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load official MNIST as float32 tensors in [0, 1] ([N, 1, 28, 28])."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tr = datasets.MNIST(root=str(data_dir), train=True, download=True)
    te = datasets.MNIST(root=str(data_dir), train=False, download=True)
    return (
        tr.data.float().unsqueeze(1) / 255.0,
        tr.targets.long(),
        te.data.float().unsqueeze(1) / 255.0,
        te.targets.long(),
    )


def make_stratified_subset(
    x: torch.Tensor, y: torch.Tensor, shots_per_class: int, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact balanced stratified subset with `shots_per_class` examples per digit."""
    g = torch.Generator().manual_seed(seed)
    indices = []
    for c in range(10):
        cls_idx = torch.nonzero(y == c, as_tuple=False).squeeze(1)
        perm = cls_idx[torch.randperm(len(cls_idx), generator=g)[:shots_per_class]]
        indices.append(perm)
    all_idx = torch.cat(indices, dim=0)
    all_idx = all_idx[torch.randperm(len(all_idx), generator=g)]
    return x[all_idx].clone(), y[all_idx].clone()


def _warp_affine_batch(
    x: torch.Tensor,
    angle_deg: torch.Tensor,
    shear_x: torch.Tensor,
    scale: torch.Tensor,
    tx: torch.Tensor,
    ty: torch.Tensor,
) -> torch.Tensor:
    N, _, H, W = x.shape
    coords = torch.linspace(-1.0, 1.0, H, device=x.device)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    gx = gx.unsqueeze(0).expand(N, -1, -1)
    gy = gy.unsqueeze(0).expand(N, -1, -1)
    rad = angle_deg * (math.pi / 180.0)
    cos_a = torch.cos(rad).view(N, 1, 1)
    sin_a = torch.sin(rad).view(N, 1, 1)
    sh = shear_x.view(N, 1, 1)
    sc = scale.view(N, 1, 1)
    ux = (gx - tx.view(N, 1, 1)) / sc
    uy = (gy - ty.view(N, 1, 1)) / sc
    ux = ux - sh * uy
    src_x = cos_a * ux + sin_a * uy
    src_y = -sin_a * ux + cos_a * uy
    grid = torch.stack([src_x, src_y], dim=-1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True).clamp(0.0, 1.0)


def build_ood_suite(
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    data_dir: Path = DATA_ROOT,
    seed: int = 123,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Deterministic zero-shot OOD stress suite (Slant, Rotate, Scale+Shift, StrokeWidth, USPS)."""
    N = test_x.shape[0]
    g = torch.Generator().manual_seed(seed)
    zeros = torch.zeros(N)
    ones = torch.ones(N)

    sign = torch.where(torch.rand(N, generator=g) < 0.5, -1.0, 1.0)
    shear = sign * (0.25 + 0.30 * torch.rand(N, generator=g))
    ood_slant = _warp_affine_batch(test_x, zeros, shear, ones, zeros, zeros)

    sign = torch.where(torch.rand(N, generator=g) < 0.5, -1.0, 1.0)
    angle = sign * (14.0 + 14.0 * torch.rand(N, generator=g))
    ood_rotate = _warp_affine_batch(test_x, angle, zeros, ones, zeros, zeros)

    low_hi = torch.rand(N, generator=g) < 0.5
    scale = torch.where(
        low_hi,
        0.60 + 0.20 * torch.rand(N, generator=g),
        1.15 + 0.17 * torch.rand(N, generator=g),
    )
    tx = (torch.rand(N, generator=g) * 2.0 - 1.0) * (3.5 / 14.0)
    ty = (torch.rand(N, generator=g) * 2.0 - 1.0) * (3.5 / 14.0)
    ood_scale_shift = _warp_affine_batch(test_x, zeros, zeros, scale, tx, ty)

    half = N // 2
    thin = -F.max_pool2d(-test_x[:half], kernel_size=2, stride=1, padding=0)
    thin = F.pad(thin, (0, 1, 0, 1))
    thin = (thin / thin.amax(dim=(2, 3), keepdim=True).clamp(min=1e-4)).clamp(0.0, 1.0)
    thick = F.max_pool2d(test_x[half:], kernel_size=3, stride=1, padding=1)
    ood_stroke = torch.cat([thin, thick], dim=0)

    suite: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
        "clean": (test_x, test_y),
        "ood_slant": (ood_slant, test_y),
        "ood_rotate": (ood_rotate, test_y),
        "ood_scale_shift": (ood_scale_shift, test_y),
        "ood_stroke_width": (ood_stroke, test_y),
    }

    try:
        usps = datasets.USPS(root=str(data_dir), train=False, download=True)
        ux = torch.tensor(usps.data, dtype=torch.float32).unsqueeze(1) / 255.0
        ux20 = F.interpolate(ux, size=(20, 20), mode="bilinear", align_corners=False)
        ux28 = F.pad(ux20, (4, 4, 4, 4), value=0.0).clamp(0.0, 1.0)
        suite["ood_usps"] = (ux28, torch.tensor(usps.targets, dtype=torch.long))
    except Exception as exc:
        print(f"[warn] Could not load USPS dataset: {exc}")
    return suite


def _render_digit_clean(font_path: str, digit: int, render_size: int = 48) -> np.ndarray | None:
    try:
        font = ImageFont.truetype(font_path, render_size)
    except Exception:
        return None
    canvas = Image.new("L", (96, 96), 0)
    ImageDraw.Draw(canvas).text((24, 16), str(digit), fill=255, font=font)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    ys, xs = np.where(arr > 0.05)
    if len(ys) < 10:
        return None
    crop = arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    h, w = crop.shape
    if h < 4 or w < 2:
        return None
    scale = 20.0 / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = np.asarray(
        Image.fromarray((crop * 255.0).astype(np.uint8), mode="L").resize((nw, nh), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    out = np.zeros((28, 28), dtype=np.float32)
    r0, c0 = (28 - nh) // 2, (28 - nw) // 2
    out[r0 : r0 + nh, c0 : c0 + nw] = resized
    mx = float(out.max())
    return out / mx if mx > 1e-4 else out


def _render_digit_wild(font_path: str, digit: int, rng: np.random.Generator) -> np.ndarray | None:
    pt_size = int(rng.integers(14, 25))
    try:
        font = ImageFont.truetype(font_path, pt_size)
    except Exception:
        return None
    canvas = Image.new("L", (48, 48), 0)
    ImageDraw.Draw(canvas).text((12, 8), str(digit), fill=255, font=font)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    ys, xs = np.where(arr > 0.05)
    if len(ys) < 6:
        return None
    crop = arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    h, w = crop.shape
    if h > 26 or w > 26:
        sc = 24.0 / float(max(h, w))
        nh, nw = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
        crop = np.asarray(
            Image.fromarray((crop * 255.0).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        h, w = crop.shape
    out = np.zeros((28, 28), dtype=np.float32)
    max_dy, max_dx = max(0, (28 - h) // 2 - 1), max(0, (28 - w) // 2 - 1)
    dy = int(rng.integers(-min(3, max_dy), min(3, max_dy) + 1)) if max_dy > 0 else 0
    dx = int(rng.integers(-min(3, max_dx), min(3, max_dx) + 1)) if max_dx > 0 else 0
    r0 = max(0, min(28 - h, (28 - h) // 2 + dy))
    c0 = max(0, min(28 - w, (28 - w) // 2 + dx))
    out[r0 : r0 + h, c0 : c0 + w] = crop
    mx = float(out.max())
    return out / mx if mx > 1e-4 else out


def discover_and_render_system_fonts(
    wild_repeats: int = 3, seed: int = 42
) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discover distinct valid Latin digit fonts installed on the current OS and render Clean & Wild sets."""
    all_fonts = sorted(set(fm.findSystemFonts()))
    candidates = [
        fp for fp in all_fonts
        if not Path(fp).name.lower().startswith("._")
        and not any(kw in Path(fp).name.lower() for kw in SKIP_FONT_KEYWORDS)
    ]
    seen_hashes: set[str] = set()
    clean_imgs, clean_ys, wild_imgs, wild_ys, kept = [], [], [], [], []
    rng = np.random.default_rng(seed)

    for fp in candidates:
        rendered_10 = []
        ok = True
        for d in range(10):
            img = _render_digit_clean(fp, d)
            if img is None:
                ok = False
                break
            rendered_10.append(img)
        if not ok:
            continue
        if min(
            np.abs(rendered_10[0] - rendered_10[1]).mean(),
            np.abs(rendered_10[2] - rendered_10[3]).mean(),
            np.abs(rendered_10[4] - rendered_10[7]).mean(),
        ) < 0.03:
            continue
        hsh = hashlib.md5((np.stack(rendered_10) * 15).astype(np.uint8).tobytes()).hexdigest()
        if hsh in seen_hashes:
            continue
        seen_hashes.add(hsh)
        kept.append(Path(fp).stem)
        for d, img in enumerate(rendered_10):
            clean_imgs.append(img)
            clean_ys.append(d)
            for _ in range(wild_repeats):
                wimg = _render_digit_wild(fp, d, rng)
                if wimg is not None:
                    wild_imgs.append(wimg)
                    wild_ys.append(d)

    return (
        kept,
        torch.from_numpy(np.stack(clean_imgs)[:, None, :, :]).float(),
        torch.tensor(clean_ys, dtype=torch.long),
        torch.from_numpy(np.stack(wild_imgs)[:, None, :, :]).float(),
        torch.tensor(wild_ys, dtype=torch.long),
    )
