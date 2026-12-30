"""Portable ctypes bridge to the fused C99 v3 white-box field extractor & Stage-1 inference engine."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import numpy as np
import torch

N_FIELD_CH = 16
N_INV = 10
AUG_PARAM_DIM = 39

_CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "field_extract_v3.c"
_LIB: ctypes.CDLL | None = None


def compile_c99_shared(csrc: Path, so_path: Path) -> None:
    """Compile a self-contained C99 source file cleanly across Linux/macOS and x86_64/ARM64."""
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not cc:
        raise RuntimeError("No C compiler found (tried $CC, gcc, clang, cc). Please install gcc or clang.")

    flag_attempts = [
        ["-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math", "-fopenmp", "-shared", "-fPIC"],
        ["-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math", "-shared", "-fPIC"],
        ["-O3", "-shared", "-fPIC"],
    ]
    last_err: Exception | None = None
    for flags in flag_attempts:
        cmd = [cc, *flags, str(csrc), "-o", str(so_path), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return
        last_err = RuntimeError(f"Command {' '.join(cmd)} failed:\n{res.stderr}")
    raise last_err if last_err is not None else RuntimeError("C99 compilation failed")


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    arch = platform.machine()
    so_path = _CSRC_PATH.parent / f"libfield_extract_v3_{arch}{ext}"
    if (not so_path.exists()) or (_CSRC_PATH.stat().st_mtime > so_path.stat().st_mtime):
        compile_c99_shared(_CSRC_PATH, so_path)

    lib = ctypes.CDLL(str(so_path))
    f_ptr = ctypes.POINTER(ctypes.c_float)
    lib.extract_batch_fields.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        f_ptr, f_ptr, f_ptr, f_ptr,
    ]
    lib.extract_batch_fields.restype = None
    lib.infer_zebra_field_v3_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        f_ptr,
        f_ptr, f_ptr, f_ptr,
        f_ptr, f_ptr, f_ptr,
        f_ptr, f_ptr, f_ptr,
        f_ptr, f_ptr, f_ptr,
        f_ptr, f_ptr, f_ptr,
        f_ptr, f_ptr,
        f_ptr, f_ptr,
        f_ptr, f_ptr,
        f_ptr,
    ]
    lib.infer_zebra_field_v3_batch.restype = None
    _LIB = lib
    return lib


def sample_canonical_aug_params(
    B: int,
    max_angle_deg: float = 11.0,
    max_aspect_jitter: float = 0.09,
    elastic_std: float = 0.032,
    gamma_range: tuple[float, float] = (0.82, 1.22),
    max_shift: float = 0.055,
    max_shear: float = 0.14,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample single-pass canonical-frame augmentation parameters [B, 39] (zero double-blur)."""
    r = rng if rng is not None else np.random.default_rng()
    params = np.zeros((B, AUG_PARAM_DIM), dtype=np.float32)
    params[:, 0] = r.uniform(-max_angle_deg, max_angle_deg, size=B) * (math.pi / 180.0)
    params[:, 1] = r.uniform(1.0 - max_aspect_jitter, 1.0 + max_aspect_jitter, size=B)
    params[:, 2] = r.uniform(1.0 - max_aspect_jitter, 1.0 + max_aspect_jitter, size=B)
    params[:, 3] = np.exp(r.uniform(math.log(gamma_range[0]), math.log(gamma_range[1]), size=B))
    params[:, 4] = r.uniform(-max_shift, max_shift, size=B)
    params[:, 5] = r.uniform(-max_shift, max_shift, size=B)
    dx = r.normal(0.0, elastic_std, size=(B, 16)).astype(np.float32)
    dy = r.normal(0.0, elastic_std, size=(B, 16)).astype(np.float32)
    params[:, 6:22] = np.clip(dx, -0.14, 0.14)
    params[:, 22:38] = np.clip(dy, -0.14, 0.14)
    params[:, 38] = r.uniform(-max_shear, max_shear, size=B)
    return np.ascontiguousarray(params)


def extract_analytic_fields_c99(
    raw_imgs: torch.Tensor,
    augment: bool = False,
    aug_params: np.ndarray | None = None,
    deskew_strength: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused C99 white-box canonicalizer + 16-channel analytic field extractor."""
    lib = _load_lib()
    dev = raw_imgs.device
    B = raw_imgs.shape[0]
    imgs_np = np.ascontiguousarray(
        raw_imgs.detach().to("cpu", dtype=torch.float32).numpy().reshape(B, 784)
    )
    fields = np.empty((B, N_FIELD_CH, 28, 28), dtype=np.float32)
    inv = np.empty((B, N_INV), dtype=np.float32)

    f_ptr = ctypes.POINTER(ctypes.c_float)
    n_threads = min(max(int(torch.get_num_threads()), 1), 24)
    if augment:
        if aug_params is None:
            aug_params = sample_canonical_aug_params(B)
        aug_c = np.ascontiguousarray(aug_params, dtype=np.float32)
        aug_ptr = aug_c.ctypes.data_as(f_ptr)
        aug_flag = 1
    else:
        aug_ptr = ctypes.cast(0, f_ptr)
        aug_flag = 0

    lib.extract_batch_fields(
        B, n_threads, float(deskew_strength), aug_flag,
        imgs_np.ctypes.data_as(f_ptr), aug_ptr,
        fields.ctypes.data_as(f_ptr), inv.ctypes.data_as(f_ptr),
    )
    return torch.from_numpy(fields).to(dev), torch.from_numpy(inv).to(dev)


class ZebraFieldV3C99Runner:
    """Zero-dependency fused C99 deployment engine for trained ZebraFieldV3 models."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.lib = _load_lib()
        self.f_ptr = ctypes.POINTER(ctypes.c_float)
        self.deskew_strength = float(getattr(model, "deskew_strength", 0.85))

        def grab(t: torch.Tensor) -> np.ndarray:
            return np.ascontiguousarray(t.detach().cpu().float().numpy())

        self._arrays = [
            grab(model.s28[0].weight), grab(model.s28[1].weight), grab(model.s28[1].bias),
            grab(model.s28[3].weight), grab(model.s28[4].weight), grab(model.s28[4].bias),
            grab(model.s28[6].weight), grab(model.s28[7].weight), grab(model.s28[7].bias),
            grab(model.s12[0].weight), grab(model.s12[1].weight), grab(model.s12[1].bias),
            grab(model.s12[3].weight), grab(model.s12[4].weight), grab(model.s12[4].bias),
            grab(model.cap_sp.weight), grab(model.cap_sp.bias),
            grab(model.cap_norm.weight), grab(model.cap_norm.bias),
            grab(model.head[1].weight), grab(model.head[1].bias),
        ]
        self._ptrs = [a.ctypes.data_as(self.f_ptr) for a in self._arrays]

    def __call__(self, raw_imgs: torch.Tensor | np.ndarray, num_threads: int = 1) -> np.ndarray:
        if isinstance(raw_imgs, torch.Tensor):
            imgs_np = np.ascontiguousarray(raw_imgs.detach().cpu().float().numpy())
        else:
            imgs_np = np.ascontiguousarray(raw_imgs, dtype=np.float32)
        B = imgs_np.shape[0]
        out = np.empty((B, 10), dtype=np.float32)
        self.lib.infer_zebra_field_v3_batch(
            B, num_threads, self.deskew_strength,
            imgs_np.ctypes.data_as(self.f_ptr),
            *self._ptrs,
            out.ctypes.data_as(self.f_ptr),
        )
        return out
