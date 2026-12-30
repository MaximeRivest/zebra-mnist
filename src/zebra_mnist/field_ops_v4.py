"""Portable ctypes bridge to the C99 v4 Physics, Persistent Homology & Exact 2D SDF Engine."""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import numpy as np
import torch

from zebra_mnist.field_ops_v3 import compile_c99_shared

N_FIELD_CH_V4 = 20
N_INV_V4 = 16
N_AUG_PARAMS_V4 = 40

_CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "field_extract_v4.c"
_LIB_V4: ctypes.CDLL | None = None


def _load_v4_lib() -> ctypes.CDLL:
    global _LIB_V4
    if _LIB_V4 is not None:
        return _LIB_V4

    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    arch = platform.machine()
    so_path = _CSRC_PATH.parent / f"libfield_extract_v4_{arch}{ext}"
    if (not so_path.exists()) or (_CSRC_PATH.stat().st_mtime > so_path.stat().st_mtime):
        compile_c99_shared(_CSRC_PATH, so_path)

    lib = ctypes.CDLL(str(so_path))
    f_ptr = ctypes.POINTER(ctypes.c_float)
    lib.extract_batch_fields_v4.argtypes = [
        f_ptr, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        f_ptr, f_ptr, f_ptr,
    ]
    lib.extract_batch_fields_v4.restype = None
    _LIB_V4 = lib
    return lib


def sample_aug_params_v4(
    n: int,
    max_angle_deg: float = 16.0,
    max_aspect_jitter: float = 0.05,
    elastic_std: float = 0.0,
    gamma_range: tuple[float, float] = (0.88, 1.14),
    max_shift: float = 0.05,
    max_shear: float = 0.10,
    max_nib: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample [N, 40] continuous single-pass canonical augmentation parameters."""
    r = rng if rng is not None else np.random.default_rng()
    ap = np.zeros((n, N_AUG_PARAMS_V4), dtype=np.float32)
    ap[:, 0] = r.uniform(-max_angle_deg, max_angle_deg, size=n) * (np.pi / 180.0)
    ap[:, 1] = 1.0 + r.uniform(-max_aspect_jitter, max_aspect_jitter, size=n)
    ap[:, 2] = 1.0 + r.uniform(-max_aspect_jitter, max_aspect_jitter, size=n)
    ap[:, 3] = r.uniform(gamma_range[0], gamma_range[1], size=n)
    ap[:, 4] = r.uniform(-max_shift, max_shift, size=n)
    ap[:, 5] = r.uniform(-max_shift, max_shift, size=n)
    if elastic_std > 0.0:
        ap[:, 6:22] = r.normal(0.0, elastic_std, size=(n, 16))
        ap[:, 22:38] = r.normal(0.0, elastic_std, size=(n, 16))
    ap[:, 38] = r.uniform(-max_shear, max_shear, size=n)
    if max_nib > 0.0:
        nib = r.uniform(-max_nib, max_nib, size=n)
        ap[:, 39] = nib * (r.random(size=n) < 0.65)
    return np.ascontiguousarray(ap, dtype=np.float32)


def extract_fields_v4_c99(
    x: torch.Tensor,
    deskew_strength: float = 0.85,
    canon_mode: int = 0,
    augment: bool = False,
    aug_params: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract [N, 20, 28, 28] white-box physics/topology fields + [N, 16] invariants in C99."""
    lib = _load_v4_lib()
    x_np = np.ascontiguousarray(x.detach().cpu().numpy().reshape(-1, 784), dtype=np.float32)
    N = x_np.shape[0]
    out_f = np.empty((N, N_FIELD_CH_V4, 28, 28), dtype=np.float32)
    out_i = np.empty((N, N_INV_V4), dtype=np.float32)

    if augment:
        if aug_params is None:
            aug_params = sample_aug_params_v4(N)
        ap_np = np.ascontiguousarray(aug_params, dtype=np.float32)
        ap_ptr = ap_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        aug_flag = 1
    else:
        ap_ptr = ctypes.POINTER(ctypes.c_float)()
        aug_flag = 0

    lib.extract_batch_fields_v4(
        x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(N), float(deskew_strength), int(canon_mode), int(aug_flag),
        ap_ptr,
        out_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return torch.from_numpy(out_f), torch.from_numpy(out_i)
