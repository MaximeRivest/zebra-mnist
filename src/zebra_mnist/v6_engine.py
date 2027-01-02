"""Zero-PyTorch ctypes runtime + verified .zv6 binary blob exporter for Zebra-v6.

Importing this module NEVER imports torch. Runtime inference depends strictly on
Python stdlib + numpy + the compiled C99 shared library (`libzebra_v6_<arch>.so`).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import zlib
import numpy as np

# Fail-closed status codes (must match zebra_v6_engine.h)
ZV6_OK = 0
ZV6_ERR_NULL = -1
ZV6_ERR_NONFINITE = -2
ZV6_ERR_BLANK = -3
ZV6_ERR_SATURATED = -4
ZV6_ERR_BLOB = -5
ZV6_ERR_ALLOC = -6

# Tensor quantization types
ZV6_QT_FP32 = 0
ZV6_QT_INT8_CH = 1
ZV6_QT_NF4_G32 = 2
ZV6_QT_INT4_G32 = 3
ZV6_QT_FP16 = 4

# Tier-1 architectures
ZV6_T1_ZFV3 = 1
ZV6_T1_DWSEP = 2

# Canonicalization modes
ZV6_CANON_MOMENT = 0
ZV6_CANON_RAW = 1
ZV6_CANON_MINMOD = 2

# Header flags
ZV6_FLAG_DIAL_HOMOLOGY = 1 << 0

# Exact NF4 & INT4 codebooks matching zebra_v6_engine.c
NF4_LUT = np.array([
    -1.00000000, -0.69619280, -0.52507305, -0.39491749,
    -0.28444138, -0.18477343, -0.09105004,  0.00000000,
     0.07958030,  0.16093020,  0.24611230,  0.33791524,
     0.44070983,  0.56261700,  0.72295684,  1.00000000,
], dtype=np.float32)

INT4_LUT = np.array([
    -1.0, -1.0, -6.0/7.0, -5.0/7.0, -4.0/7.0, -3.0/7.0, -2.0/7.0, -1.0/7.0,
     0.0,  1.0/7.0,  2.0/7.0,  3.0/7.0,  4.0/7.0,  5.0/7.0,  6.0/7.0,  1.0,
], dtype=np.float32)

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_CSRC_FILE = _CSRC_DIR / "zebra_v6_engine.c"
_HDR_FILE = _CSRC_DIR / "zebra_v6_engine.h"
_LIBS: dict[str, ctypes.CDLL] = {}


class Zv6Result(ctypes.Structure):
    _fields_ = [
        ("digit", ctypes.c_int32),
        ("status", ctypes.c_int32),
        ("tier_used", ctypes.c_int32),
        ("margin", ctypes.c_float),
        ("top1_prob", ctypes.c_float),
        ("logits", ctypes.c_float * 10),
    ]


def compile_v6_library(scalar: bool = False, force: bool = False) -> Path:
    """Compile zebra_v6_engine.c for native SIMD or forced ISO C99 scalar fallback."""
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    arch = platform.machine()
    tag = "scalar" if scalar else arch
    so_path = _CSRC_DIR / f"libzebra_v6_{tag}{ext}"

    src_mtime = max(_CSRC_FILE.stat().st_mtime, _HDR_FILE.stat().st_mtime)
    if (not force) and so_path.exists() and so_path.stat().st_mtime >= src_mtime:
        return so_path

    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not cc:
        raise RuntimeError("No C99 compiler found (gcc/clang/cc).")

    base = ["-std=c99", "-O3", "-fno-math-errno", "-fno-trapping-math", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC"]
    if scalar:
        attempts = [
            [*base, "-DZEBRA_FORCE_SCALAR", "-fopenmp"],
            [*base, "-DZEBRA_FORCE_SCALAR"],
        ]
    else:
        attempts = [
            [*base, "-march=native", "-fopenmp"],
            [*base, "-march=native"],
            [*base],
        ]
    last_err = ""
    for flags in attempts:
        cmd = [cc, *flags, str(_CSRC_FILE), "-lm", "-o", str(so_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return so_path
        last_err = res.stderr
    raise RuntimeError(f"Failed compiling zebra_v6_engine.c:\n{last_err}")


def load_v6_lib(scalar: bool = False) -> ctypes.CDLL:
    key = "scalar" if scalar else platform.machine()
    if key in _LIBS:
        return _LIBS[key]
    so_path = compile_v6_library(scalar=scalar)
    lib = ctypes.CDLL(str(so_path))

    c_vp = ctypes.c_void_p
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_ip = ctypes.POINTER(ctypes.c_int)

    lib.zv6_crc32.argtypes = [c_u8p, ctypes.c_size_t]
    lib.zv6_crc32.restype = ctypes.c_uint32
    lib.zv6_simd_backend.argtypes = []
    lib.zv6_simd_backend.restype = ctypes.c_char_p

    lib.zv6_load_blob.argtypes = [c_u8p, ctypes.c_size_t, c_ip]
    lib.zv6_load_blob.restype = c_vp
    lib.zv6_load_file.argtypes = [ctypes.c_char_p, c_ip]
    lib.zv6_load_file.restype = c_vp
    lib.zv6_free.argtypes = [c_vp]
    lib.zv6_free.restype = None

    lib.zv6_total_weight_bytes.argtypes = [c_vp]
    lib.zv6_total_weight_bytes.restype = ctypes.c_size_t
    lib.zv6_tier1_weight_bytes.argtypes = [c_vp]
    lib.zv6_tier1_weight_bytes.restype = ctypes.c_size_t
    lib.zv6_stage2_weight_bytes.argtypes = [c_vp]
    lib.zv6_stage2_weight_bytes.restype = ctypes.c_size_t
    lib.zv6_blob_size.argtypes = [c_vp]
    lib.zv6_blob_size.restype = ctypes.c_size_t
    lib.zv6_set_thresholds.argtypes = [c_vp, ctypes.c_float, ctypes.c_float, ctypes.c_uint32]
    lib.zv6_set_thresholds.restype = None

    lib.zv6_predict_single.argtypes = [c_vp, c_fp, ctypes.POINTER(Zv6Result)]
    lib.zv6_predict_single.restype = ctypes.c_int
    lib.zv6_predict_batch.argtypes = [c_vp, c_fp, ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_fp, c_fp]
    lib.zv6_predict_batch.restype = ctypes.c_int

    lib.zv6_eval_tier1_only.argtypes = [c_vp, c_fp, c_fp]
    lib.zv6_eval_tier1_only.restype = ctypes.c_int
    lib.zv6_eval_view_only.argtypes = [c_vp, ctypes.c_int, c_fp, c_fp]
    lib.zv6_eval_view_only.restype = ctypes.c_int

    lib.zv6_extract_batch_v3.argtypes = [
        c_fp, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_fp, c_fp, c_fp,
    ]
    lib.zv6_extract_batch_v3.restype = None

    lib.zv6_extract_batch_v4.argtypes = [
        c_fp, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_fp, c_fp, c_fp,
    ]
    lib.zv6_extract_batch_v4.restype = None

    _LIBS[key] = lib
    return lib


class ZebraV6Runtime:
    """Pure-C99 zero-PyTorch runtime wrapper around a verified .zv6 engine handle."""

    def __init__(self, blob_or_path: bytes | bytearray | Path | str, scalar: bool = False) -> None:
        self.lib = load_v6_lib(scalar=scalar)
        self.scalar = scalar
        err = ctypes.c_int(0)
        if isinstance(blob_or_path, (bytes, bytearray)):
            buf = np.frombuffer(blob_or_path, dtype=np.uint8)
            self._handle = self.lib.zv6_load_blob(
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(buf), ctypes.byref(err)
            )
        else:
            p = str(blob_or_path).encode("utf-8")
            self._handle = self.lib.zv6_load_file(p, ctypes.byref(err))
        if not self._handle:
            raise ValueError(f"Failed to load Zebra-v6 blob (err={err.value})")
        self._fp = ctypes.POINTER(ctypes.c_float)
        self._i32p = ctypes.POINTER(ctypes.c_int32)

    @classmethod
    def from_pretrained(
        cls,
        blob_path: Path | str | None = None,
        *,
        scalar: bool = False,
    ) -> "ZebraV6Runtime":
        """Load the pretrained CRC32-verified Zebra-v6 weight blob (zero PyTorch required)."""
        if blob_path is None:
            blob_path = Path(__file__).resolve().parents[2] / "weights" / "zebra_v6.zv6"
        return cls(Path(blob_path), scalar=scalar)

    def __enter__(self) -> "ZebraV6Runtime":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.zv6_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @property
    def backend(self) -> str:
        return self.lib.zv6_simd_backend().decode("ascii")

    @property
    def tier1_weight_bytes(self) -> int:
        return int(self.lib.zv6_tier1_weight_bytes(self._handle))

    @property
    def stage2_weight_bytes(self) -> int:
        return int(self.lib.zv6_stage2_weight_bytes(self._handle))

    @property
    def total_weight_bytes(self) -> int:
        return int(self.lib.zv6_total_weight_bytes(self._handle))

    @property
    def blob_size(self) -> int:
        return int(self.lib.zv6_blob_size(self._handle))

    def set_thresholds(self, tier1_thr: float, tier2_thr: float, tier2_policy: int = 1) -> None:
        self.lib.zv6_set_thresholds(self._handle, float(tier1_thr), float(tier2_thr), int(tier2_policy))

    def predict_single(self, img_28x28: np.ndarray) -> Zv6Result:
        arr = np.ascontiguousarray(img_28x28, dtype=np.float32)
        res = Zv6Result()
        self.lib.zv6_predict_single(self._handle, arr.ctypes.data_as(self._fp), ctypes.byref(res))
        return res

    def predict_batch(
        self, imgs: np.ndarray, num_threads: int = 1, return_logits: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(imgs, dtype=np.float32).reshape(-1, 784)
        B = arr.shape[0]
        digits = np.empty(B, dtype=np.int32)
        tiers = np.empty(B, dtype=np.int32)
        margins = np.empty(B, dtype=np.float32)
        if return_logits:
            logits = np.empty((B, 10), dtype=np.float32)
            l_ptr = logits.ctypes.data_as(self._fp)
        else:
            logits = None
            l_ptr = ctypes.cast(0, self._fp)
        self.lib.zv6_predict_batch(
            self._handle, arr.ctypes.data_as(self._fp), int(B), int(num_threads),
            digits.ctypes.data_as(self._i32p), tiers.ctypes.data_as(self._i32p),
            margins.ctypes.data_as(self._fp), l_ptr,
        )
        if return_logits:
            return digits, tiers, margins, logits  # type: ignore[return-value]
        return digits, tiers, margins

    def eval_tier1_batch(self, imgs: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(imgs, dtype=np.float32).reshape(-1, 784)
        B = arr.shape[0]
        out = np.empty((B, 10), dtype=np.float32)
        for i in range(B):
            rc = self.lib.zv6_eval_tier1_only(
                self._handle, arr[i].ctypes.data_as(self._fp), out[i].ctypes.data_as(self._fp)
            )
            if rc != ZV6_OK:
                raise RuntimeError(f"eval_tier1_only failed at i={i}: rc={rc}")
        return out

    def eval_view_batch(self, view_idx: int, imgs: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(imgs, dtype=np.float32).reshape(-1, 784)
        B = arr.shape[0]
        out = np.empty((B, 10), dtype=np.float32)
        for i in range(B):
            rc = self.lib.zv6_eval_view_only(
                self._handle, int(view_idx), arr[i].ctypes.data_as(self._fp), out[i].ctypes.data_as(self._fp)
            )
            if rc != ZV6_OK:
                raise RuntimeError(f"eval_view_only({view_idx}) failed at i={i}: rc={rc}")
        return out


ZebraV6 = ZebraV6Runtime


# =========================================================================
# Fast SIMD Field Extractors (Pure NumPy interface; torch-free)
# =========================================================================

def extract_v3_fields_np(
    imgs: np.ndarray,
    deskew_strength: float = 0.85,
    canon_mode: int = 0,
    add_log_ch: bool = False,
    aug_params: np.ndarray | None = None,
    num_threads: int = 1,
    scalar: bool = False,
    out_fields: np.ndarray | None = None,
    out_inv: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    lib = load_v6_lib(scalar=scalar)
    arr = np.ascontiguousarray(imgs, dtype=np.float32).reshape(-1, 784)
    B = arr.shape[0]
    n_ch = 17 if add_log_ch else 16
    fields = out_fields if out_fields is not None else np.empty((B, n_ch, 28, 28), dtype=np.float32)
    inv = out_inv if out_inv is not None else np.empty((B, 10), dtype=np.float32)
    fp = ctypes.POINTER(ctypes.c_float)
    if aug_params is not None:
        ap = np.ascontiguousarray(aug_params, dtype=np.float32)
        ap_ptr = ap.ctypes.data_as(fp)
        aug_flag = 1
    else:
        ap_ptr = ctypes.cast(0, fp)
        aug_flag = 0
    lib.zv6_extract_batch_v3(
        arr.ctypes.data_as(fp), int(B), int(num_threads),
        float(deskew_strength), int(canon_mode), int(1 if add_log_ch else 0),
        aug_flag, ap_ptr,
        fields.ctypes.data_as(fp), inv.ctypes.data_as(fp),
    )
    return fields, inv


def extract_v4_fields_np(
    imgs: np.ndarray,
    deskew_strength: float = 0.85,
    canon_mode: int = 0,
    use_dial_homology: bool = True,
    aug_params: np.ndarray | None = None,
    num_threads: int = 1,
    scalar: bool = False,
    out_fields: np.ndarray | None = None,
    out_inv: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    lib = load_v6_lib(scalar=scalar)
    arr = np.ascontiguousarray(imgs, dtype=np.float32).reshape(-1, 784)
    B = arr.shape[0]
    fields = out_fields if out_fields is not None else np.empty((B, 20, 28, 28), dtype=np.float32)
    inv = out_inv if out_inv is not None else np.empty((B, 16), dtype=np.float32)
    fp = ctypes.POINTER(ctypes.c_float)
    if aug_params is not None:
        ap = np.ascontiguousarray(aug_params, dtype=np.float32)
        ap_ptr = ap.ctypes.data_as(fp)
        aug_flag = 1
    else:
        ap_ptr = ctypes.cast(0, fp)
        aug_flag = 0
    lib.zv6_extract_batch_v4(
        arr.ctypes.data_as(fp), int(B), int(num_threads),
        float(deskew_strength), int(canon_mode), int(1 if use_dial_homology else 0),
        aug_flag, ap_ptr,
        fields.ctypes.data_as(fp), inv.ctypes.data_as(fp),
    )
    return fields, inv


# =========================================================================
# Verified .zv6 Binary Blob Packer + Quantizers (FP32 / FP16 / INT8 / NF4)
# =========================================================================

def _align4(n: int) -> int:
    return (n + 3) & ~3


def _align16(n: int) -> int:
    return (n + 15) & ~15


def encode_tensor(arr: np.ndarray, qtype: int) -> tuple[bytes, tuple[int, int, int, int]]:
    """Quantize and pack a float32 tensor into exact .zv6 byte layout."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    shape = list(a.shape)
    while len(shape) < 4:
        shape.append(1)
    dims = (int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3]))
    flat = a.reshape(-1)
    numel = int(flat.size)

    if qtype == ZV6_QT_FP32:
        return flat.astype("<f4").tobytes(), dims
    if qtype == ZV6_QT_FP16:
        return flat.astype("<f2").tobytes(), dims
    if qtype == ZV6_QT_INT8_CH:
        dim0 = dims[0]
        rows = flat.reshape(dim0, -1)
        amax = np.maximum(np.max(np.abs(rows), axis=1), 1e-8)
        scales_fp16 = (amax / 127.0).astype("<f2")
        scales_f32 = scales_fp16.astype(np.float32)[:, None]
        q = np.clip(np.rint(rows / np.maximum(scales_f32, 1e-12)), -127, 127).astype(np.int8)
        sc_bytes = scales_fp16.tobytes()
        if len(sc_bytes) % 4 != 0:
            sc_bytes += b"\x00" * (4 - (len(sc_bytes) % 4))
        return sc_bytes + q.tobytes(), dims
    if qtype in (ZV6_QT_NF4_G32, ZV6_QT_INT4_G32):
        lut = NF4_LUT if qtype == ZV6_QT_NF4_G32 else INT4_LUT
        ng = (numel + 31) // 32
        pad_n = ng * 32 - numel
        padded = np.concatenate([flat, np.zeros(pad_n, dtype=np.float32)]) if pad_n > 0 else flat
        groups = padded.reshape(ng, 32)
        amax = np.maximum(np.max(np.abs(groups), axis=1), 1e-8)
        scales_fp16 = amax.astype("<f2")
        scales_f32 = np.maximum(scales_fp16.astype(np.float32), 1e-12)[:, None]
        normed = np.clip(groups / scales_f32, -1.0, 1.0)
        # Snap to exact nearest LUT centroid
        dists = np.abs(normed[:, :, None] - lut[None, None, :])
        idx = np.argmin(dists, axis=-1).astype(np.uint8).reshape(-1)[:numel]
        if numel % 2 == 1:
            idx_p = np.concatenate([idx, np.zeros(1, dtype=np.uint8)])
        else:
            idx_p = idx
        packed = (idx_p[0::2] | (idx_p[1::2] << 4)).astype(np.uint8)
        sc_bytes = scales_fp16.tobytes()
        if len(sc_bytes) % 4 != 0:
            sc_bytes += b"\x00" * (4 - (len(sc_bytes) % 4))
        return sc_bytes + packed.tobytes(), dims
    raise ValueError(f"Unsupported qtype={qtype}")


def fold_bn_affine(sd: dict[str, np.ndarray], prefix: str, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Convert BatchNorm2d (weight, bias, running_mean, running_var) to exact (scale, bias)."""
    w = sd[f"{prefix}.weight"].astype(np.float64)
    b = sd[f"{prefix}.bias"].astype(np.float64)
    mean = sd[f"{prefix}.running_mean"].astype(np.float64)
    var = sd[f"{prefix}.running_var"].astype(np.float64)
    inv_std = 1.0 / np.sqrt(var + eps)
    scale = (w * inv_std).astype(np.float32)
    bias = (b - mean * w * inv_std).astype(np.float32)
    return scale, bias


def extract_zfv3_tensors(
    sd: dict[str, np.ndarray],
    w_qtype: int = ZV6_QT_FP32,
    head_qtype: int | None = None,
    norm_qtype: int = ZV6_QT_FP32,
) -> list[tuple[np.ndarray, int]]:
    """Extract ordered tensor list for exact ZebraFieldV3 (21 tensors)."""
    hq = w_qtype if head_qtype is None else head_qtype
    return [
        (sd["s28.0.weight"], w_qtype), (sd["s28.1.weight"], norm_qtype), (sd["s28.1.bias"], norm_qtype),
        (sd["s28.3.weight"], w_qtype), (sd["s28.4.weight"], norm_qtype), (sd["s28.4.bias"], norm_qtype),
        (sd["s28.6.weight"], w_qtype), (sd["s28.7.weight"], norm_qtype), (sd["s28.7.bias"], norm_qtype),
        (sd["s12.0.weight"], w_qtype), (sd["s12.1.weight"], norm_qtype), (sd["s12.1.bias"], norm_qtype),
        (sd["s12.3.weight"], w_qtype), (sd["s12.4.weight"], norm_qtype), (sd["s12.4.bias"], norm_qtype),
        (sd["cap_sp.weight"], hq), (sd["cap_sp.bias"], norm_qtype),
        (sd["cap_norm.weight"], norm_qtype), (sd["cap_norm.bias"], norm_qtype),
        (sd["head.1.weight"], hq), (sd["head.1.bias"], norm_qtype),
    ]


def extract_tier1_dwsep_tensors(
    sd: dict[str, np.ndarray],
    dw_mode: int = 0,
    has_film: bool = True,
    use_bn: bool = False,
    w_qtype: int = ZV6_QT_NF4_G32,
    dw_qtype: int = ZV6_QT_INT8_CH,
    head_qtype: int = ZV6_QT_INT8_CH,
    norm_qtype: int = ZV6_QT_FP16,
) -> list[tuple[np.ndarray, int]]:
    """Extract ordered tensor list for ZebraV6Tier1 DW-Sep architecture."""
    def grab_norm(pfx: str) -> list[tuple[np.ndarray, int]]:
        if use_bn:
            sc, bi = fold_bn_affine(sd, pfx)
            return [(sc, norm_qtype), (bi, norm_qtype)]
        return [(sd[f"{pfx}.weight"], norm_qtype), (sd[f"{pfx}.bias"], norm_qtype)]

    out: list[tuple[np.ndarray, int]] = []
    # Stem
    out.append((sd["stem.0.weight"], w_qtype))
    out.extend(grab_norm("stem.1"))
    # DW-Sep Block 1
    out.append((sd["dw1.weight"], dw_qtype))
    if dw_mode == 1:
        out.extend(grab_norm("dw1_norm"))
    out.append((sd["pw1.weight"], w_qtype))
    out.extend(grab_norm("n1"))
    # DW-Sep Block 2
    out.append((sd["dw2.weight"], dw_qtype))
    if dw_mode == 1:
        out.extend(grab_norm("dw2_norm"))
    out.append((sd["pw2.weight"], w_qtype))
    out.extend(grab_norm("n2"))
    # Stage 2 dense 3x3
    out.append((sd["s12.0.weight"], w_qtype))
    out.extend(grab_norm("s12.1"))
    out.append((sd["s12.3.weight"], w_qtype))
    out.extend(grab_norm("s12.4"))
    # Optional FiLM
    if has_film:
        out.append((sd["film.0.weight"], head_qtype))
        out.append((sd["film.0.bias"], norm_qtype))
        out.append((sd["film.2.weight"], head_qtype))
        out.append((sd["film.2.bias"], norm_qtype))
    # HVC Head
    out.append((sd["cap_sp.weight"], head_qtype))
    out.append((sd["cap_sp.bias"], norm_qtype))
    out.append((sd["cap_norm.weight"], norm_qtype))
    out.append((sd["cap_norm.bias"], norm_qtype))
    out.append((sd["head.1.weight"], head_qtype))
    out.append((sd["head.1.bias"], norm_qtype))
    return out


def extract_hvc_view_tensors(
    sd: dict[str, np.ndarray],
    use_bn: bool,
    shared_heads: bool,
    raw_ch_only: bool = False,
    w_qtype: int = ZV6_QT_FP32,
    head_qtype: int | None = None,
    norm_qtype: int = ZV6_QT_FP32,
    sens_qtype: int | None = None,
) -> list[tuple[np.ndarray, int]]:
    """Extract ordered tensor list matching zv6_infer_hvc_from_fields in zebra_v6_engine.c."""
    hq = w_qtype if head_qtype is None else head_qtype
    sq = hq if sens_qtype is None else sens_qtype

    def grab_norm(pfx: str) -> list[tuple[np.ndarray, int]]:
        if use_bn:
            sc, bi = fold_bn_affine(sd, pfx)
            return [(sc, norm_qtype), (bi, norm_qtype)]
        return [(sd[f"{pfx}.weight"], norm_qtype), (sd[f"{pfx}.bias"], norm_qtype)]

    out: list[tuple[np.ndarray, int]] = []
    # Stem (sensitive first layer!)
    out.append((sd["stem.0.weight"], sq))
    out.extend(grab_norm("stem.1"))
    # Stage 1 (3 layers: 0,1 | 3,4 | 6,7)
    for idx in (0, 3, 6):
        out.append((sd[f"stage1.{idx}.weight"], w_qtype))
        out.extend(grab_norm(f"stage1.{idx+1}"))
    # Stage 2 (3 layers)
    for idx in (0, 3, 6):
        out.append((sd[f"stage2.{idx}.weight"], w_qtype))
        out.extend(grab_norm(f"stage2.{idx+1}"))
    # Stage 3 (4 layers: 0,1 | 3,4 | 6,7 | 9,10)
    for idx in (0, 3, 6, 9):
        out.append((sd[f"stage3.{idx}.weight"], w_qtype))
        out.extend(grab_norm(f"stage3.{idx+1}"))

    # Heads (depthwise spatial capsules & final classifiers use sq; dense proj uses hq!)
    if shared_heads:
        for hname, has_down in (("head1", True), ("head2", True), ("head3", False)):
            if has_down:
                out.append((sd[f"{hname}.down.0.weight"], sq))
                out.extend(grab_norm(f"{hname}.down.1"))
            out.append((sd[f"{hname}.cap_sp.weight"], sq))
            out.append((sd[f"{hname}.cap_sp.bias"], norm_qtype))
            out.append((sd[f"{hname}.cap_norm.weight"], norm_qtype))
            out.append((sd[f"{hname}.cap_norm.bias"], norm_qtype))
            out.append((sd[f"{hname}.head.1.weight"], sq))
            out.append((sd[f"{hname}.head.1.bias"], norm_qtype))
    else:
        for hname, has_inv in (("head1", False), ("head2", not raw_ch_only), ("head3", not raw_ch_only)):
            out.append((sd[f"{hname}.proj.0.weight"], hq))
            out.extend(grab_norm(f"{hname}.proj.1"))
            out.append((sd[f"{hname}.hvc.weight"], sq))
            out.append((sd[f"{hname}.hvc.bias"], norm_qtype))
            out.append((sd[f"{hname}.norm.weight"], norm_qtype))
            out.append((sd[f"{hname}.norm.bias"], norm_qtype))
            out.append((sd[f"{hname}.cls_w"], sq))
            out.append((sd[f"{hname}.cls_b"], norm_qtype))
            if has_inv:
                out.append((sd[f"{hname}.inv_head.weight"], sq))
                out.append((sd[f"{hname}.inv_head.bias"], norm_qtype))
    return out


def build_zv6_blob(
    tier1_cfg: dict,
    tier1_tensors: list[tuple[np.ndarray, int]],
    stage2_views: list[tuple[dict, list[tuple[np.ndarray, int]]]],
    *,
    flags: int = ZV6_FLAG_DIAL_HOMOLOGY,
    n_tier2_views: int = 2,
    tier1_margin_thr: float = 0.85,
    tier2_margin_thr: float = 0.90,
    tier2_policy: int = 1,
) -> bytes:
    """Pack Tier-1 + Stage-2/3 models into a single CRC32-verified .zv6 binary blob."""
    all_tensors: list[tuple[np.ndarray, int]] = []
    t1_first = 0
    t1_count = len(tier1_tensors)
    all_tensors.extend(tier1_tensors)

    # Assign shared field_group_id for views with identical (canon_mode, deskew_strength)
    fg_map: dict[tuple[int, int], int] = {}
    view_records: list[bytes] = []
    for vcfg, vtensors in stage2_views:
        v_first = len(all_tensors)
        v_count = len(vtensors)
        all_tensors.extend(vtensors)
        fg_key = (int(vcfg["canon_mode"]), int(round(float(vcfg["deskew_strength"]) * 1000)))
        if fg_key not in fg_map:
            fg_map[fg_key] = len(fg_map)
        gid = fg_map[fg_key]
        # Zv6HvcViewCfg (64 bytes = 16 fields: IfIIIIIIIII III f I)
        rec = struct.pack(
            "<IfIIIIIIIIIIIIfI",
            int(vcfg["canon_mode"]),
            float(vcfg["deskew_strength"]),
            int(1 if vcfg["use_bn"] else 0),
            int(1 if vcfg["shared_heads"] else 0),
            int(1 if vcfg.get("raw_ch_only", False) else 0),
            int(vcfg["c1"]), int(vcfg["c2"]), int(vcfg["c3"]), int(vcfg["c4"]),
            int(vcfg["cap_dim"]),
            v_first, v_count,
            int(vcfg.get("tier", 2)),
            gid,
            float(vcfg.get("view_weight", 1.0)),
            0,
        )
        assert len(rec) == 64
        view_records.append(rec)

    # Zv6Tier1Cfg (64 bytes: II f IIIIIIIIIIIIIIII => 20 fields? Check exact struct!)
    # Struct fields in zebra_v6_engine.h:
    # arch, canon_mode, deskew_strength(f), field_mode, c0..c4(5), g0..g4(5),
    # dw_mode, has_film, k_cap, first_tensor, n_tensors, reserved -> 20 * 4 = 80 bytes!
    t1_rec = struct.pack(
        "<IIfIIIIIIIIIIIIIIIII",
        int(tier1_cfg["arch"]),
        int(tier1_cfg["canon_mode"]),
        float(tier1_cfg["deskew_strength"]),
        int(tier1_cfg.get("field_mode", 0)),
        int(tier1_cfg["c0"]), int(tier1_cfg["c1"]), int(tier1_cfg["c2"]),
        int(tier1_cfg["c3"]), int(tier1_cfg["c4"]),
        int(tier1_cfg["g0"]), int(tier1_cfg["g1"]), int(tier1_cfg["g2"]),
        int(tier1_cfg["g3"]), int(tier1_cfg["g4"]),
        int(tier1_cfg.get("dw_mode", 0)),
        int(1 if tier1_cfg.get("has_film", False) else 0),
        int(tier1_cfg.get("k_cap", 2)),
        t1_first, t1_count, 0,
    )
    assert len(t1_rec) == 80

    hdr_size = 64
    cfg_offset = hdr_size
    cfg_bytes = t1_rec + b"".join(view_records)
    desc_offset = cfg_offset + len(cfg_bytes)
    n_tensors = len(all_tensors)
    desc_size = n_tensors * 32
    data_offset = _align16(desc_offset + desc_size)

    # Encode all tensors with 4-byte alignment
    cur_off = data_offset
    desc_chunks: list[bytes] = []
    payload_chunks: list[bytes] = []
    for arr, qt in all_tensors:
        raw, dims = encode_tensor(arr, qt)
        numel = int(np.asarray(arr).size)
        desc = struct.pack(
            "<IIIIIIII",
            int(qt), numel, dims[0], dims[1], dims[2], dims[3], cur_off, len(raw),
        )
        desc_chunks.append(desc)
        payload_chunks.append(raw)
        cur_off += len(raw)
        pad = _align4(cur_off) - cur_off
        if pad:
            payload_chunks.append(b"\x00" * pad)
            cur_off += pad

    total_size = cur_off
    pad_between = b"\x00" * (data_offset - (desc_offset + desc_size))
    body = cfg_bytes + b"".join(desc_chunks) + pad_between + b"".join(payload_chunks)

    # Build header with crc32=0, compute IEEE CRC32, then stamp crc32
    hdr_zero = struct.pack(
        "<4sIIIIIIIffIIIIII",
        b"ZV6\x00", 1, total_size, 0,
        int(flags), int(tier1_cfg["arch"]), len(stage2_views), int(n_tier2_views),
        float(tier1_margin_thr), float(tier2_margin_thr), int(tier2_policy),
        n_tensors, cfg_offset, desc_offset, data_offset, 0,
    )
    assert len(hdr_zero) == 64
    crc = zlib.crc32(hdr_zero + body) & 0xFFFFFFFF
    hdr = struct.pack(
        "<4sIIIIIIIffIIIIII",
        b"ZV6\x00", 1, total_size, crc,
        int(flags), int(tier1_cfg["arch"]), len(stage2_views), int(n_tier2_views),
        float(tier1_margin_thr), float(tier2_margin_thr), int(tier2_policy),
        n_tensors, cfg_offset, desc_offset, data_offset, 0,
    )
    blob = hdr + body
    assert len(blob) == total_size
    return blob
