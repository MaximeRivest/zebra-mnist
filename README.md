# Zebra-MNIST

**Zebra-v6 pushes the MNIST speed–memory–accuracy Pareto frontier further: `99.82%` accuracy (`18` errors / 10,000, 100% coverage) in `164 µs/glyph` (`6,093 glyphs/sec`) on 1 x86 CPU core — and `115 µs/glyph` (`8,715 glyphs/sec`) on 1 ARM64 NEON core — in 100% pure C99 with zero PyTorch at runtime, an `8.2 KB` truly L1d-resident fast stage (`257 KB` total runtime weight RAM across all 3 tiers), `31×` faster and `75×` fewer MACs than single-model SOTA.**

![MNIST Speed-Accuracy Pareto Frontier](assets/pareto_frontier.png)

## What's New in Zebra-v6

Building on Zebra-v5's white-box geometry + capsule architecture, **Zebra-v6** replaces the entire inference stack (including all Stage-2/3 multi-branch capsule views) with a standalone **pure-C99 SIMD engine** (`AVX2+FMA`, `ARM64 NEON`, and an exact `ISO C99` scalar fallback):

1. **Zero PyTorch at Runtime (`libzebra_v6`, `0 B` Writable Static State)**:
   * Single self-contained C99 library + **`268 KB` CRC32-verified `.zv6` binary blob** (`weights/zebra_v6.zv6`).
   * Thread-safe (`0 B` user writable static globals), `5/5` fail-closed safety guards (`NULL`, `NaN/Inf`, blank, saturated, and 1-bit tampered CRC32 blobs), and **`0 / 10,000` prediction mismatches** across x86_64 AVX2, ARM64 NEON, and ISO C99 scalar fallback.
2. **True Runtime L1d Residency (On-the-Fly 4-Bit / 8-Bit Dequantization)**:
   * Rather than unpacking quantized disk files into a full FP32 copy in RAM before running, Zebra-v6 decodes packed **`NF4_G32` (4-bit) / `INT8_CH` (8-bit)** weights **on the fly inside SIMD registers**.
   * **Tier 1 (`8.22 KB` true weight RAM — `25.7%` of a 32 KB L1d cache)** resolves **`98.15%`** of MNIST digits in **`130 µs`** on x86 (`91 µs` on ARM64 NEON).
   * **All 3 tiers combined (6 models total) occupy just `257.4 KB` of runtime weight RAM** — **`11.9×` smaller** than Zebra-v5 (`3.05 MB` FP32) and **`23.6×` smaller** than Byerly HVC (`6.06 MB`).
3. **3-Tier Progressive Consensus Cascade & Quantization-Lossless AdaBN**:
   * **Tier 1 (`11,162` params, DW-Sep `28×28` + Spatial HVC, `8.22 KB` L1d)**: exits immediately on high-margin digits (`98.15%`).
   * **Tier 2 (`2` orthogonal canonical `ZebraV6HVC` views, `1.45%` of digits)** and **Tier 3 (`3` additional diverse views including pixel-native & `minmod` stem-consistent deskew + `O(N)` 256-bucket Dial persistent homology, `0.40%` of digits)** resolve the hardest ambiguous cases.
   * **Pure-FP32 training + 1-pass `NF4_G32` AdaBN recalibration** preserves full 3-branch capsule diversity during training and absorbs 4-bit quantization shift directly into folded BatchNorm parameters at zero extra byte or latency cost.

![True Runtime Weight RAM vs. MNIST Accuracy](assets/size_vs_accuracy.png)

## The Idea: The Zebra Bet

Instead of forcing an end-to-end black-box neural network to spend its capacity re-learning basic geometry, topology, and scale invariance from raw pixels, **Zebra** alternates **exact, zero-parameter white-box physics & topology** with **tiny specialized neural nets**:

1. **Zero-Parameter C99 White-Box Front-End**:
   * **Single-pass Catmull-Rom moment & `minmod` stem-consistent canonicalization** (centering, isotropic scaling, soft deskew)
   * **8-ray optical cavity & stroke-escape fields**
   * **2-scale analytic Hessian jets** (ridges, valleys, orientation, curvature)
   * **Exact grayscale persistent homology $\beta_1$** via `O(N)` 256-bucket Dial minimax barrier flood-fill (separates enclosed loops with zero learned weights)
   * **Exact 2D Felzenszwalb–Huttenlocher signed distance field (SDF)** & stroke-width-normalized medial core
2. **Physical 4×4 Pen-Skip Erasure Upstream of Homology**:
   * Erasing random `4×4` ink patches *before* persistent homology & SDF extraction during training teaches the capsules when to trust closed topological loops ($\beta_1$) vs. global stroke curvature when real pens skip.

![The Zebra Bet: Mechanism & Benchmark vs. Reality](assets/hero_figure.png)

## Data Efficiency & Zero-Shot Out-of-Distribution Robustness

### Few-Shot Data Efficiency (Zero Augmentation on Few-Shot)

With exact canonical geometry and analytic shape fields computed up front, **Zebra-v6** reaches **`93.4%`** (2-view cascade) and **`91.5%`** (single `8.2 KB` 4-bit C99 Tier-1) from just **10 examples per class** (`100` training images total, zero augmentation, `seed=42`) — beating `Byerly HVC` (`83.7%`) and `Efficient-CapsNet` (`79.1%`, **`+14.3 pts` / `3.2×` fewer errors**).

![Few-Shot Data Efficiency](assets/data_efficiency.png)

### Zero-Shot Out-of-Distribution & 325 Wild Printed Fonts

Trained **only on official handwritten MNIST**, **Zebra-v6 (Pure C99)** sets new highs on **Real USPS zip codes (`98.2%` vs. `92.1%` for Efficient-CapsNet — `4.3×` fewer errors)**, **Rotation (`99.2%`)**, and **Scale + Shift (`99.7%`)**, while holding **`99.5%`** on **325 unseen wild printed fonts** (**`22×` fewer font errors** than Efficient-CapsNet's `89.9%` and `86.5%` for raw-pixel Byerly-style HVC).

![Zero-Shot Out-of-Distribution Robustness](assets/ood_robustness.png)

---

## Verified Benchmark Results (1-Core CPU, `B=1`)

All x86_64 latencies below were measured live on the **exact same single CPU core (`OMP_NUM_THREADS=1`, `B=1`, AMD Threadripper 3960X)** with zero cached logits; exact MACs are counted via forward hooks plus analytic C99 field ops.

| Model | Runtime Weight RAM | Official MNIST (100% cov) | Exact MACs | 1-Core x86 (`B=1`) | Throughput | Wild Fonts (325) | 10-Shot (0 aug) |
| :--- | ---: | :---: | ---: | ---: | ---: | :---: | :---: |
| **Zebra-v6 Cascade (Pure C99, Zero PyTorch)** | **257 KB** *(8.2 KB L1d)* | **99.82% (18 err)** | **2.09M** | **164 µs** *(115 µs ARM)* | **6,093 g/s** *(8,715 ARM)* | **99.53%** | **93.4%** |
| **Zebra-v6 Tier-1 Only (Pure C99, L1d)** | **8.2 KB** | 99.66% (34 err) | **1.41M** | **130 µs** *(91 µs ARM)* | **7,701 g/s** *(10,940 ARM)* | 98.97% | 91.5% |
| **ZebraHVC-v5 Cascade (C99 + PyTorch)** | 3,051 KB | **99.82% (18 err)** | 5.19M | 585 µs | 1,709 g/s | **99.58%** | 90.9% |
| **ZebraField-v3 Single (14.5k C99)** | 58 KB | 99.69% (31 err) | 3.74M | 356 µs | 2,807 g/s | 98.97% | 92.6% |
| **Efficient-CapsNet Single** (Mazzia '21) | 647 KB | 99.74% (26 err)† | 30.2M | 1.29 ms | 774 g/s | 89.85% | 79.1% |
| **An et al. M5 Single** (2020) | 2,145 KB | 99.79% (21 err) | 137.4M | 3.89 ms | 257 g/s | — | — |
| **Byerly HVC Single** (2021) | 6,064 KB | 99.83% (17 err) | 157.1M | 5.09 ms | 196 g/s | 86.49%\* | 83.7% |
| **Efficient-CapsNet ~16× Ens** (Mazzia '21) | 10,357 KB | 99.84% (16 err) | 482.8M | 20.7 ms | 48 g/s | — | — |

*\*Zebra-v6 executes only the `11,162`-param (`8.22 KB`) Tier-1 on `98.15%` of digits (`1.45%` Tier-2, `0.40%` Tier-3; `413,928` total params across all 6 models). †Published single-model mean (`99.74%`); our 3-seed reproduction scored `99.69%` best single (McNemar vs. Zebra-v6: `21` vs. `8`, `p = 0.0241`). Raw-pixel Byerly-style HVC wild-font score (`86.49%`) is from our controlled reproduction.*

### Scientific Honesty, Trade-Offs & Scope Notes

* **Zero test-set leakage:** All Zebra-v6 architecture choices, quantization schemes, and Tier-1/Tier-2 routing thresholds (`t1_thr=0.88`, `t2_thr=0.92`) were locked strictly on a **54,000 / 6,000 train/val split** of the official MNIST training set (`test_x, test_y` are never loaded during training or calibration). Final production weights were then trained blindly on all 60,000 training digits and evaluated once on the official 10,000 test set.
* **Honest 100%-coverage headline + selective curve:** Headline accuracy (`99.82%`, `18` errors) covers **100% of all 10,000 test digits** (zero abstention). On the top `99.50%` highest-margin digits (`9,950 / 10,000`), Zebra-v6 reaches **`99.88%` (`12` errors)** — slightly behind Zebra-v5's `99.91%` (`9` errors) because Zebra-v6's `8.2 KB` Tier-1 exits a few more confident slips early than Zebra-v5's `58 KB` Stage-1.
* **Small OOD trade-offs vs. Zebra-v5:** Compressing runtime weight RAM by **`11.9×`** and accelerating 1-core inference by **`3.6×`** traded `0.05` pts on 325 wild printed fonts (`99.53%` vs. `99.58%`), `0.07` pts on slant (`99.71%` vs. `99.78%`), and `0.10` pts on stroke width (`98.95%` vs. `99.05%`), while improving Real USPS (`98.16%` vs. `97.91%`), Rotation (`99.23%` vs. `99.22%`), Scale + Shift (`99.67%` vs. `99.65%`), and 10-shot (`93.43%` vs. `90.91%`).
* **Hardware-independent compute reduction:** Even without C99 SIMD, Zebra-v6 cuts amortized MACs to **`2.09M`** (`14×` fewer than Efficient-CapsNet, `75×` fewer than Byerly HVC).
* **Massive ensembles above the noise ceiling:** Unconstrained 3-to-90-model ensembles such as An et al. (`99.87%` at `14.7 ms`; `99.91%` at `440 ms` / `13.8B` MACs) and Byerly's 32-trial ensemble (`99.87%`) score `4–9` fewer raw MNIST test errors at `90×–2,680×` slower CPU latency, operating past the **~15 human-verified label errors** in the official MNIST test set (Northcutt et al., 2021).

---

## Quickstart: Reproduce Everything in Seconds

Pretrained weights — including the **`268 KB` Zebra-v6 `.zv6` blob** plus Zebra-v5 and Efficient-CapsNet checkpoints — are included in `weights/`. The portable C99 engines auto-compile with `gcc` or `clang` on first run (Linux x86_64/ARM64 and macOS).

```bash
git clone https://github.com/MaximeRivest/zebra-mnist.git
cd zebra-mnist
uv sync

# 1. Verify Zebra-v6 in 100% pure C99 (ZERO PyTorch imported!):
#    Checks MNIST SHA-256, 0 train/test overlap, 5/5 fail-closed safety traps,
#    TRUE runtime weight RAM, live 10,000-digit 1-core speed & scalar bit-parity (~8s):
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run python scripts/verify_v6.py

# 2. Side-by-side verification of Zebra-v6, Zebra-v5, and published SOTA baselines (~20s):
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python scripts/verify.py --full

# 3. Evaluate zero-shot OOD stress suite (Slant, Rotate, Scale+Shift, StrokeWidth, USPS)
#    plus all Latin fonts installed on your OS (Zebra-v6 & v5 vs. Efficient-CapsNet):
uv run python scripts/eval_ood.py

# 4. Regenerate all four clean white plots in assets/:
uv run python scripts/make_plots.py
```

*(Prefer `pip`? `python -m venv .venv && source .venv/bin/activate && pip install -e .` works identically. To run **Zebra-v6 without installing PyTorch at all**, only `numpy` + a C99 compiler are required.)*

---

## Python API

### Zebra-v6 (100% Pure C99, Zero PyTorch)

```python
import numpy as np
from zebra_mnist import ZebraV6             # never imports torch!

with ZebraV6.from_pretrained() as model:    # loads 268 KB CRC32-verified weights/zebra_v6.zv6
    res = model.predict_single(img)         # img: 28x28 float32 array in [0, 1]
    print(res.digit, res.tier_used, res.margin)
```

### Zebra-v5 (Legacy C99 Stage-1 + PyTorch Stage-2)

```python
from zebra_mnist import ZebraCascade

cascade = ZebraCascade.from_pretrained()          # loads 14.5k C99 Stage-1 + 8x Stage-2 HVC
digit, used_stage2 = cascade.predict_single(img)  # img: 28x28 float32 array in [0, 1]
```

---

## Train From Scratch

All training scripts discard the official MNIST test set during training and lock thresholds strictly on a held-out validation split before blind 60k training:

```bash
# Train & calibrate Zebra-v6 on strict 54k/6k val split (zero test access):
uv run python scripts/train_v6.py --split val54k --targets all,calibrate

# Blindly train final Zebra-v6 on all 60,000 MNIST train digits & export .zv6 blob:
uv run python scripts/train_v6.py --split full60k --targets all,export

# Legacy Zebra-v5 training scripts:
uv run python scripts/train_stage1.py --out weights_retrained/ZebraFieldV3_d85.pt
uv run python scripts/train_stage2.py --all --out-dir weights_retrained
```

---

## Repository Structure

```text
zebra-mnist/
├── src/zebra_mnist/
│   ├── csrc/
│   │   ├── zebra_v6_engine.h       # Pure-C99 Zebra-v6 public ABI & fail-closed status codes
│   │   ├── zebra_v6_engine.c       # Zero-PyTorch AVX2+FMA / ARM64 NEON / scalar engine (0 B static state)
│   │   ├── field_extract_v3.c      # Legacy Zebra-v3 C99 fields + Stage-1 inference
│   │   └── field_extract_v4.c      # Legacy Zebra-v5 C99 physics + persistent homology + 2D SDF
│   ├── v6_engine.py                # Zero-PyTorch ctypes runtime (ZebraV6) & .zv6 CRC32 blob exporter
│   ├── cascade.py                  # Legacy Zebra-v5 ZebraCascade wrapper
│   ├── field_ops_v3.py             # Legacy v3 C99 auto-compiler bridge
│   ├── field_ops_v4.py             # Legacy v4 C99 field extractor bridge
│   ├── data.py                     # MNIST, OOD stress suite, USPS, system printed fonts
│   └── models/
│       ├── zebra_v6.py             # ZebraV6Tier1 (DW-Sep) & ZebraV6HVC (NF4/INT8 QAT & AdaBN)
│       ├── zebra_field_v3.py       # Legacy Stage-1 14,506-param No-Early-Pool Dense 3x3 + HVC
│       ├── zebra_hvc.py            # Legacy Stage-2 Zero-Pool Multi-Branch HVC
│       └── baselines.py            # Exact EfficientCapsNet (161,824p), ByerlyHVC2021, An2020 M3/M5/M7
├── scripts/
│   ├── verify_v6.py                # 100% pure-C99 ZERO-PyTorch live 10k verifier & 5/5 safety audit
│   ├── verify.py                   # Side-by-side live 10k verifier (Zebra-v6, Zebra-v5 & published SOTA)
│   ├── eval_ood.py                 # Zero-shot OOD shifts, USPS, and system printed-font benchmark
│   ├── train_v6.py                 # Strict val54k calibration + blind full60k Zebra-v6 training & export
│   ├── train_stage1.py             # Retrain legacy Stage-1 ZebraField-v3 from scratch
│   ├── train_stage2.py             # Retrain legacy Stage-2 ZebraHVC-v5 views from scratch
│   └── make_plots.py               # Regenerate all 4 clean white figures in assets/
├── weights/                        # Pretrained zebra_v6.zv6 (268 KB) + Zebra-v5 & baseline checkpoints
├── results/                        # Saved audit JSONs (zebra_v6_audit.json, sota_verification_audit.json)
└── assets/                         # Figures (pareto_frontier, size_vs_accuracy, data_efficiency, ood_robustness, hero_figure)
```

## License

MIT — see [LICENSE](LICENSE).
