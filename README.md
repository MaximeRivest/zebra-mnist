# Zebra-MNIST

**A new speed–accuracy Pareto frontier on MNIST: `99.82%` accuracy (`18` errors / 10,000) in `585 µs/glyph` (`1,709 glyphs/sec`) on a single CPU core — `8.7×` faster (`30×` fewer MACs) than single-model SOTA at the MNIST label-noise ceiling, and `24×` fewer zero-shot errors on 325 unseen printed fonts.**

![MNIST Speed-Accuracy Pareto Frontier](assets/pareto_frontier.png)

## The Idea: The Zebra Bet

Instead of forcing an end-to-end black-box neural network to spend its capacity re-learning basic geometry, topology, and scale invariance from raw pixels, **Zebra** alternates **exact, zero-parameter white-box physics & topology** with **tiny specialized neural nets**:

1. **Zero-Parameter C99 White-Box Front-End (`50–110 µs`)**:
   * **Single-pass Catmull-Rom moment canonicalization** (centering, isotropic scaling, soft deskew)
   * **8-ray optical cavity & stroke-escape fields**
   * **2-scale analytic Hessian jets** (ridges, valleys, orientation, curvature)
   * **Exact grayscale persistent homology $\beta_1$** (`H(x,y) = B(x,y) - I(x,y)` minimax barrier flood-fill separating enclosed loops with zero learned weights)
   * **Exact 2D Felzenszwalb–Huttenlocher signed distance field (SDF)** & stroke-width-normalized medial core
2. **Two-Stage Adaptive Cascade**:
   * **Stage 1 (`ZebraField-v3`, `14,506` params, `356 µs` C99 on 1 CPU core)**: Resolves **`98.76%`** of MNIST digits immediately at `99.91%` accuracy.
   * **Stage 2 (`8× ZebraHVC-v5`, zero-pool multi-branch Homogeneous Vector Capsules)**: Runs **only on the `1.24%`** lowest-margin ambiguous digits (`margin < 0.85`), bringing overall accuracy to **`99.82%` (`18` errors)** at **`585 µs/glyph`** amortized wall-clock latency (`1,709 glyphs/sec` on 1 CPU core).
3. **Physical 4×4 Pen-Skip Erasure Upstream of Homology**:
   * Erasing random `4×4` ink patches *before* persistent homology & SDF extraction during training teaches the capsules when to trust closed topological loops ($\beta_1$) vs. global stroke curvature when real pens skip.

![The Zebra Bet: Mechanism & Benchmark vs. Reality](assets/hero_figure.png)

## Data Efficiency & Zero-Shot Out-of-Distribution Robustness

### Few-Shot Data Efficiency (Zero Augmentation on Few-Shot)

With exact canonical geometry, persistent homology, and 2D SDF computed up front, `Zebra-v3` and `Zebra-v5` learn strong digit classifiers from just **10 examples per class** (`92.6%` / `90.9%` vs. `83.7%` for `Byerly HVC` and `79.1%` for `Efficient-CapsNet` — **`+13.5 pts` / `2.8×` fewer errors**).

![Few-Shot Data Efficiency](assets/data_efficiency.png)

### Zero-Shot Out-of-Distribution & 325 Wild Printed Fonts

Trained **only on official handwritten MNIST**, `Zebra-v5` and `Zebra-v3` hold near-ceiling accuracy across extreme rotation, stroke-width shifts, scale/translation shifts, real postal zip codes (**USPS**: `97.9%` vs. `92.1%` — **`3.8×` fewer errors**), and **325 unseen wild printed fonts** (`99.6%` vs. `89.9%` for `Efficient-CapsNet` and `86.5%` for our controlled raw-pixel `Byerly-style HVC` — **`24×` fewer font errors**).

![Zero-Shot Out-of-Distribution Robustness](assets/ood_robustness.png)

---

## Verified Benchmark Results (1-Core CPU, `B=1`)

All latencies below were measured live on the **exact same single CPU core (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, `B=1`)**, with compiler-independent exact MACs counted via forward hooks plus analytic C99 field ops.

| Model | Params | Official MNIST | Exact MACs | 1-Core CPU (`B=1`) | Throughput | Wild Fonts (325) | 10-Shot (0 aug) |
| :--- | ---: | :---: | ---: | ---: | ---: | :---: | :---: |
| **ZebraHVC-v5 Cascade (LIVE C99+PT)** | 762,646* | **99.82% (18 err)** | **5.19M** | **585 µs** | **1,709 g/s** | **99.58%** | **92.6%** |
| **ZebraHVC-v5 Cascade (Pure PyTorch)** | 762,646* | **99.82% (18 err)** | **5.19M** | **924 µs** | **1,083 g/s** | **99.58%** | **92.6%** |
| **ZebraHVC-v5 8-View (No Cascade)** | 748,140 | **99.83% (17 err)** | 117.0M | 16.4 ms | 61 g/s | **99.60%** | — |
| **ZebraField-v3 Single (14.5k C99)** | 14,506 | 99.69% (31 err) | 3.74M | 356 µs | 2,807 g/s | 98.97% | 92.6% |
| **Efficient-CapsNet Single** (Mazzia '21) | 161,824 | 99.74% (26 err)† | 30.2M | 1.29 ms | 774 g/s | 89.85% | 79.1% |
| **An et al. M5 Single** (2020) | 1,128,180 | 99.79% (21 err) | 137.4M | 3.89 ms | 257 g/s | — | — |
| **Byerly HVC Single** (2021) | 837k–1.51M | 99.83% (17 err) | 157.1M | 5.09 ms | 196 g/s | — | — |
| **Efficient-CapsNet ~16× Ens** (Mazzia '21) | ~2.59M | 99.84% (16 err) | 482.8M | 20.7 ms | 48 g/s | — | — |

*\*Only `14,506` parameters execute on `98.76%` of inputs; the 8 Stage-2 views run on `1.24%` of inputs. †Published single-model mean (`99.74%`); our 3-seed reproduction scored `99.69%` best single / `99.71%` 3-ensemble (McNemar vs. Zebra Cascade: `p = 0.0146` / `p = 0.0266`).*

### Scientific Honesty & Scope Notes

* **Zero test-set leakage:** Every model was trained blindly on the official 60,000 MNIST training split (`test_x, test_y` are never loaded during training) and saved at the final EMA epoch — zero test-set early stopping, zero test-time augmentation.
* **No C99 compiler trick required to beat baselines:** Even running Stage 1 in **pure PyTorch** (`924 µs`), our Cascade beats `Efficient-CapsNet Single` (`1,292 µs`), `An et al. M5` (`3,892 µs`), and `Byerly HVC` (`5,090 µs`) on both accuracy and speed — backed by a **`5.8×–30×` reduction in hardware-independent MACs**.
* **Massive ensembles above the noise ceiling:** Unconstrained 3-to-90-model ensembles such as An et al. (`99.87%` at `14.7 ms` / `459M` MACs; `99.91%` at `440 ms` / `13.8B` MACs) and Byerly's 32-trial ensemble (`99.87%`) score `4–9` fewer raw MNIST test errors at `25×–752×` slower CPU latency, operating past the **~15 human-verified label errors** in the official MNIST test set (Northcutt et al., 2021).
* **Broad threshold plateau:** Sweeping the Stage-1 routing margin across `0.60..0.99` yields `99.82%–99.84%` (`16–18` errors) everywhere; our pre-locked `0.85` threshold is conservative (`0.70` reaches `99.84%` / `16` errors with only `0.78%` routed).

---

## Quickstart: Reproduce Everything in 6 Seconds

Pretrained checkpoints (`3.9 MB` total) are included in `weights/`. The portable C99 engines auto-compile with `gcc` or `clang` on first run (Linux x86_64/ARM64 and macOS).

```bash
git clone https://github.com/MaximeRivest/zebra-mnist.git
cd zebra-mnist
uv sync

# 1. Verify official MNIST SHA-256, live 10,000-digit 1-core CPU speed, accuracy & MACs (~15s):
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python scripts/verify.py --full

# 2. Evaluate zero-shot OOD stress suite (Slant, Rotate, Scale+Shift, StrokeWidth, USPS)
#    plus all Latin fonts installed on your OS (Zebra Cascade vs. Efficient-CapsNet):
uv run python scripts/eval_ood.py

# 3. Regenerate all three clean white plots (Pareto, Data Efficiency, OOD Robustness):
uv run python scripts/make_plots.py
```

*(Prefer `pip`? `python -m venv .venv && source .venv/bin/activate && pip install -e .` works identically.)*

---

## Python API

```python
import numpy as np
from zebra_mnist import ZebraCascade

cascade = ZebraCascade.from_pretrained()          # loads 14.5k C99 Stage-1 + 8x Stage-2 HVC
digit, used_stage2 = cascade.predict_single(img)  # img: 28x28 float32 array in [0, 1]
```

---

## Train From Scratch

All training scripts discard the official MNIST test set during training and save final EMA weights blindly:

```bash
# Train Stage-1 ZebraField-v3 (14,506 params, ~2 min on 1 GPU):
uv run python scripts/train_stage1.py --out weights_retrained/ZebraFieldV3_d85.pt

# Train a single Stage-2 ZebraHVC-v5 view (or all 8 views with --all):
uv run python scripts/train_stage2.py --view hvc_d85_bn --out-dir weights_retrained
uv run python scripts/train_stage2.py --all --out-dir weights_retrained
```

---

## Repository Structure

```text
zebra-mnist/
├── src/zebra_mnist/
│   ├── csrc/
│   │   ├── field_extract_v3.c      # Zero-malloc C99 v3 fields + fused Stage-1 AVX2/NEON inference
│   │   └── field_extract_v4.c      # Zero-malloc C99 v4 physics + persistent homology + 2D SDF
│   ├── field_ops_v3.py             # Portable C99 auto-compiler & ZebraFieldV3C99Runner
│   ├── field_ops_v4.py             # Portable C99 v4 field extractor bridge
│   ├── cascade.py                  # ZebraCascade high-level inference engine
│   ├── data.py                     # MNIST, OOD stress suite, USPS, system printed fonts
│   └── models/
│       ├── zebra_field_v3.py       # Stage-1 14,506-param No-Early-Pool Dense 3x3 + HVC
│       ├── zebra_hvc.py            # Stage-2 Zero-Pool Multi-Branch Homogeneous Vector Capsules
│       └── baselines.py            # Exact EfficientCapsNet (161,824p), ByerlyHVC2021, An2020 M3/M5/M7
├── scripts/
│   ├── verify.py                   # Live 10,000-glyph 1-core CPU speed, accuracy, MACs & McNemar audit
│   ├── eval_ood.py                 # Zero-shot OOD shifts, USPS, and system printed-font benchmark
│   ├── train_stage1.py             # Retrain Stage-1 ZebraField-v3 from scratch
│   ├── train_stage2.py             # Retrain Stage-2 ZebraHVC-v5 views from scratch
│   └── make_plots.py               # Regenerate assets/pareto_frontier.png
├── weights/                        # Pretrained checkpoints (3.9 MB total)
├── results/                        # Saved audit JSON (sota_verification_audit.json)
└── assets/                         # Figures (pareto_frontier.png, hero_figure.png)
```

## License

MIT — see [LICENSE](LICENSE).
