/*
 * Zebra-v6 Pure-C99 L1-Resident Quantized SIMD Cascade Engine
 *
 * Key architectural properties:
 *   - 0 bytes of writable static globals (all tables const in .rodata; 100% thread-safe)
 *   - 0 PyTorch runtime dependencies, 0 heap allocations per inference call
 *   - Explicit AVX2+FMA (__AVX2__ && __FMA__), ARM64 NEON (__aarch64__), and exact ISO C99
 *     scalar fallback (-DZEBRA_FORCE_SCALAR) with matching polynomial transcendental math
 *   - True on-the-fly INT4/NF4_G32/INT8_CH dequantization directly inside 4-OC register-blocked
 *     conv/linear microkernels (ZERO unpacked FP32 weight copy in RAM)
 *   - Separable-row hoisted Catmull-Rom canonicalizer + PDE minmod(raw_shear, bot_stem_shear)
 *     stem-consistent deskew (canon_mode=2) + O(N) 256-bucket Dial priority-flood homology
 *   - Verified CRC32 fail-closed .zv6 binary weight blobs + 5/5 input safety traps
 */

#include "zebra_v6_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__) && !defined(ZEBRA_FORCE_SCALAR)
  #include <immintrin.h>
  #define ZV6_USE_AVX2 1
  #define ZV6_USE_NEON 0
#elif defined(__aarch64__) && !defined(ZEBRA_FORCE_SCALAR)
  #include <arm_neon.h>
  #define ZV6_USE_AVX2 0
  #define ZV6_USE_NEON 1
#else
  #define ZV6_USE_AVX2 0
  #define ZV6_USE_NEON 0
#endif

#define H 28
#define W 28
#define NPIX 784
#define N_CH_V3 16
#define N_INV_V3 10
#define N_CH_V4 20
#define N_INV_V4 16
#define MAX_VIEWS 16
#define MAX_T1_CH 64
#define MAX_HVC_CH 40
#define MAX_HVC_CAP 96

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

/* =========================================================================
 * Compile-Time Read-Only Constants (.rodata ONLY — 0 B writable static state)
 * ========================================================================= */

static const float ZV6_G1_0[5] = {
    0.0627670288f, 0.244685665f, 0.385094672f, 0.244685665f, 0.0627670288f
};
static const float ZV6_G1_1[5] = {
    -0.113863111f, -0.22193715f, 0.0f, 0.22193715f, 0.113863111f
};
static const float ZV6_G1_2[5] = {
    0.149622843f, -0.020633582f, -0.349292248f, -0.020633582f, 0.149622843f
};

static const float ZV6_G2_0[9] = {
    0.0276305489f, 0.0662822351f, 0.123831533f, 0.180173814f, 0.204163685f,
    0.180173814f, 0.123831533f, 0.0662822351f, 0.0276305489f
};
static const float ZV6_G2_1[9] = {
    -0.0276305489f, -0.0497116745f, -0.0619157664f, -0.0450434536f, 0.0f,
    0.0450434536f, 0.0619157664f, 0.0497116745f, 0.0276305489f
};
static const float ZV6_G2_2[9] = {
    0.0207229108f, 0.0207131989f, 0.0f, -0.0337825902f, -0.0510409214f,
    -0.0337825902f, 0.0f, 0.0207131989f, 0.0207229108f
};

/* Standard 4-bit NormalFloat (NF4) 16-level codebook (Dettmers et al., 2023) */
static const float ZV6_NF4_LUT[16] = {
    -1.00000000f, -0.69619280f, -0.52507305f, -0.39491749f,
    -0.28444138f, -0.18477343f, -0.09105004f,  0.00000000f,
     0.07958030f,  0.16093020f,  0.24611230f,  0.33791524f,
     0.44070983f,  0.56261700f,  0.72295684f,  1.00000000f
};

/* Symmetric 4-bit integer LUT: nibble 0..15 -> (nibble - 8) / 7.0f (0 at nibble 8) */
static const float ZV6_INT4_LUT[16] = {
    -1.0f, -1.0f, -6.0f/7.0f, -5.0f/7.0f, -4.0f/7.0f, -3.0f/7.0f, -2.0f/7.0f, -1.0f/7.0f,
     0.0f,  1.0f/7.0f,  2.0f/7.0f,  3.0f/7.0f,  4.0f/7.0f,  5.0f/7.0f,  6.0f/7.0f,  1.0f
};

/* =========================================================================
 * Portable Bit-Exact Math & FP16 Decode + SIMD Transcendentals
 * ========================================================================= */

static inline float zv6_clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float zv6_minmodf(float a, float b) {
    if (a * b <= 0.0f) return 0.0f;
    return (fabsf(a) < fabsf(b)) ? a : b;
}

/* Portable IEEE-754 half-precision (uint16_t) -> float32 (1-cycle F16C/FP16 when available) */
static inline float zv6_fp16_to_fp32(uint16_t h) {
#if defined(__F16C__) && !defined(ZEBRA_FORCE_SCALAR)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            /* Subnormal */
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

/* Exact polynomial fast_expf matching AVX2 & NEON (< 2e-7 max rel error on [-20, 20]) */
static inline float zv6_fast_expf(float x) {
    x = zv6_clampf(x, -87.3365f, 88.7228f);
    float n = floorf(x * 1.4426950408889634f + 0.5f);
    float r = (x - n * 0.693359375f) - n * (-2.12194440e-4f);
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * (r * r) + r + 1.0f;
    uint32_t bits = (uint32_t)((int32_t)n + 127) << 23;
    float pow2n;
    memcpy(&pow2n, &bits, sizeof(pow2n));
    return p * pow2n;
}

static inline float zv6_fast_siluf(float x) {
    return x / (1.0f + zv6_fast_expf(-x));
}

static inline float zv6_fast_tanhf(float x) {
    float ax = fabsf(x);
    if (ax >= 9.0f) return x >= 0.0f ? 1.0f : -1.0f;
    float e = zv6_fast_expf(-2.0f * ax);
    float t = (1.0f - e) / (1.0f + e);
    return x >= 0.0f ? t : -t;
}

#if ZV6_USE_AVX2
static inline __m256 zv6_exp8(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.3365f);
    const __m256 hi = _mm256_set1_ps(88.7228f);
    x = _mm256_max_ps(_mm256_min_ps(x, hi), lo);
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 half  = _mm256_set1_ps(0.5f);
    __m256 n = _mm256_floor_ps(_mm256_fmadd_ps(x, log2e, half));
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i ni = _mm256_cvtps_epi32(n);
    __m256i pow2i = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2i));
}

static inline __m256 zv6_silu8(__m256 x) {
    __m256 e = zv6_exp8(_mm256_sub_ps(_mm256_setzero_ps(), x));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}

static inline __m256 zv6_tanh8(__m256 x) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 sgn = _mm256_and_ps(x, sign_mask);
    __m256 ax  = _mm256_andnot_ps(sign_mask, x);
    __m256 e   = zv6_exp8(_mm256_mul_ps(_mm256_set1_ps(-2.0f), ax));
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 t   = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    __m256 sat = _mm256_cmp_ps(ax, _mm256_set1_ps(9.0f), _CMP_GE_OQ);
    t = _mm256_blendv_ps(t, one, sat);
    return _mm256_or_ps(t, sgn);
}

static inline float zv6_hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline __m128 zv6_load2(const float *p) {
    double d;
    memcpy(&d, p, 8);
    return _mm_castpd_ps(_mm_set_sd(d));
}

static inline void zv6_store2(float *p, __m128 v) {
    double d = _mm_cvtsd_f64(_mm_castps_pd(v));
    memcpy(p, &d, 8);
}
#elif ZV6_USE_NEON
static inline float32x4_t zv6_exp4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.7228f)), vdupq_n_f32(-87.3365f));
    float32x4_t n = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), p, vmulq_f32(r, r));
    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t pow2i = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2i));
}

static inline float32x4_t zv6_silu4(float32x4_t x) {
    float32x4_t e = zv6_exp4(vnegq_f32(x));
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), e));
}

static inline float32x4_t zv6_tanh4(float32x4_t x) {
    float32x4_t ax = vabsq_f32(x);
    float32x4_t e  = zv6_exp4(vmulq_f32(vdupq_n_f32(-2.0f), ax));
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t t  = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
    uint32x4_t sat = vcgeq_f32(ax, vdupq_n_f32(9.0f));
    t = vbslq_f32(sat, one, t);
    uint32x4_t neg = vcltq_f32(x, vdupq_n_f32(0.0f));
    return vbslq_f32(neg, vnegq_f32(t), t);
}
#endif

/* =========================================================================
 * IEEE-802.3 CRC32 (table-free bitwise or small const nibble table in .rodata)
 * ========================================================================= */

static const uint32_t ZV6_CRC32_NIB[16] = {
    0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
    0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
    0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
    0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
};

uint32_t zv6_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        crc = (crc >> 4) ^ ZV6_CRC32_NIB[crc & 0xFu];
        crc = (crc >> 4) ^ ZV6_CRC32_NIB[crc & 0xFu];
    }
    return ~crc;
}

const char *zv6_simd_backend(void) {
#if ZV6_USE_AVX2
    return "AVX2+FMA";
#elif ZV6_USE_NEON
    return "ARM64-NEON";
#else
    return "ISO-C99-Scalar";
#endif
}

/* =========================================================================
 * Internal Engine Representation (ZERO FP32 Weight Unpacking!)
 * ========================================================================= */

typedef struct {
    const uint8_t *ptr;     /* Direct pointer inside compact blob buffer */
    uint32_t qtype;
    uint32_t numel;
    uint32_t dim0;
    uint32_t dim1;
    uint32_t dim2;
    uint32_t dim3;
    uint32_t byte_len;
} Zv6TensorView;

struct Zv6Engine {
    uint8_t       *blob;           /* Owned compact copy of verified .zv6 blob */
    size_t         blob_size;
    Zv6Header      hdr;
    Zv6Tier1Cfg    t1_cfg;
    Zv6HvcViewCfg  views[MAX_VIEWS];
    Zv6TensorView *tensors;        /* Lightweight pointer table (NOT unpacked weights!) */
    uint32_t       n_tensors;
    size_t         tier1_bytes;
    size_t         stage2_bytes;
    float          tier1_thr;
    float          tier2_thr;
    uint32_t       tier2_policy;
};

/* =========================================================================
 * On-the-Fly Dequantization Helpers (Register/Small-Tile Only, 0 RAM bloat)
 * ========================================================================= */

static inline uint32_t zv6_align4(uint32_t n) {
    return (n + 3u) & ~3u;
}

static uint32_t zv6_expected_tensor_bytes(uint32_t qtype, uint32_t numel, uint32_t dim0) {
    switch (qtype) {
        case ZV6_QT_FP32:
            return numel * 4u;
        case ZV6_QT_FP16:
            return numel * 2u;
        case ZV6_QT_INT8_CH: {
            uint32_t sc_bytes = zv6_align4(dim0 * 2u);
            return sc_bytes + numel;
        }
        case ZV6_QT_NF4_G32:
        case ZV6_QT_INT4_G32: {
            uint32_t ng = (numel + 31u) / 32u;
            uint32_t sc_bytes = zv6_align4(ng * 2u);
            return sc_bytes + (numel + 1u) / 2u;
        }
        default:
            return 0u;
    }
}

/* Decode `count` consecutive elements starting at flat element offset `start`
 * directly from compact quantized blob into a small register/stack array `dst`. */
static inline void zv6_dequant_slice(const Zv6TensorView *tv, uint32_t start, uint32_t count, float *dst) {
    const uint32_t qt = tv->qtype;
    if (qt == ZV6_QT_FP32) {
        const float *src = (const float *)tv->ptr + start;
        for (uint32_t i = 0; i < count; ++i) dst[i] = src[i];
    } else if (qt == ZV6_QT_FP16) {
        const uint16_t *src = (const uint16_t *)tv->ptr + start;
        for (uint32_t i = 0; i < count; ++i) dst[i] = zv6_fp16_to_fp32(src[i]);
    } else if (qt == ZV6_QT_INT8_CH) {
        const uint16_t *scales = (const uint16_t *)tv->ptr;
        uint32_t sc_bytes = zv6_align4(tv->dim0 * 2u);
        const int8_t *q = (const int8_t *)(tv->ptr + sc_bytes);
        uint32_t row_len = tv->numel / tv->dim0;
        uint32_t ch = start / row_len;
        uint32_t rem = row_len - (start % row_len);
        float sc = zv6_fp16_to_fp32(scales[ch]);
        if (count <= rem) {
            const int8_t *qp = q + start;
            for (uint32_t i = 0; i < count; ++i) dst[i] = (float)qp[i] * sc;
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t idx = start + i;
                uint32_t c = idx / row_len;
                dst[i] = (float)q[idx] * zv6_fp16_to_fp32(scales[c]);
            }
        }
    } else {
        /* ZV6_QT_NF4_G32 or ZV6_QT_INT4_G32 */
        const float *lut = (qt == ZV6_QT_NF4_G32) ? ZV6_NF4_LUT : ZV6_INT4_LUT;
        uint32_t ng = (tv->numel + 31u) / 32u;
        const uint16_t *scales = (const uint16_t *)tv->ptr;
        uint32_t sc_bytes = zv6_align4(ng * 2u);
        const uint8_t *packed = tv->ptr + sc_bytes;
        uint32_t g0 = start >> 5;
        uint32_t g1 = (start + count - 1u) >> 5;
        if (g0 == g1) {
            float sc = zv6_fp16_to_fp32(scales[g0]);
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t idx = start + i;
                uint8_t byte = packed[idx >> 1];
                uint8_t nib = (idx & 1u) ? (byte >> 4) : (byte & 0xFu);
                dst[i] = lut[nib] * sc;
            }
        } else {
            uint32_t cur_g = 0xFFFFFFFFu;
            float sc = 0.0f;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t idx = start + i;
                uint32_t g = idx >> 5;
                if (g != cur_g) { cur_g = g; sc = zv6_fp16_to_fp32(scales[g]); }
                uint8_t byte = packed[idx >> 1];
                uint8_t nib = (idx & 1u) ? (byte >> 4) : (byte & 0xFu);
                dst[i] = lut[nib] * sc;
            }
        }
    }
}

/* Decode a single scalar weight on the fly */
static inline float zv6_dequant_one(const Zv6TensorView *tv, uint32_t idx) {
    float v;
    zv6_dequant_slice(tv, idx, 1u, &v);
    return v;
}

/* =========================================================================
 * SIMD White-Box Geometry, Differential Geometry, Persistent Homology & SDF
 * ========================================================================= */

static inline float zv6_get_px_zero(const float img[H][W], int r, int c) {
    if (r < 0 || r >= H || c < 0 || c >= W) return 0.0f;
    return img[r][c];
}

static inline float zv6_sample_bicubic_2d(const float img[H][W], float rf, float cf) {
    if (rf < -1.0f || rf > (float)H || cf < -1.0f || cf > (float)W) return 0.0f;
    int r0 = (int)floorf(rf);
    int c0 = (int)floorf(cf);
    float tr = rf - (float)r0;
    float tc = cf - (float)c0;
    float tr2 = tr * tr, tr3 = tr2 * tr;
    float wr[4] = {
        -0.5f * tr + tr2 - 0.5f * tr3,
         1.0f - 2.5f * tr2 + 1.5f * tr3,
         0.5f * tr + 2.0f * tr2 - 1.5f * tr3,
        -0.5f * tr2 + 0.5f * tr3
    };
    float tc2 = tc * tc, tc3 = tc2 * tc;
    float wc[4] = {
        -0.5f * tc + tc2 - 0.5f * tc3,
         1.0f - 2.5f * tc2 + 1.5f * tc3,
         0.5f * tc + 2.0f * tc2 - 1.5f * tc3,
        -0.5f * tc2 + 0.5f * tc3
    };
    float acc = 0.0f;
    for (int dr = -1; dr <= 2; ++dr) {
        int rr = r0 + dr;
        if (rr < 0 || rr >= H) continue;
        float row_acc = 0.0f;
        for (int dc = -1; dc <= 2; ++dc) {
            row_acc += wc[dc + 1] * zv6_get_px_zero(img, rr, c0 + dc);
        }
        acc += wr[dr + 1] * row_acc;
    }
    return zv6_clampf(acc, 0.0f, 1.0f);
}

static inline float zv6_eval_coarse_4x4(const float grid[16], float gx, float gy) {
    float u = (gx + 1.0f) * 1.5f;
    float v = (gy + 1.0f) * 1.5f;
    int iu = (int)floorf(u);
    int iv = (int)floorf(v);
    if (iu < 0) iu = 0; else if (iu > 2) iu = 2;
    if (iv < 0) iv = 0; else if (iv > 2) iv = 2;
    float fu = zv6_clampf(u - (float)iu, 0.0f, 1.0f);
    float fv = zv6_clampf(v - (float)iv, 0.0f, 1.0f);
    float v00 = grid[iv * 4 + iu];
    float v01 = grid[iv * 4 + (iu + 1)];
    float v10 = grid[(iv + 1) * 4 + iu];
    float v11 = grid[(iv + 1) * 4 + (iu + 1)];
    float top = v00 * (1.0f - fu) + v01 * fu;
    float bot = v10 * (1.0f - fu) + v11 * fu;
    return top * (1.0f - fv) + bot * fv;
}

/* Continuous circular pen-nib morphology (training aug only) */
static void zv6_apply_pen_nib_morph(float img[H][W], float delta_w) {
    if (fabsf(delta_w) < 1e-3f) return;
    float src[H][W];
    memcpy(src, img, sizeof(src));
    float alpha = zv6_clampf(fabsf(delta_w), 0.0f, 0.75f);
    int dilate = (delta_w > 0.0f);
    float vmax = 0.0f;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float v0 = src[r][c];
            float ext = v0;
            float n1 = zv6_get_px_zero(src, r - 1, c);
            float n2 = zv6_get_px_zero(src, r + 1, c);
            float n3 = zv6_get_px_zero(src, r, c - 1);
            float n4 = zv6_get_px_zero(src, r, c + 1);
            float d1 = zv6_get_px_zero(src, r - 1, c - 1);
            float d2 = zv6_get_px_zero(src, r - 1, c + 1);
            float d3 = zv6_get_px_zero(src, r + 1, c - 1);
            float d4 = zv6_get_px_zero(src, r + 1, c + 1);
            if (dilate) {
                if (n1 > ext) ext = n1;
                if (n2 > ext) ext = n2;
                if (n3 > ext) ext = n3;
                if (n4 > ext) ext = n4;
                float dmax = d1 > d2 ? d1 : d2;
                if (d3 > dmax) dmax = d3;
                if (d4 > dmax) dmax = d4;
                float cd = v0 + 0.65f * (dmax - v0);
                if (cd > ext) ext = cd;
            } else {
                if (n1 < ext) ext = n1;
                if (n2 < ext) ext = n2;
                if (n3 < ext) ext = n3;
                if (n4 < ext) ext = n4;
                float dmin = d1 < d2 ? d1 : d2;
                if (d3 < dmin) dmin = d3;
                if (d4 < dmin) dmin = d4;
                float cd = v0 + 0.55f * (dmin - v0);
                if (cd < ext) ext = cd;
            }
            float out = zv6_clampf(v0 + alpha * (ext - v0), 0.0f, 1.0f);
            img[r][c] = out;
            if (out > vmax) vmax = out;
        }
    }
    if (vmax > 1e-4f) {
        float inv = 1.0f / vmax;
        for (int r = 0; r < H; ++r)
            for (int c = 0; c < W; ++c)
                img[r][c] *= inv;
    }
}

/* SIMD Branchless Separable 1D Convolutions on Zero-Padded 28x28 Buffers */
static void zv6_conv1d_rows_3x_rad2(
    const float in[H][W],
    float out0[H][W], float out1[H][W], float out2[H][W]
) {
    /* Pad each row with 2 zeros on each side (total 32 floats) -> 100% branch-free SIMD! */
    float row_pad[32];
    row_pad[0] = 0.0f; row_pad[1] = 0.0f;
    row_pad[30] = 0.0f; row_pad[31] = 0.0f;
    for (int r = 0; r < H; ++r) {
        memcpy(row_pad + 2, in[r], sizeof(float) * W);
        int c = 0;
#if ZV6_USE_AVX2
        for (; c + 7 < W; c += 8) {
            __m256 v0 = _mm256_loadu_ps(row_pad + c + 0);
            __m256 v1 = _mm256_loadu_ps(row_pad + c + 1);
            __m256 v2 = _mm256_loadu_ps(row_pad + c + 2);
            __m256 v3 = _mm256_loadu_ps(row_pad + c + 3);
            __m256 v4 = _mm256_loadu_ps(row_pad + c + 4);

            __m256 s0 = _mm256_mul_ps(_mm256_add_ps(v0, v4), _mm256_set1_ps(ZV6_G1_0[0]));
            s0 = _mm256_fmadd_ps(_mm256_add_ps(v1, v3), _mm256_set1_ps(ZV6_G1_0[1]), s0);
            s0 = _mm256_fmadd_ps(v2, _mm256_set1_ps(ZV6_G1_0[2]), s0);

            __m256 s1 = _mm256_mul_ps(_mm256_sub_ps(v4, v0), _mm256_set1_ps(ZV6_G1_1[4]));
            s1 = _mm256_fmadd_ps(_mm256_sub_ps(v3, v1), _mm256_set1_ps(ZV6_G1_1[3]), s1);

            __m256 s2 = _mm256_mul_ps(_mm256_add_ps(v0, v4), _mm256_set1_ps(ZV6_G1_2[0]));
            s2 = _mm256_fmadd_ps(_mm256_add_ps(v1, v3), _mm256_set1_ps(ZV6_G1_2[1]), s2);
            s2 = _mm256_fmadd_ps(v2, _mm256_set1_ps(ZV6_G1_2[2]), s2);

            _mm256_storeu_ps(&out0[r][c], s0);
            _mm256_storeu_ps(&out1[r][c], s1);
            _mm256_storeu_ps(&out2[r][c], s2);
        }
#elif ZV6_USE_NEON
        for (; c + 3 < W; c += 4) {
            float32x4_t v0 = vld1q_f32(row_pad + c + 0);
            float32x4_t v1 = vld1q_f32(row_pad + c + 1);
            float32x4_t v2 = vld1q_f32(row_pad + c + 2);
            float32x4_t v3 = vld1q_f32(row_pad + c + 3);
            float32x4_t v4 = vld1q_f32(row_pad + c + 4);

            float32x4_t s0 = vmulq_n_f32(vaddq_f32(v0, v4), ZV6_G1_0[0]);
            s0 = vfmaq_n_f32(s0, vaddq_f32(v1, v3), ZV6_G1_0[1]);
            s0 = vfmaq_n_f32(s0, v2, ZV6_G1_0[2]);

            float32x4_t s1 = vmulq_n_f32(vsubq_f32(v4, v0), ZV6_G1_1[4]);
            s1 = vfmaq_n_f32(s1, vsubq_f32(v3, v1), ZV6_G1_1[3]);

            float32x4_t s2 = vmulq_n_f32(vaddq_f32(v0, v4), ZV6_G1_2[0]);
            s2 = vfmaq_n_f32(s2, vaddq_f32(v1, v3), ZV6_G1_2[1]);
            s2 = vfmaq_n_f32(s2, v2, ZV6_G1_2[2]);

            vst1q_f32(&out0[r][c], s0);
            vst1q_f32(&out1[r][c], s1);
            vst1q_f32(&out2[r][c], s2);
        }
#endif
        for (; c < W; ++c) {
            float v0 = row_pad[c + 0], v1 = row_pad[c + 1], v2 = row_pad[c + 2],
                  v3 = row_pad[c + 3], v4 = row_pad[c + 4];
            out0[r][c] = (v0 + v4) * ZV6_G1_0[0] + (v1 + v3) * ZV6_G1_0[1] + v2 * ZV6_G1_0[2];
            out1[r][c] = (v4 - v0) * ZV6_G1_1[4] + (v3 - v1) * ZV6_G1_1[3];
            out2[r][c] = (v0 + v4) * ZV6_G1_2[0] + (v1 + v3) * ZV6_G1_2[1] + v2 * ZV6_G1_2[2];
        }
    }
}

static void zv6_conv1d_cols_rad(
    const float in[H][W], float out[H][W], const float *k, int rad
) {
    /* Zero-padded top & bottom rows -> inner column loop is contiguous SIMD! */
    float pad[H + 8][W];
    memset(pad, 0, sizeof(float) * (size_t)rad * W);
    memcpy(pad + rad, in, sizeof(float) * H * W);
    memset(pad + rad + H, 0, sizeof(float) * (size_t)rad * W);
    int klen = 2 * rad + 1;
    for (int r = 0; r < H; ++r) {
        int c = 0;
#if ZV6_USE_AVX2
        for (; c + 7 < W; c += 8) {
            __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(&pad[r][c]), _mm256_set1_ps(k[0]));
            for (int d = 1; d < klen; ++d) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(&pad[r + d][c]), _mm256_set1_ps(k[d]), acc);
            }
            _mm256_storeu_ps(&out[r][c], acc);
        }
#elif ZV6_USE_NEON
        for (; c + 3 < W; c += 4) {
            float32x4_t acc = vmulq_n_f32(vld1q_f32(&pad[r][c]), k[0]);
            for (int d = 1; d < klen; ++d) {
                acc = vfmaq_n_f32(acc, vld1q_f32(&pad[r + d][c]), k[d]);
            }
            vst1q_f32(&out[r][c], acc);
        }
#endif
        for (; c < W; ++c) {
            float acc = pad[r][c] * k[0];
            for (int d = 1; d < klen; ++d) acc += pad[r + d][c] * k[d];
            out[r][c] = acc;
        }
    }
}

static void zv6_conv1d_rows_3x_rad4(
    const float in[H][W],
    float out0[H][W], float out1[H][W], float out2[H][W]
) {
    float row_pad[W + 8];
    memset(row_pad, 0, sizeof(float) * 4);
    memset(row_pad + 4 + W, 0, sizeof(float) * 4);
    for (int r = 0; r < H; ++r) {
        memcpy(row_pad + 4, in[r], sizeof(float) * W);
        int c = 0;
#if ZV6_USE_AVX2
        for (; c + 7 < W; c += 8) {
            __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(row_pad + c + 4), _mm256_set1_ps(ZV6_G2_0[4]));
            __m256 s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(row_pad + c + 4), _mm256_set1_ps(ZV6_G2_2[4]));
            for (int d = 1; d <= 4; ++d) {
                __m256 vl = _mm256_loadu_ps(row_pad + c + 4 - d);
                __m256 vr = _mm256_loadu_ps(row_pad + c + 4 + d);
                __m256 vp = _mm256_add_ps(vl, vr);
                __m256 vm = _mm256_sub_ps(vr, vl);
                s0 = _mm256_fmadd_ps(vp, _mm256_set1_ps(ZV6_G2_0[4 + d]), s0);
                s1 = _mm256_fmadd_ps(vm, _mm256_set1_ps(ZV6_G2_1[4 + d]), s1);
                s2 = _mm256_fmadd_ps(vp, _mm256_set1_ps(ZV6_G2_2[4 + d]), s2);
            }
            _mm256_storeu_ps(&out0[r][c], s0);
            _mm256_storeu_ps(&out1[r][c], s1);
            _mm256_storeu_ps(&out2[r][c], s2);
        }
#elif ZV6_USE_NEON
        for (; c + 3 < W; c += 4) {
            float32x4_t vc = vld1q_f32(row_pad + c + 4);
            float32x4_t s0 = vmulq_n_f32(vc, ZV6_G2_0[4]);
            float32x4_t s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vmulq_n_f32(vc, ZV6_G2_2[4]);
            for (int d = 1; d <= 4; ++d) {
                float32x4_t vl = vld1q_f32(row_pad + c + 4 - d);
                float32x4_t vr = vld1q_f32(row_pad + c + 4 + d);
                float32x4_t vp = vaddq_f32(vl, vr);
                float32x4_t vm = vsubq_f32(vr, vl);
                s0 = vfmaq_n_f32(s0, vp, ZV6_G2_0[4 + d]);
                s1 = vfmaq_n_f32(s1, vm, ZV6_G2_1[4 + d]);
                s2 = vfmaq_n_f32(s2, vp, ZV6_G2_2[4 + d]);
            }
            vst1q_f32(&out0[r][c], s0);
            vst1q_f32(&out1[r][c], s1);
            vst1q_f32(&out2[r][c], s2);
        }
#endif
        for (; c < W; ++c) {
            float s0 = row_pad[c + 4] * ZV6_G2_0[4];
            float s1 = 0.0f;
            float s2 = row_pad[c + 4] * ZV6_G2_2[4];
            for (int d = 1; d <= 4; ++d) {
                float vl = row_pad[c + 4 - d], vr = row_pad[c + 4 + d];
                s0 += (vl + vr) * ZV6_G2_0[4 + d];
                s1 += (vr - vl) * ZV6_G2_1[4 + d];
                s2 += (vl + vr) * ZV6_G2_2[4 + d];
            }
            out0[r][c] = s0;
            out1[r][c] = s1;
            out2[r][c] = s2;
        }
    }
}

/* Exact 1D Squared Euclidean Distance Transform (Felzenszwalb-Huttenlocher 2012, O(N)) */
static void zv6_edt_1d(const float *f, float *d, int n) {
    int v[28];
    float z[29];
    int k = 0;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] =  1e20f;
    for (int q = 1; q < n; ++q) {
        float fq = f[q] + (float)(q * q);
        for (;;) {
            int vk = v[k];
            float s = (fq - (f[vk] + (float)(vk * vk))) / (float)(2 * (q - vk));
            if (s <= z[k]) {
                --k;
                if (k < 0) {
                    k = 0; v[0] = q; z[0] = -1e20f; z[1] = 1e20f;
                    break;
                }
            } else {
                ++k; v[k] = q; z[k] = s; z[k + 1] = 1e20f;
                break;
            }
        }
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < (float)q) ++k;
        float diff = (float)(q - v[k]);
        d[q] = diff * diff + f[v[k]];
    }
}

static void zv6_edt_2d(const uint8_t mask[H][W], float out_dist[H][W]) {
    const float INF = 1e6f;
    float tmp[H][W];
    float fin[28], fout[28];
    for (int c = 0; c < W; ++c) {
        for (int r = 0; r < H; ++r) fin[r] = mask[r][c] ? INF : 0.0f;
        zv6_edt_1d(fin, fout, H);
        for (int r = 0; r < H; ++r) tmp[r][c] = fout[r];
    }
    for (int r = 0; r < H; ++r) {
        zv6_edt_1d(tmp[r], fout, W);
        for (int c = 0; c < W; ++c) {
            float d2 = fout[c];
            out_dist[r][c] = (d2 > 0.0f && d2 < 1e5f) ? sqrtf(d2) : 0.0f;
        }
    }
}

/* Exact O(N) 256-Bucket Dial Priority-Flood Grayscale Persistent Homology!
 * Uses bucket 0 exclusively for exact 0.0f background (zero relaxation needed)
 * and monotonic buckets 1..255 with exact in-bucket float32 relaxation.
 * Guarantees 100% mathematically exact continuous float32 minimax barrier B*(r,c)
 * (zero quantization ripple, exact invariant parity with iterative sweep) in ~3 us! */
static inline uint8_t zv6_q255_mono(float x) {
    if (x <= 0.0f) return 0u;
    int q = 1 + (int)(x * 254.0f);
    if (q > 255) q = 255;
    return (uint8_t)q;
}

static void zv6_hole_persistence_dial(const float img[H][W], float hole[H][W]) {
    int16_t head[256];
    int16_t next[NPIX];
    uint8_t in_q[NPIX];
    uint8_t qval[NPIX];
    float   bflt[NPIX];
    const float *iflat = &img[0][0];

    memset(head, -1, sizeof(head));
    memset(in_q, 0, sizeof(in_q));

    for (int i = 0; i < NPIX; ++i) {
        qval[i] = zv6_q255_mono(iflat[i]);
        bflt[i] = 2.0f;
    }

    /* Seed all 108 border pixels with their exact minimax barrier (= iflat) */
    for (int c = 0; c < W; ++c) {
        int t = c;
        int b = (H - 1) * W + c;
        in_q[t] = 1; bflt[t] = iflat[t];
        next[t] = head[qval[t]]; head[qval[t]] = (int16_t)t;
        in_q[b] = 1; bflt[b] = iflat[b];
        next[b] = head[qval[b]]; head[qval[b]] = (int16_t)b;
    }
    for (int r = 1; r < H - 1; ++r) {
        int l = r * W;
        int ri = r * W + (W - 1);
        in_q[l] = 1; bflt[l] = iflat[l];
        next[l] = head[qval[l]]; head[qval[l]] = (int16_t)l;
        in_q[ri] = 1; bflt[ri] = iflat[ri];
        next[ri] = head[qval[ri]]; head[qval[ri]] = (int16_t)ri;
    }

    #define ZV6_DIAL_RELAX(nb_idx) do { \
        int _nb = (nb_idx); \
        float _iv = iflat[_nb]; \
        float _cand = bf > _iv ? bf : _iv; \
        if (_cand < bflt[_nb]) { \
            bflt[_nb] = _cand; \
            if (!in_q[_nb]) { \
                int _blv = qval[_nb] > lv ? qval[_nb] : lv; \
                in_q[_nb] = 1; \
                next[_nb] = head[_blv]; \
                head[_blv] = (int16_t)_nb; \
            } \
        } \
    } while (0)

    /* Priority-flood in monotonic bucket order 0..255 with exact in-bucket relaxation */
    for (int lv = 0; lv < 256; ++lv) {
        int16_t idx = head[lv];
        while (idx != -1) {
            head[lv] = next[idx];
            in_q[idx] = 0;
            float bf = bflt[idx];
            int r = idx / W;
            int c = idx - r * W;
            /* 4-connected interior neighbors only (border pixels already settled at iflat) */
            if (r > 1 && c > 0 && c < W - 1)     ZV6_DIAL_RELAX(idx - W);
            if (r < H - 2 && c > 0 && c < W - 1) ZV6_DIAL_RELAX(idx + W);
            if (c > 1 && r > 0 && r < H - 1)     ZV6_DIAL_RELAX(idx - 1);
            if (c < W - 2 && r > 0 && r < H - 1) ZV6_DIAL_RELAX(idx + 1);
            idx = head[lv];
        }
    }
    #undef ZV6_DIAL_RELAX

    float *hflat = &hole[0][0];
    for (int i = 0; i < NPIX; ++i) {
        float d = bflt[i] - iflat[i];
        hflat[i] = d > 0.0f ? d : 0.0f;
    }
}

/* Reference iterative raster-sweep homology (for exact v4 parity comparison) */
static void zv6_hole_persistence_sweep(const float img[H][W], float hole[H][W]) {
    float B[H][W];
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            B[r][c] = (r == 0 || r == H - 1 || c == 0 || c == W - 1) ? img[r][c] : 1.0f;
        }
    }
    for (int iter = 0; iter < 16; ++iter) {
        int changed = 0;
        for (int r = 1; r < H - 1; ++r) {
            for (int c = 1; c < W - 1; ++c) {
                float nb = B[r - 1][c] < B[r][c - 1] ? B[r - 1][c] : B[r][c - 1];
                float cand = nb > img[r][c] ? nb : img[r][c];
                if (cand + 1e-6f < B[r][c]) { B[r][c] = cand; changed = 1; }
            }
        }
        for (int r = H - 2; r >= 1; --r) {
            for (int c = W - 2; c >= 1; --c) {
                float nb = B[r + 1][c] < B[r][c + 1] ? B[r + 1][c] : B[r][c + 1];
                float cand = nb > img[r][c] ? nb : img[r][c];
                if (cand + 1e-6f < B[r][c]) { B[r][c] = cand; changed = 1; }
            }
        }
        for (int r = 1; r < H - 1; ++r) {
            for (int c = W - 2; c >= 1; --c) {
                float nb = B[r - 1][c] < B[r][c + 1] ? B[r - 1][c] : B[r][c + 1];
                float cand = nb > img[r][c] ? nb : img[r][c];
                if (cand + 1e-6f < B[r][c]) { B[r][c] = cand; changed = 1; }
            }
        }
        for (int r = H - 2; r >= 1; --r) {
            for (int c = 1; c < W - 1; ++c) {
                float nb = B[r + 1][c] < B[r][c - 1] ? B[r + 1][c] : B[r][c - 1];
                float cand = nb > img[r][c] ? nb : img[r][c];
                if (cand + 1e-6f < B[r][c]) { B[r][c] = cand; changed = 1; }
            }
        }
        if (!changed) break;
    }
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
            float d = B[r][c] - img[r][c];
            hole[r][c] = d > 0.0f ? d : 0.0f;
        }
}

/* Unified White-Box Field Extractor (supports v3=16ch, v3+LoG=17ch, and v4=20ch+16inv!)
 *   mode = 0 -> v3 (16 ch, 10 inv; out_inv[8]=top_loop, [9]=bot_loop exact v3 formula!)
 *   mode = 1 -> v3 + 3x3 LoG (17 ch, 10 inv)
 *   mode = 2 -> v4 (20 ch, 16 inv; exact v4 invariants including persistent homology & SDF) */
static void zv6_extract_fields_core(
    const float *raw_img,
    float deskew_strength,
    int canon_mode,
    int field_mode,
    int use_dial_homology,
    int aug_active,
    const float *aug_params,
    float *out_fields,
    float *out_inv
) {
    const int n_ch = (field_mode == 2) ? N_CH_V4 : ((field_mode == 1) ? 17 : N_CH_V3);
    const int n_inv = (field_mode == 2) ? N_INV_V4 : N_INV_V3;

    /* 1. Copy & peak-normalize raw image */
    float src[H][W];
    float vmax = 0.0f;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float v = raw_img[r * W + c];
            if (v < 0.0f) v = 0.0f;
            src[r][c] = v;
            if (v > vmax) vmax = v;
        }
    }
    if (vmax < 1e-4f) {
        memset(out_fields, 0, sizeof(float) * (size_t)n_ch * NPIX);
        memset(out_inv, 0, sizeof(float) * (size_t)n_inv);
        return;
    }
    float inv_vmax = 1.0f / vmax;
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            src[r][c] *= inv_vmax;

    /* 2. Exact continuous image moments on [-1, 1]^2 */
    const float inv_half = 2.0f / 27.0f;
    float m00 = 0.0f, mx = 0.0f, my = 0.0f;
    for (int r = 0; r < H; ++r) {
        float y = (float)r * inv_half - 1.0f;
        for (int c = 0; c < W; ++c) {
            float v = src[r][c];
            if (v <= 0.0f) continue;
            float x = (float)c * inv_half - 1.0f;
            m00 += v; mx += v * x; my += v * y;
        }
    }
    if (m00 < 1e-4f) m00 = 1e-4f;
    float cx = mx / m00;
    float cy = my / m00;

    float mu20 = 0.0f, mu11 = 0.0f, mu02 = 0.0f;
    /* Also accumulate bottom-half stem moments if canon_mode == 2 (PDE minmod deskew) */
    float bm00 = 0.0f, bmx = 0.0f, bmy = 0.0f;
    for (int r = 0; r < H; ++r) {
        float y = (float)r * inv_half - 1.0f;
        float dy = y - cy;
        for (int c = 0; c < W; ++c) {
            float v = src[r][c];
            if (v <= 0.0f) continue;
            float x = (float)c * inv_half - 1.0f;
            float dx = x - cx;
            mu20 += v * dx * dx;
            mu11 += v * dx * dy;
            mu02 += v * dy * dy;
            if (canon_mode == ZV6_CANON_MINMOD && dy >= 0.0f) {
                bm00 += v; bmx += v * x; bmy += v * y;
            }
        }
    }
    mu20 /= m00; mu11 /= m00; mu02 /= m00;

    float raw_shear = zv6_clampf(mu11 / (mu02 + 2e-3f), -0.85f, 0.85f);
    float shear = 0.0f;
    if (canon_mode == ZV6_CANON_MOMENT) {
        shear = raw_shear * deskew_strength;
    } else if (canon_mode == ZV6_CANON_MINMOD) {
        float bot_stem_shear = 0.0f;
        if (bm00 > 1e-4f) {
            float bcx = bmx / bm00, bcy = bmy / bm00;
            float bmu11 = 0.0f, bmu02 = 0.0f;
            for (int r = 0; r < H; ++r) {
                float y = (float)r * inv_half - 1.0f;
                if (y < cy) continue;
                float bdy = y - bcy;
                for (int c = 0; c < W; ++c) {
                    float v = src[r][c];
                    if (v <= 0.0f) continue;
                    float bdx = ((float)c * inv_half - 1.0f) - bcx;
                    bmu11 += v * bdx * bdy;
                    bmu02 += v * bdy * bdy;
                }
            }
            bot_stem_shear = zv6_clampf((bmu11 / bm00) / ((bmu02 / bm00) + 2e-3f), -0.85f, 0.85f);
        }
        shear = zv6_minmodf(raw_shear, bot_stem_shear) * deskew_strength;
    }

    float mu20_d = mu20 - 2.0f * shear * mu11 + shear * shear * mu02;
    if (mu20_d < 1e-4f) mu20_d = 1e-4f;
    float std_x = sqrtf(mu20_d);
    float std_y = sqrtf(mu02 > 1e-4f ? mu02 : 1e-4f);
    float char_rad = std_y > std_x ? std_y : std_x;
    float scale = (canon_mode != ZV6_CANON_RAW) ? zv6_clampf(char_rad / 0.40f, 0.35f, 2.40f) : 1.0f;
    float eff_cx = (canon_mode != ZV6_CANON_RAW) ? cx : 0.0f;
    float eff_cy = (canon_mode != ZV6_CANON_RAW) ? cy : 0.0f;

    /* 3. Fast Separable-Row-Hoisted Catmull-Rom Canonicalization OR Zero-Warp Frame */
    float canon[H][W];
    float cmax = 0.0f;
    if (canon_mode == ZV6_CANON_RAW && !aug_active) {
        memcpy(canon, src, sizeof(canon));
        cmax = 1.0f;
    } else if (!aug_active) {
        /* Exact algebraic hoisting: sf_r is constant along each output row r!
         * Blend the 4 source rows ONCE into vrow[W], then 4-tap 1D interp per column! */
        float vrow[W + 4];
        vrow[0] = 0.0f; vrow[1] = 0.0f; vrow[W + 2] = 0.0f; vrow[W + 3] = 0.0f;
        for (int r = 0; r < H; ++r) {
            float gy = (float)r * inv_half - 1.0f;
            float sy_n = eff_cy + scale * gy;
            float sf_r = (sy_n + 1.0f) * 13.5f;
            if (sf_r < -1.0f || sf_r > (float)H) {
                memset(canon[r], 0, sizeof(float) * W);
                continue;
            }
            int r0 = (int)floorf(sf_r);
            float tr = sf_r - (float)r0;
            float tr2 = tr * tr, tr3 = tr2 * tr;
            float wr0 = -0.5f * tr + tr2 - 0.5f * tr3;
            float wr1 =  1.0f - 2.5f * tr2 + 1.5f * tr3;
            float wr2 =  0.5f * tr + 2.0f * tr2 - 1.5f * tr3;
            float wr3 = -0.5f * tr2 + 0.5f * tr3;

            const float *s0 = (r0 - 1 >= 0 && r0 - 1 < H) ? src[r0 - 1] : NULL;
            const float *s1 = (r0     >= 0 && r0     < H) ? src[r0    ] : NULL;
            const float *s2 = (r0 + 1 >= 0 && r0 + 1 < H) ? src[r0 + 1] : NULL;
            const float *s3 = (r0 + 2 >= 0 && r0 + 2 < H) ? src[r0 + 2] : NULL;
            for (int cc = 0; cc < W; ++cc) {
                float a = 0.0f;
                if (s0) a += wr0 * s0[cc];
                if (s1) a += wr1 * s1[cc];
                if (s2) a += wr2 * s2[cc];
                if (s3) a += wr3 * s3[cc];
                vrow[cc + 2] = a;
            }
            float base_x = eff_cx + scale * (shear * gy - 1.0f);
            float step_x = scale * inv_half;
            for (int c = 0; c < W; ++c) {
                float sx_n = base_x + (float)c * step_x;
                float sf_c = (sx_n + 1.0f) * 13.5f;
                if (sf_c < -1.0f || sf_c > (float)W) {
                    canon[r][c] = 0.0f;
                    continue;
                }
                int c0 = (int)floorf(sf_c);
                float tc = sf_c - (float)c0;
                float tc2 = tc * tc, tc3 = tc2 * tc;
                float wc0 = -0.5f * tc + tc2 - 0.5f * tc3;
                float wc1 =  1.0f - 2.5f * tc2 + 1.5f * tc3;
                float wc2 =  0.5f * tc + 2.0f * tc2 - 1.5f * tc3;
                float wc3 = -0.5f * tc2 + 0.5f * tc3;
                /* Safe padded lookup into vrow (index offset +2; valid c0 in [-1..28]) */
                float p0 = (c0 - 1 >= 0 && c0 - 1 < W) ? vrow[c0 + 1] : 0.0f;
                float p1 = (c0     >= 0 && c0     < W) ? vrow[c0 + 2] : 0.0f;
                float p2 = (c0 + 1 >= 0 && c0 + 1 < W) ? vrow[c0 + 3] : 0.0f;
                float p3 = (c0 + 2 >= 0 && c0 + 2 < W) ? vrow[c0 + 4] : 0.0f;
                float v = zv6_clampf(wc0 * p0 + wc1 * p1 + wc2 * p2 + wc3 * p3, 0.0f, 1.0f);
                canon[r][c] = v;
                if (v > cmax) cmax = v;
            }
        }
        if (cmax > 1e-4f) {
            float ic = 1.0f / cmax;
            for (int r = 0; r < H; ++r)
                for (int c = 0; c < W; ++c)
                    canon[r][c] *= ic;
        }
    } else {
        /* Training-time single-pass composed augmentation */
        float cos_a = 1.0f, sin_a = 0.0f, inv_ax = 1.0f, inv_ay = 1.0f;
        float gamma = 1.0f, aug_tx = 0.0f, aug_ty = 0.0f, aug_sh = 0.0f, aug_nib = 0.0f;
        const float *dx_grid = NULL, *dy_grid = NULL;
        if (aug_params != NULL) {
            cos_a = cosf(aug_params[0]);
            sin_a = sinf(aug_params[0]);
            inv_ax = 1.0f / aug_params[1];
            inv_ay = 1.0f / aug_params[2];
            gamma = aug_params[3];
            aug_tx = aug_params[4];
            aug_ty = aug_params[5];
            dx_grid = aug_params + 6;
            dy_grid = aug_params + 22;
            aug_sh = aug_params[38];
            if (field_mode == 2) aug_nib = aug_params[39];
        }
        for (int r = 0; r < H; ++r) {
            float gy = (float)r * inv_half - 1.0f;
            for (int c = 0; c < W; ++c) {
                float gx = (float)c * inv_half - 1.0f;
                float rx = gx, ry = gy;
                if (dx_grid != NULL) {
                    float ex = zv6_eval_coarse_4x4(dx_grid, gx, gy);
                    float ey = zv6_eval_coarse_4x4(dy_grid, gx, gy);
                    float ux = (gx - aug_tx + ex) * inv_ax;
                    float uy = (gy - aug_ty + ey) * inv_ay;
                    ux -= aug_sh * uy;
                    rx = cos_a * ux + sin_a * uy;
                    ry = -sin_a * ux + cos_a * uy;
                }
                float sx_n = eff_cx + scale * (rx + shear * ry);
                float sy_n = eff_cy + scale * ry;
                float sf_c = (sx_n + 1.0f) * 13.5f;
                float sf_r = (sy_n + 1.0f) * 13.5f;
                float v = zv6_sample_bicubic_2d(src, sf_r, sf_c);
                if (v > 1e-5f && fabsf(gamma - 1.0f) > 1e-3f) v = powf(v, gamma);
                canon[r][c] = v;
                if (v > cmax) cmax = v;
            }
        }
        if (cmax > 1e-4f) {
            float ic = 1.0f / cmax;
            for (int r = 0; r < H; ++r)
                for (int c = 0; c < W; ++c)
                    canon[r][c] *= ic;
        }
        if (field_mode == 2 && fabsf(aug_nib) > 1e-3f) {
            zv6_apply_pen_nib_morph(canon, aug_nib);
        }
    }

    /* 4. Exact 8-Ray Optical-Depth Visibility Scanlines */
    float rn[H][W], rs[H][W], rw[H][W], re[H][W];
    float rnw[H][W], rse[H][W], rne[H][W], rsw[H][W];
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float v = canon[r][c];
            rn[r][c]  = (r > 0 && rn[r - 1][c] > v) ? rn[r - 1][c] : v;
            rw[r][c]  = (c > 0 && rw[r][c - 1] > v) ? rw[r][c - 1] : v;
            rnw[r][c] = (r > 0 && c > 0 && rnw[r - 1][c - 1] > v) ? rnw[r - 1][c - 1] : v;
        }
    }
    for (int r = 0; r < H; ++r) {
        for (int c = W - 1; c >= 0; --c) {
            float v = canon[r][c];
            re[r][c]  = (c < W - 1 && re[r][c + 1] > v) ? re[r][c + 1] : v;
            rne[r][c] = (r > 0 && c < W - 1 && rne[r - 1][c + 1] > v) ? rne[r - 1][c + 1] : v;
        }
    }
    for (int r = H - 1; r >= 0; --r) {
        for (int c = W - 1; c >= 0; --c) {
            float v = canon[r][c];
            rs[r][c]  = (r < H - 1 && rs[r + 1][c] > v) ? rs[r + 1][c] : v;
            rse[r][c] = (r < H - 1 && c < W - 1 && rse[r + 1][c + 1] > v) ? rse[r + 1][c + 1] : v;
        }
    }
    for (int r = H - 1; r >= 0; --r) {
        for (int c = 0; c < W; ++c) {
            float v = canon[r][c];
            rsw[r][c] = (r < H - 1 && c > 0 && rsw[r + 1][c - 1] > v) ? rsw[r + 1][c - 1] : v;
        }
    }

    float *ch0 = out_fields + 0 * NPIX;
    float *ch1 = out_fields + 1 * NPIX;
    float *ch2 = out_fields + 2 * NPIX;
    float *ch3 = out_fields + 3 * NPIX;
    float *ch4 = out_fields + 4 * NPIX;
    float *ch5 = out_fields + 5 * NPIX;
    float *ch6 = out_fields + 6 * NPIX;
    float *ch7 = out_fields + 7 * NPIX;

    float loop_sum = 0.0f, loop_top_sum = 0.0f, loop_bot_sum = 0.0f;
    for (int r = 0; r < H; ++r) {
        float y = (float)r * inv_half - 1.0f;
        int c = 0;
        float row_l7_sum = 0.0f;
#if ZV6_USE_AVX2
        __m256 v_l7_acc = _mm256_setzero_ps();
        const __m256 v_one = _mm256_set1_ps(1.0f);
        const __m256 v_eighth = _mm256_set1_ps(0.125f);
        for (; c + 7 < W; c += 8) {
            int idx = r * W + c;
            __m256 v   = _mm256_loadu_ps(&canon[r][c]);
            __m256 bg  = _mm256_sub_ps(v_one, v);
            __m256 cn  = _mm256_loadu_ps(&rn[r][c]);
            __m256 cs  = _mm256_loadu_ps(&rs[r][c]);
            __m256 cw  = _mm256_loadu_ps(&rw[r][c]);
            __m256 ce  = _mm256_loadu_ps(&re[r][c]);
            __m256 cnw = _mm256_loadu_ps(&rnw[r][c]);
            __m256 cse = _mm256_loadu_ps(&rse[r][c]);
            __m256 cne = _mm256_loadu_ps(&rne[r][c]);
            __m256 csw = _mm256_loadu_ps(&rsw[r][c]);

            __m256 rsum = _mm256_add_ps(
                _mm256_add_ps(_mm256_add_ps(cn, cs), _mm256_add_ps(cw, ce)),
                _mm256_add_ps(_mm256_add_ps(cnw, cse), _mm256_add_ps(cne, csw)));

            /* Exact branchless min1 and min2 of 8 vectors via tournament reduction */
            #define MIN12(m1, m2, a) do { \
                __m256 _nm1 = _mm256_min_ps((m1), (a)); \
                __m256 _hi  = _mm256_max_ps((m1), (a)); \
                (m2) = _mm256_min_ps((m2), _hi); \
                (m1) = _nm1; \
            } while (0)
            __m256 m1 = _mm256_min_ps(cn, cs);
            __m256 m2 = _mm256_max_ps(cn, cs);
            MIN12(m1, m2, cw);  MIN12(m1, m2, ce);
            MIN12(m1, m2, cnw); MIN12(m1, m2, cse);
            MIN12(m1, m2, cne); MIN12(m1, m2, csw);
            #undef MIN12

            __m256 l8 = _mm256_mul_ps(bg, m1);
            __m256 l7 = _mm256_mul_ps(bg, m2);
            _mm256_storeu_ps(ch0 + idx, v);
            _mm256_storeu_ps(ch1 + idx, l8);
            _mm256_storeu_ps(ch2 + idx, l7);
            _mm256_storeu_ps(ch3 + idx, _mm256_mul_ps(bg, _mm256_mul_ps(rsum, v_eighth)));

            __m256 min_we = _mm256_min_ps(cw, ce);
            __m256 min_ns = _mm256_min_ps(cn, cs);
            _mm256_storeu_ps(ch4 + idx, _mm256_mul_ps(_mm256_mul_ps(bg, _mm256_sub_ps(v_one, cn)), _mm256_min_ps(cs, min_we)));
            _mm256_storeu_ps(ch5 + idx, _mm256_mul_ps(_mm256_mul_ps(bg, _mm256_sub_ps(v_one, cs)), _mm256_min_ps(cn, min_we)));
            _mm256_storeu_ps(ch6 + idx, _mm256_mul_ps(_mm256_mul_ps(bg, _mm256_sub_ps(v_one, ce)), _mm256_min_ps(min_ns, cw)));
            _mm256_storeu_ps(ch7 + idx, _mm256_mul_ps(_mm256_mul_ps(bg, _mm256_sub_ps(v_one, cw)), _mm256_min_ps(min_ns, ce)));
            v_l7_acc = _mm256_add_ps(v_l7_acc, l7);
        }
        row_l7_sum += zv6_hsum8(v_l7_acc);
#elif ZV6_USE_NEON
        float32x4_t v_l7_acc = vdupq_n_f32(0.0f);
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        for (; c + 3 < W; c += 4) {
            int idx = r * W + c;
            float32x4_t v   = vld1q_f32(&canon[r][c]);
            float32x4_t bg  = vsubq_f32(v_one, v);
            float32x4_t cn  = vld1q_f32(&rn[r][c]);
            float32x4_t cs  = vld1q_f32(&rs[r][c]);
            float32x4_t cw  = vld1q_f32(&rw[r][c]);
            float32x4_t ce  = vld1q_f32(&re[r][c]);
            float32x4_t cnw = vld1q_f32(&rnw[r][c]);
            float32x4_t cse = vld1q_f32(&rse[r][c]);
            float32x4_t cne = vld1q_f32(&rne[r][c]);
            float32x4_t csw = vld1q_f32(&rsw[r][c]);

            float32x4_t rsum = vaddq_f32(
                vaddq_f32(vaddq_f32(cn, cs), vaddq_f32(cw, ce)),
                vaddq_f32(vaddq_f32(cnw, cse), vaddq_f32(cne, csw)));

            #define MIN12N(m1, m2, a) do { \
                float32x4_t _nm1 = vminq_f32((m1), (a)); \
                float32x4_t _hi  = vmaxq_f32((m1), (a)); \
                (m2) = vminq_f32((m2), _hi); \
                (m1) = _nm1; \
            } while (0)
            float32x4_t m1 = vminq_f32(cn, cs);
            float32x4_t m2 = vmaxq_f32(cn, cs);
            MIN12N(m1, m2, cw);  MIN12N(m1, m2, ce);
            MIN12N(m1, m2, cnw); MIN12N(m1, m2, cse);
            MIN12N(m1, m2, cne); MIN12N(m1, m2, csw);
            #undef MIN12N

            float32x4_t l8 = vmulq_f32(bg, m1);
            float32x4_t l7 = vmulq_f32(bg, m2);
            vst1q_f32(ch0 + idx, v);
            vst1q_f32(ch1 + idx, l8);
            vst1q_f32(ch2 + idx, l7);
            vst1q_f32(ch3 + idx, vmulq_f32(bg, vmulq_n_f32(rsum, 0.125f)));

            float32x4_t min_we = vminq_f32(cw, ce);
            float32x4_t min_ns = vminq_f32(cn, cs);
            vst1q_f32(ch4 + idx, vmulq_f32(vmulq_f32(bg, vsubq_f32(v_one, cn)), vminq_f32(cs, min_we)));
            vst1q_f32(ch5 + idx, vmulq_f32(vmulq_f32(bg, vsubq_f32(v_one, cs)), vminq_f32(cn, min_we)));
            vst1q_f32(ch6 + idx, vmulq_f32(vmulq_f32(bg, vsubq_f32(v_one, ce)), vminq_f32(min_ns, cw)));
            vst1q_f32(ch7 + idx, vmulq_f32(vmulq_f32(bg, vsubq_f32(v_one, cw)), vminq_f32(min_ns, ce)));
            v_l7_acc = vaddq_f32(v_l7_acc, l7);
        }
        row_l7_sum += vaddvq_f32(v_l7_acc);
#endif
        for (; c < W; ++c) {
            int idx = r * W + c;
            float v = canon[r][c];
            float bg = 1.0f - v;
            float arr[8] = {
                rn[r][c], rs[r][c], rw[r][c], re[r][c],
                rnw[r][c], rse[r][c], rne[r][c], rsw[r][c]
            };
            float m1 = 1e9f, m2 = 1e9f, rsum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                float a = arr[k]; rsum += a;
                if (a < m1) { m2 = m1; m1 = a; }
                else if (a < m2) { m2 = a; }
            }
            float l7 = bg * m2;
            ch0[idx] = v;
            ch1[idx] = bg * m1;
            ch2[idx] = l7;
            ch3[idx] = bg * (rsum * 0.125f);
            float cn = arr[0], cs = arr[1], cw = arr[2], ce = arr[3];
            float min_we = cw < ce ? cw : ce;
            float min_ns = cn < cs ? cn : cs;
            ch4[idx] = bg * (1.0f - cn) * (cs < min_we ? cs : min_we);
            ch5[idx] = bg * (1.0f - cs) * (cn < min_we ? cn : min_we);
            ch6[idx] = bg * (1.0f - ce) * (min_ns < cw ? min_ns : cw);
            ch7[idx] = bg * (1.0f - cw) * (min_ns < ce ? min_ns : ce);
            row_l7_sum += l7;
        }
        loop_sum += row_l7_sum;
        if (y < 0.05f)  loop_top_sum += row_l7_sum;
        if (y > -0.05f) loop_bot_sum += row_l7_sum;
    }

    /* 5. Fine-Scale Separable Gaussian Jet (sigma=1.05, rad=2) */
    float tmp0[H][W], tmp1[H][W], tmp2[H][W];
    float ix[H][W], iy[H][W], ixx[H][W], ixy[H][W], iyy[H][W];
    zv6_conv1d_rows_3x_rad2(canon, tmp0, tmp1, tmp2);
    zv6_conv1d_cols_rad(tmp1, ix,  ZV6_G1_0, 2);
    zv6_conv1d_cols_rad(tmp0, iy,  ZV6_G1_1, 2);
    zv6_conv1d_cols_rad(tmp2, ixx, ZV6_G1_0, 2);
    zv6_conv1d_cols_rad(tmp1, ixy, ZV6_G1_1, 2);
    zv6_conv1d_cols_rad(tmp0, iyy, ZV6_G1_2, 2);

    float ridge1[NPIX], det1[NPIX], ocos1[NPIX], osin1[NPIX], curv1[NPIX];
    const float *ixf = &ix[0][0], *iyf = &iy[0][0];
    const float *ixxf = &ixx[0][0], *ixyf = &ixy[0][0], *iyyf = &iyy[0][0];
    float r1_max = 1e-3f, g_max = 1e-3f;

    int pi = 0;
#if ZV6_USE_AVX2
    __m256 vr1m = _mm256_set1_ps(1e-3f);
    __m256 vgm  = _mm256_set1_ps(1e-3f);
    const __m256 v0 = _mm256_setzero_ps();
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256 v2 = _mm256_set1_ps(2.0f);
    const __m256 v4 = _mm256_set1_ps(4.0f);
    const __m256 veps8 = _mm256_set1_ps(1e-8f);
    const __m256 veps12 = _mm256_set1_ps(1e-12f);
    const __m256 vc02 = _mm256_set1_ps(0.02f);
    const __m256 vc015 = _mm256_set1_ps(0.015f);
    for (; pi + 7 < NPIX; pi += 8) {
        __m256 gx = _mm256_loadu_ps(ixf + pi);
        __m256 gy = _mm256_loadu_ps(iyf + pi);
        __m256 fxx = _mm256_loadu_ps(ixxf + pi);
        __m256 fxy = _mm256_loadu_ps(ixyf + pi);
        __m256 fyy = _mm256_loadu_ps(iyyf + pi);
        __m256 tr = _mm256_add_ps(fxx, fyy);
        __m256 diff = _mm256_sub_ps(fxx, fyy);
        __m256 disc = _mm256_sqrt_ps(_mm256_fmadd_ps(diff, diff, _mm256_fmadd_ps(v4, _mm256_mul_ps(fxy, fxy), veps8)));
        __m256 lam1 = _mm256_mul_ps(vhalf, _mm256_sub_ps(tr, disc));
        __m256 lam2 = _mm256_mul_ps(vhalf, _mm256_add_ps(tr, disc));
        __m256 rd = _mm256_max_ps(_mm256_sub_ps(v0, lam1), v0);
        __m256 inv_disc = _mm256_div_ps(_mm256_set1_ps(1.0f), disc);
        _mm256_storeu_ps(ridge1 + pi, rd);
        _mm256_storeu_ps(det1 + pi, _mm256_mul_ps(lam1, lam2));
        _mm256_storeu_ps(ocos1 + pi, _mm256_mul_ps(rd, _mm256_mul_ps(diff, inv_disc)));
        _mm256_storeu_ps(osin1 + pi, _mm256_mul_ps(rd, _mm256_mul_ps(_mm256_mul_ps(v2, fxy), inv_disc)));

        __m256 gx2 = _mm256_mul_ps(gx, gx);
        __m256 gy2 = _mm256_mul_ps(gy, gy);
        __m256 g2  = _mm256_add_ps(gx2, gy2);
        __m256 g2e = _mm256_add_ps(g2, veps12);
        __m256 gmag = _mm256_sqrt_ps(g2e);
        __m256 num = _mm256_fnmadd_ps(_mm256_mul_ps(v2, _mm256_mul_ps(gx, gy)), fxy,
                                      _mm256_fmadd_ps(gx2, fyy, _mm256_mul_ps(gy2, fxx)));
        __m256 den = _mm256_add_ps(g2, vc02);
        __m256 den32 = _mm256_mul_ps(den, _mm256_sqrt_ps(den));
        __m256 th = zv6_tanh8(_mm256_mul_ps(_mm256_div_ps(num, den32), vhalf));
        __m256 wgt = _mm256_sqrt_ps(_mm256_div_ps(g2e, _mm256_add_ps(g2, vc015)));
        _mm256_storeu_ps(curv1 + pi, _mm256_mul_ps(th, wgt));

        vr1m = _mm256_max_ps(vr1m, rd);
        vgm  = _mm256_max_ps(vgm, gmag);
    }
    {
        float t1[8], t2[8];
        _mm256_storeu_ps(t1, vr1m);
        _mm256_storeu_ps(t2, vgm);
        for (int k = 0; k < 8; ++k) {
            if (t1[k] > r1_max) r1_max = t1[k];
            if (t2[k] > g_max)  g_max  = t2[k];
        }
    }
#elif ZV6_USE_NEON
    float32x4_t vr1m = vdupq_n_f32(1e-3f);
    float32x4_t vgm  = vdupq_n_f32(1e-3f);
    const float32x4_t v0 = vdupq_n_f32(0.0f);
    for (; pi + 3 < NPIX; pi += 4) {
        float32x4_t gx = vld1q_f32(ixf + pi);
        float32x4_t gy = vld1q_f32(iyf + pi);
        float32x4_t fxx = vld1q_f32(ixxf + pi);
        float32x4_t fxy = vld1q_f32(ixyf + pi);
        float32x4_t fyy = vld1q_f32(iyyf + pi);
        float32x4_t tr = vaddq_f32(fxx, fyy);
        float32x4_t diff = vsubq_f32(fxx, fyy);
        float32x4_t disc = vsqrtq_f32(vfmaq_f32(vfmaq_n_f32(vdupq_n_f32(1e-8f), vmulq_f32(fxy, fxy), 4.0f), diff, diff));
        float32x4_t lam1 = vmulq_n_f32(vsubq_f32(tr, disc), 0.5f);
        float32x4_t lam2 = vmulq_n_f32(vaddq_f32(tr, disc), 0.5f);
        float32x4_t rd = vmaxq_f32(vnegq_f32(lam1), v0);
        vst1q_f32(ridge1 + pi, rd);
        vst1q_f32(det1 + pi, vmulq_f32(lam1, lam2));
        vst1q_f32(ocos1 + pi, vmulq_f32(rd, vdivq_f32(diff, disc)));
        vst1q_f32(osin1 + pi, vmulq_f32(rd, vdivq_f32(vmulq_n_f32(fxy, 2.0f), disc)));

        float32x4_t gx2 = vmulq_f32(gx, gx);
        float32x4_t gy2 = vmulq_f32(gy, gy);
        float32x4_t g2  = vaddq_f32(gx2, gy2);
        float32x4_t g2e = vaddq_f32(g2, vdupq_n_f32(1e-12f));
        float32x4_t gmag = vsqrtq_f32(g2e);
        float32x4_t num = vfmsq_f32(vfmaq_f32(vmulq_f32(gy2, fxx), gx2, fyy),
                                    vmulq_n_f32(vmulq_f32(gx, gy), 2.0f), fxy);
        float32x4_t den = vaddq_f32(g2, vdupq_n_f32(0.02f));
        float32x4_t th  = zv6_tanh4(vmulq_n_f32(vdivq_f32(num, vmulq_f32(den, vsqrtq_f32(den))), 0.5f));
        float32x4_t wgt = vsqrtq_f32(vdivq_f32(g2e, vaddq_f32(g2, vdupq_n_f32(0.015f))));
        vst1q_f32(curv1 + pi, vmulq_f32(th, wgt));
        vr1m = vmaxq_f32(vr1m, rd);
        vgm  = vmaxq_f32(vgm, gmag);
    }
    r1_max = vmaxvq_f32(vr1m);
    g_max  = vmaxvq_f32(vgm);
#endif
    for (; pi < NPIX; ++pi) {
        float gx = ixf[pi], gy = iyf[pi];
        float fxx = ixxf[pi], fxy = ixyf[pi], fyy = iyyf[pi];
        float tr = fxx + fyy, diff = fxx - fyy;
        float disc = sqrtf(diff * diff + 4.0f * fxy * fxy + 1e-8f);
        float lam1 = 0.5f * (tr - disc), lam2 = 0.5f * (tr + disc);
        float rd = (-lam1 > 0.0f) ? -lam1 : 0.0f;
        ridge1[pi] = rd;
        det1[pi]   = lam1 * lam2;
        ocos1[pi]  = rd * (diff / disc);
        osin1[pi]  = rd * (2.0f * fxy / disc);
        float g2 = gx * gx + gy * gy;
        float gmag = sqrtf(g2 + 1e-12f);
        float num = gx * gx * fyy - 2.0f * gx * gy * fxy + gy * gy * fxx;
        float den = g2 + 0.02f;
        curv1[pi] = zv6_fast_tanhf((num / (den * sqrtf(den))) * 0.5f) * sqrtf((g2 + 1e-12f) / (g2 + 0.015f));
        if (rd > r1_max) r1_max = rd;
        if (gmag > g_max) g_max = gmag;
    }

    float inv_r1 = 1.0f / r1_max;
    float inv_g  = 1.0f / g_max;
    float inv_r1_sq2 = inv_r1 * inv_r1 * 2.0f;

    float *ch8  = out_fields + 8 * NPIX;
    float *ch9  = out_fields + 9 * NPIX;
    float *ch10 = out_fields + 10 * NPIX;
    float *ch11 = out_fields + 11 * NPIX;
    float *ch12 = out_fields + 12 * NPIX;
    float *ch13 = out_fields + 13 * NPIX;
    float *ch14 = out_fields + 14 * NPIX;
    float *ch15 = out_fields + 15 * NPIX;

    pi = 0;
#if ZV6_USE_AVX2
    __m256 vir1 = _mm256_set1_ps(inv_r1);
    __m256 vig  = _mm256_set1_ps(inv_g);
    __m256 vir1sq2 = _mm256_set1_ps(inv_r1_sq2);
    __m256 v07  = _mm256_set1_ps(0.7f);
    for (; pi + 7 < NPIX; pi += 8) {
        _mm256_storeu_ps(ch8 + pi,  _mm256_mul_ps(_mm256_loadu_ps(ridge1 + pi), vir1));
        _mm256_storeu_ps(ch9 + pi,  zv6_tanh8(_mm256_mul_ps(_mm256_loadu_ps(det1 + pi), vir1sq2)));
        _mm256_storeu_ps(ch10 + pi, _mm256_mul_ps(_mm256_loadu_ps(ocos1 + pi), vir1));
        _mm256_storeu_ps(ch11 + pi, _mm256_mul_ps(_mm256_loadu_ps(osin1 + pi), vir1));
        _mm256_storeu_ps(ch12 + pi, _mm256_mul_ps(_mm256_loadu_ps(ixf + pi), vig));
        _mm256_storeu_ps(ch13 + pi, _mm256_mul_ps(_mm256_loadu_ps(iyf + pi), vig));
        _mm256_storeu_ps(ch14 + pi, _mm256_mul_ps(_mm256_loadu_ps(curv1 + pi), v07));
    }
#elif ZV6_USE_NEON
    for (; pi + 3 < NPIX; pi += 4) {
        vst1q_f32(ch8 + pi,  vmulq_n_f32(vld1q_f32(ridge1 + pi), inv_r1));
        vst1q_f32(ch9 + pi,  zv6_tanh4(vmulq_n_f32(vld1q_f32(det1 + pi), inv_r1_sq2)));
        vst1q_f32(ch10 + pi, vmulq_n_f32(vld1q_f32(ocos1 + pi), inv_r1));
        vst1q_f32(ch11 + pi, vmulq_n_f32(vld1q_f32(osin1 + pi), inv_r1));
        vst1q_f32(ch12 + pi, vmulq_n_f32(vld1q_f32(ixf + pi), inv_g));
        vst1q_f32(ch13 + pi, vmulq_n_f32(vld1q_f32(iyf + pi), inv_g));
        vst1q_f32(ch14 + pi, vmulq_n_f32(vld1q_f32(curv1 + pi), 0.7f));
    }
#endif
    for (; pi < NPIX; ++pi) {
        ch8[pi]  = ridge1[pi] * inv_r1;
        ch9[pi]  = zv6_fast_tanhf(det1[pi] * inv_r1_sq2);
        ch10[pi] = ocos1[pi] * inv_r1;
        ch11[pi] = osin1[pi] * inv_r1;
        ch12[pi] = ixf[pi] * inv_g;
        ch13[pi] = iyf[pi] * inv_g;
        ch14[pi] = curv1[pi] * 0.7f;
    }

    /* 6. Coarse-Scale Ridge Backbone (sigma=2.0, rad=4) */
    zv6_conv1d_rows_3x_rad4(canon, tmp0, tmp1, tmp2);
    zv6_conv1d_cols_rad(tmp2, ixx, ZV6_G2_0, 4);
    zv6_conv1d_cols_rad(tmp1, ixy, ZV6_G2_1, 4);
    zv6_conv1d_cols_rad(tmp0, iyy, ZV6_G2_2, 4);

    float ridge2[NPIX];
    float r2_max = 1e-3f;
    pi = 0;
#if ZV6_USE_AVX2
    __m256 vr2m = _mm256_set1_ps(1e-3f);
    for (; pi + 7 < NPIX; pi += 8) {
        __m256 fxx = _mm256_loadu_ps(ixxf + pi);
        __m256 fxy = _mm256_loadu_ps(ixyf + pi);
        __m256 fyy = _mm256_loadu_ps(iyyf + pi);
        __m256 tr = _mm256_add_ps(fxx, fyy);
        __m256 diff = _mm256_sub_ps(fxx, fyy);
        __m256 disc = _mm256_sqrt_ps(_mm256_fmadd_ps(diff, diff, _mm256_fmadd_ps(v4, _mm256_mul_ps(fxy, fxy), veps8)));
        __m256 lam1 = _mm256_mul_ps(vhalf, _mm256_sub_ps(tr, disc));
        __m256 rd = _mm256_max_ps(_mm256_sub_ps(v0, lam1), v0);
        _mm256_storeu_ps(ridge2 + pi, rd);
        vr2m = _mm256_max_ps(vr2m, rd);
    }
    {
        float t[8]; _mm256_storeu_ps(t, vr2m);
        for (int k = 0; k < 8; ++k) if (t[k] > r2_max) r2_max = t[k];
    }
#elif ZV6_USE_NEON
    float32x4_t vr2m = vdupq_n_f32(1e-3f);
    for (; pi + 3 < NPIX; pi += 4) {
        float32x4_t fxx = vld1q_f32(ixxf + pi);
        float32x4_t fxy = vld1q_f32(ixyf + pi);
        float32x4_t fyy = vld1q_f32(iyyf + pi);
        float32x4_t tr = vaddq_f32(fxx, fyy);
        float32x4_t diff = vsubq_f32(fxx, fyy);
        float32x4_t disc = vsqrtq_f32(vfmaq_f32(vfmaq_n_f32(vdupq_n_f32(1e-8f), vmulq_f32(fxy, fxy), 4.0f), diff, diff));
        float32x4_t lam1 = vmulq_n_f32(vsubq_f32(tr, disc), 0.5f);
        float32x4_t rd = vmaxq_f32(vnegq_f32(lam1), v0);
        vst1q_f32(ridge2 + pi, rd);
        vr2m = vmaxq_f32(vr2m, rd);
    }
    r2_max = vmaxvq_f32(vr2m);
#endif
    for (; pi < NPIX; ++pi) {
        float tr = ixxf[pi] + iyyf[pi], diff = ixxf[pi] - iyyf[pi];
        float disc = sqrtf(diff * diff + 4.0f * ixyf[pi] * ixyf[pi] + 1e-8f);
        float lam1 = 0.5f * (tr - disc);
        float rd = (-lam1 > 0.0f) ? -lam1 : 0.0f;
        ridge2[pi] = rd;
        if (rd > r2_max) r2_max = rd;
    }
    float inv_r2 = 1.0f / r2_max;
    for (int i = 0; i < NPIX; ++i) ch15[i] = ridge2[i] * inv_r2;

    /* Optional Channel 16 (field_mode == 1): 3x3 Isotropic Crispness LoG */
    if (field_mode == 1) {
        float *ch16 = out_fields + 16 * NPIX;
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                float vc = canon[r][c];
                float s4 = zv6_get_px_zero(canon, r - 1, c) + zv6_get_px_zero(canon, r + 1, c)
                         + zv6_get_px_zero(canon, r, c - 1) + zv6_get_px_zero(canon, r, c + 1);
                float sd = zv6_get_px_zero(canon, r - 1, c - 1) + zv6_get_px_zero(canon, r - 1, c + 1)
                         + zv6_get_px_zero(canon, r + 1, c - 1) + zv6_get_px_zero(canon, r + 1, c + 1);
                ch16[r * W + c] = zv6_fast_tanhf((vc - (0.20f * s4 + 0.05f * sd)) * 2.5f);
            }
        }
    }

    /* Full v4 extra channels (field_mode == 2): Persistent Homology + 2D SDF + Medial Core + 3x3 LoG */
    float hole_mass = 0.0f, hole_peak = 0.0f, hole_top = 0.0f, hole_bot = 0.0f;
    float hole_sep_y = 0.0f, r_stroke = 1.0f;
    int hole_peaks_cnt = 0;

    if (field_mode == 2) {
        float *ch16 = out_fields + 16 * NPIX;
        float *ch17 = out_fields + 17 * NPIX;
        float *ch18 = out_fields + 18 * NPIX;
        float *ch19 = out_fields + 19 * NPIX;

        float hole[H][W];
        if (use_dial_homology) zv6_hole_persistence_dial(canon, hole);
        else                   zv6_hole_persistence_sweep(canon, hole);

        float hole_my = 0.0f, hole_my2 = 0.0f;
        for (int r = 0; r < H; ++r) {
            float y = (float)r * inv_half - 1.0f;
            for (int c = 0; c < W; ++c) {
                float hv = hole[r][c];
                ch16[r * W + c] = hv;
                if (hv > 1e-4f) {
                    hole_mass += hv;
                    if (hv > hole_peak) hole_peak = hv;
                    if (y < 0.0f) hole_top += hv; else hole_bot += hv;
                    hole_my += hv * y;
                    hole_my2 += hv * y * y;
                }
                if (hv > 0.18f && r >= 2 && r < H - 2 && c >= 2 && c < W - 2) {
                    int is_max = 1;
                    for (int dr = -2; dr <= 2 && is_max; ++dr) {
                        for (int dc = -2; dc <= 2; ++dc) {
                            if (dr == 0 && dc == 0) continue;
                            float nh = hole[r + dr][c + dc];
                            if (nh > hv || (nh == hv && (dr < 0 || (dr == 0 && dc < 0)))) {
                                is_max = 0; break;
                            }
                        }
                    }
                    if (is_max) hole_peaks_cnt++;
                }
            }
        }
        float hole_cy = (hole_mass > 1e-3f) ? (hole_my / hole_mass) : 0.0f;
        float hole_var_y = (hole_mass > 1e-3f) ? (hole_my2 / hole_mass - hole_cy * hole_cy) : 0.0f;
        if (hole_var_y < 0.0f) hole_var_y = 0.0f;
        hole_sep_y = sqrtf(hole_var_y);

        /* Exact 2D Signed Euclidean Distance Field + Normalized Medial Core */
        uint8_t fg_mask[H][W], bg_mask[H][W];
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                uint8_t fg = (canon[r][c] >= 0.28f) ? 1u : 0u;
                fg_mask[r][c] = fg;
                bg_mask[r][c] = (uint8_t)(1u - fg);
            }
        }
        float edt_fg[H][W], edt_bg[H][W];
        zv6_edt_2d(fg_mask, edt_fg);
        zv6_edt_2d(bg_mask, edt_bg);

        float r_num = 0.0f, r_den = 0.0f, r_max = 0.0f;
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                float df = edt_fg[r][c];
                if (df > r_max) r_max = df;
                float rw_val = ridge1[r * W + c] * inv_r1;
                if (df > 0.0f && rw_val > 0.35f) {
                    r_num += df * rw_val;
                    r_den += rw_val;
                }
            }
        }
        r_stroke = (r_den > 1e-3f) ? (r_num / r_den) : (r_max > 0.5f ? r_max : 1.0f);
        if (r_stroke < 1.0f) r_stroke = 1.0f;
        float inv_r_stroke = 1.0f / r_stroke;

        const float *efg = &edt_fg[0][0], *ebg = &edt_bg[0][0];
        pi = 0;
#if ZV6_USE_AVX2
        __m256 vthird = _mm256_set1_ps(0.333333f);
        __m256 virs   = _mm256_set1_ps(inv_r_stroke);
        __m256 v15    = _mm256_set1_ps(1.5f);
        __m256 v23    = _mm256_set1_ps(0.666667f);
        for (; pi + 7 < NPIX; pi += 8) {
            __m256 df = _mm256_loadu_ps(efg + pi);
            __m256 db = _mm256_loadu_ps(ebg + pi);
            _mm256_storeu_ps(ch17 + pi, zv6_tanh8(_mm256_mul_ps(_mm256_sub_ps(df, db), vthird)));
            __m256 mc = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(df, virs), v0), v15);
            _mm256_storeu_ps(ch18 + pi, _mm256_mul_ps(mc, v23));
        }
#elif ZV6_USE_NEON
        for (; pi + 3 < NPIX; pi += 4) {
            float32x4_t df = vld1q_f32(efg + pi);
            float32x4_t db = vld1q_f32(ebg + pi);
            vst1q_f32(ch17 + pi, zv6_tanh4(vmulq_n_f32(vsubq_f32(df, db), 0.333333f)));
            float32x4_t mc = vminq_f32(vmaxq_f32(vmulq_n_f32(df, inv_r_stroke), v0), vdupq_n_f32(1.5f));
            vst1q_f32(ch18 + pi, vmulq_n_f32(mc, 0.666667f));
        }
#endif
        for (; pi < NPIX; ++pi) {
            ch17[pi] = zv6_fast_tanhf((efg[pi] - ebg[pi]) * 0.333333f);
            ch18[pi] = zv6_clampf(efg[pi] * inv_r_stroke, 0.0f, 1.5f) * 0.666667f;
        }

        /* Channel 19: 3x3 Isotropic Crispness Laplacian */
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                float vc = canon[r][c];
                float s4 = zv6_get_px_zero(canon, r - 1, c) + zv6_get_px_zero(canon, r + 1, c)
                         + zv6_get_px_zero(canon, r, c - 1) + zv6_get_px_zero(canon, r, c + 1);
                float sd = zv6_get_px_zero(canon, r - 1, c - 1) + zv6_get_px_zero(canon, r - 1, c + 1)
                         + zv6_get_px_zero(canon, r + 1, c - 1) + zv6_get_px_zero(canon, r + 1, c + 1);
                ch19[r * W + c] = zv6_fast_tanhf((vc - (0.20f * s4 + 0.05f * sd)) * 2.5f);
            }
        }
    }

    /* 7. Intrinsic Geometric & Topological Invariants */
    float cm00 = 0.0f, c_mu20 = 0.0f, c_mu02 = 0.0f, m30 = 0.0f, m03 = 0.0f;
    float mean_r2 = 0.0f, center_m = 0.0f, top_m = 0.0f, left_m = 0.0f, tv = 0.0f;
    for (int r = 0; r < H; ++r) {
        float y = (float)r * inv_half - 1.0f;
        float y2 = y * y, y3 = y2 * y;
        for (int c = 0; c < W; ++c) {
            float v = canon[r][c];
            float x = (float)c * inv_half - 1.0f;
            float x2 = x * x;
            cm00 += v;
            c_mu20 += v * x2;
            c_mu02 += v * y2;
            m30 += v * x2 * x;
            m03 += v * y3;
            mean_r2 += v * (x2 + y2);
            if (r >= 11 && r < 17 && c >= 11 && c < 17) center_m += v;
            if (r < 14) top_m += v;
            if (c < 14) left_m += v;
            if (c + 1 < W) tv += fabsf(canon[r][c + 1] - v);
            if (r + 1 < H) tv += fabsf(canon[r + 1][c] - v);
        }
    }
    if (cm00 < 1e-4f) cm00 = 1e-4f;
    float c_sx = sqrtf((c_mu20 / cm00) > 1e-4f ? (c_mu20 / cm00) : 1e-4f);
    float c_sy = sqrtf((c_mu02 / cm00) > 1e-4f ? (c_mu02 / cm00) : 1e-4f);
    float aspect = logf((std_x + 0.02f) / (std_y + 0.02f));
    float skew_x = zv6_clampf((m30 / cm00) / (c_sx * c_sx * c_sx + 1e-3f), -3.0f, 3.0f);
    float skew_y = zv6_clampf((m03 / cm00) / (c_sy * c_sy * c_sy + 1e-3f), -3.0f, 3.0f);
    float iso = logf(zv6_clampf((tv * tv) / (4.0f * (float)M_PI * cm00 + 1e-2f), 1.0f, 1e6f)) / 5.0f;

    out_inv[0] = aspect;
    out_inv[1] = skew_x;
    out_inv[2] = skew_y;
    out_inv[3] = mean_r2 / cm00;
    out_inv[4] = center_m / 36.0f;
    out_inv[5] = iso;
    out_inv[6] = (top_m / cm00) - 0.5f;
    out_inv[7] = (left_m / cm00) - 0.5f;
    if (field_mode == 2) {
        out_inv[8]  = logf(1.0f + loop_sum) * 0.25f;
        out_inv[9]  = (loop_top_sum - loop_bot_sum) / (loop_sum + 1.0f);
        out_inv[10] = hole_peak;
        out_inv[11] = logf(1.0f + hole_mass) * 0.25f;
        out_inv[12] = (hole_top - hole_bot) / (hole_mass + 0.25f);
        out_inv[13] = hole_sep_y;
        out_inv[14] = zv6_clampf((float)hole_peaks_cnt, 0.0f, 3.0f) * 0.5f;
        out_inv[15] = logf(r_stroke + 0.5f) - 0.7f;
    } else {
        out_inv[8]  = log1pf(loop_top_sum) / 4.0f;
        out_inv[9]  = log1pf(loop_bot_sum) / 4.0f;
    }
}

/* =========================================================================
 * On-the-Fly Dequantizing SIMD Neural Microkernels (AVX2 / NEON / Scalar)
 * ========================================================================= */

/* Norm + SiLU:
 *   G == 0 -> Folded BatchNorm affine (y = x * scale[c] + bias[c]) + SiLU
 *   G >  0 -> GroupNorm(G, C, eps=1e-5) + SiLU */
static void zv6_norm_silu(
    float * restrict x, int C, int HW, int G,
    const Zv6TensorView *nw_tv, const Zv6TensorView *nb_tv
) {
    float gw[MAX_HVC_CAP], gb[MAX_HVC_CAP];
    zv6_dequant_slice(nw_tv, 0u, (uint32_t)C, gw);
    zv6_dequant_slice(nb_tv, 0u, (uint32_t)C, gb);

    if (G == 0) {
        /* Folded BN affine + fast SIMD SiLU */
        for (int c = 0; c < C; ++c) {
            float sc = gw[c], bi = gb[c];
            float * restrict cp = x + c * HW;
            int i = 0;
#if ZV6_USE_AVX2
            __m256 vsc = _mm256_set1_ps(sc);
            __m256 vbi = _mm256_set1_ps(bi);
            for (; i + 7 < HW; i += 8) {
                __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(cp + i), vsc, vbi);
                _mm256_storeu_ps(cp + i, zv6_silu8(v));
            }
#elif ZV6_USE_NEON
            float32x4_t vbi = vdupq_n_f32(bi);
            for (; i + 3 < HW; i += 4) {
                float32x4_t v = vfmaq_n_f32(vbi, vld1q_f32(cp + i), sc);
                vst1q_f32(cp + i, zv6_silu4(v));
            }
#endif
            for (; i < HW; ++i) cp[i] = zv6_fast_siluf(cp[i] * sc + bi);
        }
        return;
    }

    int cpg = C / G;
    int gsize = cpg * HW;
    float inv_gsize = 1.0f / (float)gsize;
    for (int g = 0; g < G; ++g) {
        float * restrict gp = x + g * gsize;
        float mean = 0.0f;
        int i = 0;
#if ZV6_USE_AVX2
        __m256 vm = _mm256_setzero_ps();
        for (; i + 7 < gsize; i += 8) vm = _mm256_add_ps(vm, _mm256_loadu_ps(gp + i));
        mean = zv6_hsum8(vm);
#elif ZV6_USE_NEON
        float32x4_t vm = vdupq_n_f32(0.0f);
        for (; i + 3 < gsize; i += 4) vm = vaddq_f32(vm, vld1q_f32(gp + i));
        mean = vaddvq_f32(vm);
#endif
        for (; i < gsize; ++i) mean += gp[i];
        mean *= inv_gsize;

        float var = 0.0f;
        i = 0;
#if ZV6_USE_AVX2
        __m256 vv = _mm256_setzero_ps();
        __m256 vmean = _mm256_set1_ps(mean);
        for (; i + 7 < gsize; i += 8) {
            __m256 d = _mm256_sub_ps(_mm256_loadu_ps(gp + i), vmean);
            vv = _mm256_fmadd_ps(d, d, vv);
        }
        var = zv6_hsum8(vv);
#elif ZV6_USE_NEON
        float32x4_t vv = vdupq_n_f32(0.0f);
        float32x4_t vmean = vdupq_n_f32(mean);
        for (; i + 3 < gsize; i += 4) {
            float32x4_t d = vsubq_f32(vld1q_f32(gp + i), vmean);
            vv = vfmaq_f32(vv, d, d);
        }
        var = vaddvq_f32(vv);
#endif
        for (; i < gsize; ++i) { float d = gp[i] - mean; var += d * d; }
        float inv_std = 1.0f / sqrtf(var * inv_gsize + 1e-5f);

        for (int lc = 0; lc < cpg; ++lc) {
            int c = g * cpg + lc;
            float sc = gw[c] * inv_std;
            float bi = gb[c] - mean * sc;
            float * restrict cp = x + c * HW;
            i = 0;
#if ZV6_USE_AVX2
            __m256 vsc = _mm256_set1_ps(sc);
            __m256 vbi = _mm256_set1_ps(bi);
            for (; i + 7 < HW; i += 8) {
                __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(cp + i), vsc, vbi);
                _mm256_storeu_ps(cp + i, zv6_silu8(v));
            }
#elif ZV6_USE_NEON
            float32x4_t vbi = vdupq_n_f32(bi);
            for (; i + 3 < HW; i += 4) {
                float32x4_t v = vfmaq_n_f32(vbi, vld1q_f32(cp + i), sc);
                vst1q_f32(cp + i, zv6_silu4(v));
            }
#endif
            for (; i < HW; ++i) cp[i] = zv6_fast_siluf(cp[i] * sc + bi);
        }
    }
}

/* 8-OC / 4-OC Register-Blocked Conv1x1 with L1d Spatial Tiling (ZERO VMASKMOVPS!) */
static void zv6_conv1x1(
    const float * restrict in, const Zv6TensorView *w, float * restrict out,
    int Cin, int Cout, int HW
) {
    int oc = 0;
#if ZV6_USE_AVX2
    for (; oc + 7 < Cout; oc += 8) {
        float * restrict op0 = out + (oc + 0) * HW;
        float * restrict op1 = out + (oc + 1) * HW;
        float * restrict op2 = out + (oc + 2) * HW;
        float * restrict op3 = out + (oc + 3) * HW;
        float * restrict op4 = out + (oc + 4) * HW;
        float * restrict op5 = out + (oc + 5) * HW;
        float * restrict op6 = out + (oc + 6) * HW;
        float * restrict op7 = out + (oc + 7) * HW;
        float wk[8][MAX_T1_CH];
        for (int j = 0; j < 8; ++j) zv6_dequant_slice(w, (uint32_t)((oc + j) * Cin), (uint32_t)Cin, wk[j]);

        /* Stream ic outside i: keeps in[ic] (3.1KB) + out[8] (<=25KB) 100% L1d hot! */
        for (int ic = 0; ic < Cin; ++ic) {
            const float * restrict ip = in + ic * HW;
            const int first = (ic == 0);
            __m256 w0 = _mm256_set1_ps(wk[0][ic]), w1 = _mm256_set1_ps(wk[1][ic]);
            __m256 w2 = _mm256_set1_ps(wk[2][ic]), w3 = _mm256_set1_ps(wk[3][ic]);
            __m256 w4 = _mm256_set1_ps(wk[4][ic]), w5 = _mm256_set1_ps(wk[5][ic]);
            __m256 w6 = _mm256_set1_ps(wk[6][ic]), w7 = _mm256_set1_ps(wk[7][ic]);
            int i = 0;
            if (first) {
                for (; i + 7 < HW; i += 8) {
                    __m256 x = _mm256_loadu_ps(ip + i);
                    _mm256_storeu_ps(op0 + i, _mm256_mul_ps(x, w0));
                    _mm256_storeu_ps(op1 + i, _mm256_mul_ps(x, w1));
                    _mm256_storeu_ps(op2 + i, _mm256_mul_ps(x, w2));
                    _mm256_storeu_ps(op3 + i, _mm256_mul_ps(x, w3));
                    _mm256_storeu_ps(op4 + i, _mm256_mul_ps(x, w4));
                    _mm256_storeu_ps(op5 + i, _mm256_mul_ps(x, w5));
                    _mm256_storeu_ps(op6 + i, _mm256_mul_ps(x, w6));
                    _mm256_storeu_ps(op7 + i, _mm256_mul_ps(x, w7));
                }
                for (; i + 3 < HW; i += 4) {
                    __m128 x = _mm_loadu_ps(ip + i);
                    _mm_storeu_ps(op0 + i, _mm_mul_ps(x, _mm_set1_ps(wk[0][ic])));
                    _mm_storeu_ps(op1 + i, _mm_mul_ps(x, _mm_set1_ps(wk[1][ic])));
                    _mm_storeu_ps(op2 + i, _mm_mul_ps(x, _mm_set1_ps(wk[2][ic])));
                    _mm_storeu_ps(op3 + i, _mm_mul_ps(x, _mm_set1_ps(wk[3][ic])));
                    _mm_storeu_ps(op4 + i, _mm_mul_ps(x, _mm_set1_ps(wk[4][ic])));
                    _mm_storeu_ps(op5 + i, _mm_mul_ps(x, _mm_set1_ps(wk[5][ic])));
                    _mm_storeu_ps(op6 + i, _mm_mul_ps(x, _mm_set1_ps(wk[6][ic])));
                    _mm_storeu_ps(op7 + i, _mm_mul_ps(x, _mm_set1_ps(wk[7][ic])));
                }
                for (; i < HW; ++i) {
                    float x = ip[i];
                    op0[i]=x*wk[0][ic]; op1[i]=x*wk[1][ic]; op2[i]=x*wk[2][ic]; op3[i]=x*wk[3][ic];
                    op4[i]=x*wk[4][ic]; op5[i]=x*wk[5][ic]; op6[i]=x*wk[6][ic]; op7[i]=x*wk[7][ic];
                }
            } else {
                for (; i + 7 < HW; i += 8) {
                    __m256 x = _mm256_loadu_ps(ip + i);
                    _mm256_storeu_ps(op0 + i, _mm256_fmadd_ps(x, w0, _mm256_loadu_ps(op0 + i)));
                    _mm256_storeu_ps(op1 + i, _mm256_fmadd_ps(x, w1, _mm256_loadu_ps(op1 + i)));
                    _mm256_storeu_ps(op2 + i, _mm256_fmadd_ps(x, w2, _mm256_loadu_ps(op2 + i)));
                    _mm256_storeu_ps(op3 + i, _mm256_fmadd_ps(x, w3, _mm256_loadu_ps(op3 + i)));
                    _mm256_storeu_ps(op4 + i, _mm256_fmadd_ps(x, w4, _mm256_loadu_ps(op4 + i)));
                    _mm256_storeu_ps(op5 + i, _mm256_fmadd_ps(x, w5, _mm256_loadu_ps(op5 + i)));
                    _mm256_storeu_ps(op6 + i, _mm256_fmadd_ps(x, w6, _mm256_loadu_ps(op6 + i)));
                    _mm256_storeu_ps(op7 + i, _mm256_fmadd_ps(x, w7, _mm256_loadu_ps(op7 + i)));
                }
                for (; i + 3 < HW; i += 4) {
                    __m128 x = _mm_loadu_ps(ip + i);
                    _mm_storeu_ps(op0 + i, _mm_fmadd_ps(x, _mm_set1_ps(wk[0][ic]), _mm_loadu_ps(op0 + i)));
                    _mm_storeu_ps(op1 + i, _mm_fmadd_ps(x, _mm_set1_ps(wk[1][ic]), _mm_loadu_ps(op1 + i)));
                    _mm_storeu_ps(op2 + i, _mm_fmadd_ps(x, _mm_set1_ps(wk[2][ic]), _mm_loadu_ps(op2 + i)));
                    _mm_storeu_ps(op3 + i, _mm_fmadd_ps(x, _mm_set1_ps(wk[3][ic]), _mm_loadu_ps(op3 + i)));
                    _mm_storeu_ps(op4 + i, _mm_fmadd_ps(x, _mm_set1_ps(wk[4][ic]), _mm_loadu_ps(op4 + i)));
                    _mm_storeu_ps(op5 + i, _mm_fmadd_ps(x, _mm_set1_ps(wk[5][ic]), _mm_loadu_ps(op5 + i)));
                    _mm_storeu_ps(op6 + i, _mm_fmadd_ps(x, _mm_set1_ps(wk[6][ic]), _mm_loadu_ps(op6 + i)));
                    _mm_storeu_ps(op7 + i, _mm_fmadd_ps(x, _mm_set1_ps(wk[7][ic]), _mm_loadu_ps(op7 + i)));
                }
                for (; i < HW; ++i) {
                    float x = ip[i];
                    op0[i]+=x*wk[0][ic]; op1[i]+=x*wk[1][ic]; op2[i]+=x*wk[2][ic]; op3[i]+=x*wk[3][ic];
                    op4[i]+=x*wk[4][ic]; op5[i]+=x*wk[5][ic]; op6[i]+=x*wk[6][ic]; op7[i]+=x*wk[7][ic];
                }
            }
        }
    }
#elif ZV6_USE_NEON
    for (; oc + 7 < Cout; oc += 8) {
        float * restrict op0 = out + (oc + 0) * HW;
        float * restrict op1 = out + (oc + 1) * HW;
        float * restrict op2 = out + (oc + 2) * HW;
        float * restrict op3 = out + (oc + 3) * HW;
        float * restrict op4 = out + (oc + 4) * HW;
        float * restrict op5 = out + (oc + 5) * HW;
        float * restrict op6 = out + (oc + 6) * HW;
        float * restrict op7 = out + (oc + 7) * HW;
        float wk[8][MAX_T1_CH];
        for (int j = 0; j < 8; ++j) zv6_dequant_slice(w, (uint32_t)((oc + j) * Cin), (uint32_t)Cin, wk[j]);
        int i = 0;
        for (; i + 3 < HW; i += 4) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            float32x4_t a4 = vdupq_n_f32(0.0f), a5 = vdupq_n_f32(0.0f);
            float32x4_t a6 = vdupq_n_f32(0.0f), a7 = vdupq_n_f32(0.0f);
            for (int ic = 0; ic < Cin; ++ic) {
                float32x4_t x = vld1q_f32(in + ic * HW + i);
                a0 = vfmaq_n_f32(a0, x, wk[0][ic]); a1 = vfmaq_n_f32(a1, x, wk[1][ic]);
                a2 = vfmaq_n_f32(a2, x, wk[2][ic]); a3 = vfmaq_n_f32(a3, x, wk[3][ic]);
                a4 = vfmaq_n_f32(a4, x, wk[4][ic]); a5 = vfmaq_n_f32(a5, x, wk[5][ic]);
                a6 = vfmaq_n_f32(a6, x, wk[6][ic]); a7 = vfmaq_n_f32(a7, x, wk[7][ic]);
            }
            vst1q_f32(op0 + i, a0); vst1q_f32(op1 + i, a1);
            vst1q_f32(op2 + i, a2); vst1q_f32(op3 + i, a3);
            vst1q_f32(op4 + i, a4); vst1q_f32(op5 + i, a5);
            vst1q_f32(op6 + i, a6); vst1q_f32(op7 + i, a7);
        }
        for (; i < HW; ++i) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int ic = 0; ic < Cin; ++ic) {
                float x = in[ic * HW + i];
                s0 += x * wk[0][ic]; s1 += x * wk[1][ic]; s2 += x * wk[2][ic]; s3 += x * wk[3][ic];
                s4 += x * wk[4][ic]; s5 += x * wk[5][ic]; s6 += x * wk[6][ic]; s7 += x * wk[7][ic];
            }
            op0[i] = s0; op1[i] = s1; op2[i] = s2; op3[i] = s3;
            op4[i] = s4; op5[i] = s5; op6[i] = s6; op7[i] = s7;
        }
    }
#endif
    for (; oc + 3 < Cout; oc += 4) {
        float * restrict op0 = out + (oc + 0) * HW;
        float * restrict op1 = out + (oc + 1) * HW;
        float * restrict op2 = out + (oc + 2) * HW;
        float * restrict op3 = out + (oc + 3) * HW;
        float wk0[MAX_T1_CH], wk1[MAX_T1_CH], wk2[MAX_T1_CH], wk3[MAX_T1_CH];
        zv6_dequant_slice(w, (uint32_t)((oc + 0) * Cin), (uint32_t)Cin, wk0);
        zv6_dequant_slice(w, (uint32_t)((oc + 1) * Cin), (uint32_t)Cin, wk1);
        zv6_dequant_slice(w, (uint32_t)((oc + 2) * Cin), (uint32_t)Cin, wk2);
        zv6_dequant_slice(w, (uint32_t)((oc + 3) * Cin), (uint32_t)Cin, wk3);

        int i = 0;
#if ZV6_USE_AVX2
        for (; i + 7 < HW; i += 8) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int ic = 0; ic < Cin; ++ic) {
                __m256 x = _mm256_loadu_ps(in + ic * HW + i);
                a0 = _mm256_fmadd_ps(x, _mm256_set1_ps(wk0[ic]), a0);
                a1 = _mm256_fmadd_ps(x, _mm256_set1_ps(wk1[ic]), a1);
                a2 = _mm256_fmadd_ps(x, _mm256_set1_ps(wk2[ic]), a2);
                a3 = _mm256_fmadd_ps(x, _mm256_set1_ps(wk3[ic]), a3);
            }
            _mm256_storeu_ps(op0 + i, a0); _mm256_storeu_ps(op1 + i, a1);
            _mm256_storeu_ps(op2 + i, a2); _mm256_storeu_ps(op3 + i, a3);
        }
        for (; i + 3 < HW; i += 4) {
            __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
            __m128 a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
            for (int ic = 0; ic < Cin; ++ic) {
                __m128 x = _mm_loadu_ps(in + ic * HW + i);
                a0 = _mm_fmadd_ps(x, _mm_set1_ps(wk0[ic]), a0);
                a1 = _mm_fmadd_ps(x, _mm_set1_ps(wk1[ic]), a1);
                a2 = _mm_fmadd_ps(x, _mm_set1_ps(wk2[ic]), a2);
                a3 = _mm_fmadd_ps(x, _mm_set1_ps(wk3[ic]), a3);
            }
            _mm_storeu_ps(op0 + i, a0); _mm_storeu_ps(op1 + i, a1);
            _mm_storeu_ps(op2 + i, a2); _mm_storeu_ps(op3 + i, a3);
        }
#elif ZV6_USE_NEON
        for (; i + 3 < HW; i += 4) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (int ic = 0; ic < Cin; ++ic) {
                float32x4_t x = vld1q_f32(in + ic * HW + i);
                a0 = vfmaq_n_f32(a0, x, wk0[ic]); a1 = vfmaq_n_f32(a1, x, wk1[ic]);
                a2 = vfmaq_n_f32(a2, x, wk2[ic]); a3 = vfmaq_n_f32(a3, x, wk3[ic]);
            }
            vst1q_f32(op0 + i, a0); vst1q_f32(op1 + i, a1);
            vst1q_f32(op2 + i, a2); vst1q_f32(op3 + i, a3);
        }
#endif
        for (; i < HW; ++i) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int ic = 0; ic < Cin; ++ic) {
                float x = in[ic * HW + i];
                a0 += x * wk0[ic]; a1 += x * wk1[ic];
                a2 += x * wk2[ic]; a3 += x * wk3[ic];
            }
            op0[i] = a0; op1[i] = a1; op2[i] = a2; op3[i] = a3;
        }
    }
    for (; oc < Cout; ++oc) {
        float * restrict op = out + oc * HW;
        float wk[MAX_T1_CH];
        zv6_dequant_slice(w, (uint32_t)(oc * Cin), (uint32_t)Cin, wk);
        int i = 0;
#if ZV6_USE_AVX2
        for (; i + 7 < HW; i += 8) {
            __m256 a = _mm256_setzero_ps();
            for (int ic = 0; ic < Cin; ++ic) {
                a = _mm256_fmadd_ps(_mm256_loadu_ps(in + ic * HW + i), _mm256_set1_ps(wk[ic]), a);
            }
            _mm256_storeu_ps(op + i, a);
        }
#elif ZV6_USE_NEON
        for (; i + 3 < HW; i += 4) {
            float32x4_t a = vdupq_n_f32(0.0f);
            for (int ic = 0; ic < Cin; ++ic) {
                a = vfmaq_n_f32(a, vld1q_f32(in + ic * HW + i), wk[ic]);
            }
            vst1q_f32(op + i, a);
        }
#endif
        for (; i < HW; ++i) {
            float a = 0.0f;
            for (int ic = 0; ic < Cin; ++ic) a += in[ic * HW + i] * wk[ic];
            op[i] = a;
        }
    }
}

/* 8-OC / 4-OC Register-Blocked Valid 3x3 Convolution with On-the-Fly Dequantization!
 * ZERO VMASKMOVPS (fast AVX2 8-wide + unmasked SSE 4-wide + 1..3 scalar tail)! */
static void zv6_conv3x3_valid(
    const float * restrict in, const Zv6TensorView *w, float * restrict out,
    int Cin, int Cout, int Sin
) {
    int Sout = Sin - 2;
    int S2_in = Sin * Sin;
    int S2_out = Sout * Sout;
    int oc_stride = Cin * 9;

    int oc = 0;
#if ZV6_USE_AVX2
    for (; oc + 7 < Cout; oc += 8) {
        float * restrict op0 = out + (oc + 0) * S2_out;
        float * restrict op1 = out + (oc + 1) * S2_out;
        float * restrict op2 = out + (oc + 2) * S2_out;
        float * restrict op3 = out + (oc + 3) * S2_out;
        float * restrict op4 = out + (oc + 4) * S2_out;
        float * restrict op5 = out + (oc + 5) * S2_out;
        float * restrict op6 = out + (oc + 6) * S2_out;
        float * restrict op7 = out + (oc + 7) * S2_out;

        for (int ic = 0; ic < Cin; ++ic) {
            float k[8][9];
            for (int j = 0; j < 8; ++j) {
                zv6_dequant_slice(w, (uint32_t)((oc + j) * oc_stride + ic * 9), 9u, k[j]);
            }
            const float * restrict ip = in + ic * S2_in;
            const int first = (ic == 0);

            #define ZV6_FMA8_TAP(xv, t) do { \
                a0 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k[0][t]), a0); \
                a1 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k[1][t]), a1); \
                a2 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k[2][t]), a2); \
                a3 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k[3][t]), a3); \
                a4 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k[4][t]), a4); \
                a5 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k[5][t]), a5); \
                a6 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k[6][t]), a6); \
                a7 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k[7][t]), a7); \
            } while (0)

            #define ZV6_SFMA8_TAP(xv, t) do { \
                s0 = _mm_fmadd_ps((xv), _mm_set1_ps(k[0][t]), s0); \
                s1 = _mm_fmadd_ps((xv), _mm_set1_ps(k[1][t]), s1); \
                s2 = _mm_fmadd_ps((xv), _mm_set1_ps(k[2][t]), s2); \
                s3 = _mm_fmadd_ps((xv), _mm_set1_ps(k[3][t]), s3); \
                s4 = _mm_fmadd_ps((xv), _mm_set1_ps(k[4][t]), s4); \
                s5 = _mm_fmadd_ps((xv), _mm_set1_ps(k[5][t]), s5); \
                s6 = _mm_fmadd_ps((xv), _mm_set1_ps(k[6][t]), s6); \
                s7 = _mm_fmadd_ps((xv), _mm_set1_ps(k[7][t]), s7); \
            } while (0)

            for (int r = 0; r < Sout; ++r) {
                const float * restrict r0 = ip + r * Sin;
                const float * restrict r1 = r0 + Sin;
                const float * restrict r2 = r1 + Sin;
                int roff = r * Sout;
                int c = 0;
                for (; c + 7 < Sout; c += 8) {
                    __m256 a0, a1, a2, a3, a4, a5, a6, a7;
                    if (first) {
                        a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = _mm256_setzero_ps();
                    } else {
                        a0 = _mm256_loadu_ps(op0 + roff + c); a1 = _mm256_loadu_ps(op1 + roff + c);
                        a2 = _mm256_loadu_ps(op2 + roff + c); a3 = _mm256_loadu_ps(op3 + roff + c);
                        a4 = _mm256_loadu_ps(op4 + roff + c); a5 = _mm256_loadu_ps(op5 + roff + c);
                        a6 = _mm256_loadu_ps(op6 + roff + c); a7 = _mm256_loadu_ps(op7 + roff + c);
                    }
                    ZV6_FMA8_TAP(_mm256_loadu_ps(r0 + c + 0), 0);
                    ZV6_FMA8_TAP(_mm256_loadu_ps(r0 + c + 1), 1);
                    ZV6_FMA8_TAP(_mm256_loadu_ps(r0 + c + 2), 2);
                    ZV6_FMA8_TAP(_mm256_loadu_ps(r1 + c + 0), 3);
                    ZV6_FMA8_TAP(_mm256_loadu_ps(r1 + c + 1), 4);
                    ZV6_FMA8_TAP(_mm256_loadu_ps(r1 + c + 2), 5);
                    ZV6_FMA8_TAP(_mm256_loadu_ps(r2 + c + 0), 6);
                    ZV6_FMA8_TAP(_mm256_loadu_ps(r2 + c + 1), 7);
                    ZV6_FMA8_TAP(_mm256_loadu_ps(r2 + c + 2), 8);
                    _mm256_storeu_ps(op0 + roff + c, a0); _mm256_storeu_ps(op1 + roff + c, a1);
                    _mm256_storeu_ps(op2 + roff + c, a2); _mm256_storeu_ps(op3 + roff + c, a3);
                    _mm256_storeu_ps(op4 + roff + c, a4); _mm256_storeu_ps(op5 + roff + c, a5);
                    _mm256_storeu_ps(op6 + roff + c, a6); _mm256_storeu_ps(op7 + roff + c, a7);
                }
                if (c + 3 < Sout) {
                    __m128 s0, s1, s2, s3, s4, s5, s6, s7;
                    if (first) {
                        s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = _mm_setzero_ps();
                    } else {
                        s0 = _mm_loadu_ps(op0 + roff + c); s1 = _mm_loadu_ps(op1 + roff + c);
                        s2 = _mm_loadu_ps(op2 + roff + c); s3 = _mm_loadu_ps(op3 + roff + c);
                        s4 = _mm_loadu_ps(op4 + roff + c); s5 = _mm_loadu_ps(op5 + roff + c);
                        s6 = _mm_loadu_ps(op6 + roff + c); s7 = _mm_loadu_ps(op7 + roff + c);
                    }
                    ZV6_SFMA8_TAP(_mm_loadu_ps(r0 + c + 0), 0);
                    ZV6_SFMA8_TAP(_mm_loadu_ps(r0 + c + 1), 1);
                    ZV6_SFMA8_TAP(_mm_loadu_ps(r0 + c + 2), 2);
                    ZV6_SFMA8_TAP(_mm_loadu_ps(r1 + c + 0), 3);
                    ZV6_SFMA8_TAP(_mm_loadu_ps(r1 + c + 1), 4);
                    ZV6_SFMA8_TAP(_mm_loadu_ps(r1 + c + 2), 5);
                    ZV6_SFMA8_TAP(_mm_loadu_ps(r2 + c + 0), 6);
                    ZV6_SFMA8_TAP(_mm_loadu_ps(r2 + c + 1), 7);
                    ZV6_SFMA8_TAP(_mm_loadu_ps(r2 + c + 2), 8);
                    _mm_storeu_ps(op0 + roff + c, s0); _mm_storeu_ps(op1 + roff + c, s1);
                    _mm_storeu_ps(op2 + roff + c, s2); _mm_storeu_ps(op3 + roff + c, s3);
                    _mm_storeu_ps(op4 + roff + c, s4); _mm_storeu_ps(op5 + roff + c, s5);
                    _mm_storeu_ps(op6 + roff + c, s6); _mm_storeu_ps(op7 + roff + c, s7);
                    c += 4;
                }
                if (c + 1 < Sout) {
                    __m128 s0, s1, s2, s3, s4, s5, s6, s7;
                    if (first) {
                        s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = _mm_setzero_ps();
                    } else {
                        s0 = zv6_load2(op0 + roff + c); s1 = zv6_load2(op1 + roff + c);
                        s2 = zv6_load2(op2 + roff + c); s3 = zv6_load2(op3 + roff + c);
                        s4 = zv6_load2(op4 + roff + c); s5 = zv6_load2(op5 + roff + c);
                        s6 = zv6_load2(op6 + roff + c); s7 = zv6_load2(op7 + roff + c);
                    }
                    ZV6_SFMA8_TAP(zv6_load2(r0 + c + 0), 0);
                    ZV6_SFMA8_TAP(zv6_load2(r0 + c + 1), 1);
                    ZV6_SFMA8_TAP(zv6_load2(r0 + c + 2), 2);
                    ZV6_SFMA8_TAP(zv6_load2(r1 + c + 0), 3);
                    ZV6_SFMA8_TAP(zv6_load2(r1 + c + 1), 4);
                    ZV6_SFMA8_TAP(zv6_load2(r1 + c + 2), 5);
                    ZV6_SFMA8_TAP(zv6_load2(r2 + c + 0), 6);
                    ZV6_SFMA8_TAP(zv6_load2(r2 + c + 1), 7);
                    ZV6_SFMA8_TAP(zv6_load2(r2 + c + 2), 8);
                    zv6_store2(op0 + roff + c, s0); zv6_store2(op1 + roff + c, s1);
                    zv6_store2(op2 + roff + c, s2); zv6_store2(op3 + roff + c, s3);
                    zv6_store2(op4 + roff + c, s4); zv6_store2(op5 + roff + c, s5);
                    zv6_store2(op6 + roff + c, s6); zv6_store2(op7 + roff + c, s7);
                    c += 2;
                }
                for (; c < Sout; ++c) {
                    float t0 = r0[c], t1 = r0[c+1], t2 = r0[c+2];
                    float t3 = r1[c], t4 = r1[c+1], t5 = r1[c+2];
                    float t6 = r2[c], t7 = r2[c+1], t8 = r2[c+2];
                    float v0 = k[0][0]*t0+k[0][1]*t1+k[0][2]*t2+k[0][3]*t3+k[0][4]*t4+k[0][5]*t5+k[0][6]*t6+k[0][7]*t7+k[0][8]*t8;
                    float v1 = k[1][0]*t0+k[1][1]*t1+k[1][2]*t2+k[1][3]*t3+k[1][4]*t4+k[1][5]*t5+k[1][6]*t6+k[1][7]*t7+k[1][8]*t8;
                    float v2 = k[2][0]*t0+k[2][1]*t1+k[2][2]*t2+k[2][3]*t3+k[2][4]*t4+k[2][5]*t5+k[2][6]*t6+k[2][7]*t7+k[2][8]*t8;
                    float v3 = k[3][0]*t0+k[3][1]*t1+k[3][2]*t2+k[3][3]*t3+k[3][4]*t4+k[3][5]*t5+k[3][6]*t6+k[3][7]*t7+k[3][8]*t8;
                    float v4 = k[4][0]*t0+k[4][1]*t1+k[4][2]*t2+k[4][3]*t3+k[4][4]*t4+k[4][5]*t5+k[4][6]*t6+k[4][7]*t7+k[4][8]*t8;
                    float v5 = k[5][0]*t0+k[5][1]*t1+k[5][2]*t2+k[5][3]*t3+k[5][4]*t4+k[5][5]*t5+k[5][6]*t6+k[5][7]*t7+k[5][8]*t8;
                    float v6 = k[6][0]*t0+k[6][1]*t1+k[6][2]*t2+k[6][3]*t3+k[6][4]*t4+k[6][5]*t5+k[6][6]*t6+k[6][7]*t7+k[6][8]*t8;
                    float v7 = k[7][0]*t0+k[7][1]*t1+k[7][2]*t2+k[7][3]*t3+k[7][4]*t4+k[7][5]*t5+k[7][6]*t6+k[7][7]*t7+k[7][8]*t8;
                    if (first) {
                        op0[roff+c]=v0; op1[roff+c]=v1; op2[roff+c]=v2; op3[roff+c]=v3;
                        op4[roff+c]=v4; op5[roff+c]=v5; op6[roff+c]=v6; op7[roff+c]=v7;
                    } else {
                        op0[roff+c]+=v0; op1[roff+c]+=v1; op2[roff+c]+=v2; op3[roff+c]+=v3;
                        op4[roff+c]+=v4; op5[roff+c]+=v5; op6[roff+c]+=v6; op7[roff+c]+=v7;
                    }
                }
            }
            #undef ZV6_FMA8_TAP
            #undef ZV6_SFMA8_TAP
        }
    }
#elif ZV6_USE_NEON
    for (; oc + 7 < Cout; oc += 8) {
        float * restrict op0 = out + (oc + 0) * S2_out;
        float * restrict op1 = out + (oc + 1) * S2_out;
        float * restrict op2 = out + (oc + 2) * S2_out;
        float * restrict op3 = out + (oc + 3) * S2_out;
        float * restrict op4 = out + (oc + 4) * S2_out;
        float * restrict op5 = out + (oc + 5) * S2_out;
        float * restrict op6 = out + (oc + 6) * S2_out;
        float * restrict op7 = out + (oc + 7) * S2_out;
        memset(op0, 0, sizeof(float) * (size_t)(8 * S2_out));

        for (int ic = 0; ic < Cin; ++ic) {
            float k[8][9];
            for (int j = 0; j < 8; ++j) {
                zv6_dequant_slice(w, (uint32_t)((oc + j) * oc_stride + ic * 9), 9u, k[j]);
            }
            const float * restrict ip = in + ic * S2_in;
            #define ZV6_NFMA8_TAP(xv, t) do { \
                a0 = vfmaq_n_f32(a0, (xv), k[0][t]); a1 = vfmaq_n_f32(a1, (xv), k[1][t]); \
                a2 = vfmaq_n_f32(a2, (xv), k[2][t]); a3 = vfmaq_n_f32(a3, (xv), k[3][t]); \
                a4 = vfmaq_n_f32(a4, (xv), k[4][t]); a5 = vfmaq_n_f32(a5, (xv), k[5][t]); \
                a6 = vfmaq_n_f32(a6, (xv), k[6][t]); a7 = vfmaq_n_f32(a7, (xv), k[7][t]); \
            } while (0)
            for (int r = 0; r < Sout; ++r) {
                const float * restrict r0 = ip + r * Sin;
                const float * restrict r1 = r0 + Sin;
                const float * restrict r2 = r1 + Sin;
                int roff = r * Sout;
                int c = 0;
                for (; c + 3 < Sout; c += 4) {
                    float32x4_t a0 = vld1q_f32(op0 + roff + c), a1 = vld1q_f32(op1 + roff + c);
                    float32x4_t a2 = vld1q_f32(op2 + roff + c), a3 = vld1q_f32(op3 + roff + c);
                    float32x4_t a4 = vld1q_f32(op4 + roff + c), a5 = vld1q_f32(op5 + roff + c);
                    float32x4_t a6 = vld1q_f32(op6 + roff + c), a7 = vld1q_f32(op7 + roff + c);
                    ZV6_NFMA8_TAP(vld1q_f32(r0 + c + 0), 0);
                    ZV6_NFMA8_TAP(vld1q_f32(r0 + c + 1), 1);
                    ZV6_NFMA8_TAP(vld1q_f32(r0 + c + 2), 2);
                    ZV6_NFMA8_TAP(vld1q_f32(r1 + c + 0), 3);
                    ZV6_NFMA8_TAP(vld1q_f32(r1 + c + 1), 4);
                    ZV6_NFMA8_TAP(vld1q_f32(r1 + c + 2), 5);
                    ZV6_NFMA8_TAP(vld1q_f32(r2 + c + 0), 6);
                    ZV6_NFMA8_TAP(vld1q_f32(r2 + c + 1), 7);
                    ZV6_NFMA8_TAP(vld1q_f32(r2 + c + 2), 8);
                    vst1q_f32(op0 + roff + c, a0); vst1q_f32(op1 + roff + c, a1);
                    vst1q_f32(op2 + roff + c, a2); vst1q_f32(op3 + roff + c, a3);
                    vst1q_f32(op4 + roff + c, a4); vst1q_f32(op5 + roff + c, a5);
                    vst1q_f32(op6 + roff + c, a6); vst1q_f32(op7 + roff + c, a7);
                }
                for (; c < Sout; ++c) {
                    float t0 = r0[c], t1 = r0[c+1], t2 = r0[c+2];
                    float t3 = r1[c], t4 = r1[c+1], t5 = r1[c+2];
                    float t6 = r2[c], t7 = r2[c+1], t8 = r2[c+2];
                    op0[roff+c] += k[0][0]*t0+k[0][1]*t1+k[0][2]*t2+k[0][3]*t3+k[0][4]*t4+k[0][5]*t5+k[0][6]*t6+k[0][7]*t7+k[0][8]*t8;
                    op1[roff+c] += k[1][0]*t0+k[1][1]*t1+k[1][2]*t2+k[1][3]*t3+k[1][4]*t4+k[1][5]*t5+k[1][6]*t6+k[1][7]*t7+k[1][8]*t8;
                    op2[roff+c] += k[2][0]*t0+k[2][1]*t1+k[2][2]*t2+k[2][3]*t3+k[2][4]*t4+k[2][5]*t5+k[2][6]*t6+k[2][7]*t7+k[2][8]*t8;
                    op3[roff+c] += k[3][0]*t0+k[3][1]*t1+k[3][2]*t2+k[3][3]*t3+k[3][4]*t4+k[3][5]*t5+k[3][6]*t6+k[3][7]*t7+k[3][8]*t8;
                    op4[roff+c] += k[4][0]*t0+k[4][1]*t1+k[4][2]*t2+k[4][3]*t3+k[4][4]*t4+k[4][5]*t5+k[4][6]*t6+k[4][7]*t7+k[4][8]*t8;
                    op5[roff+c] += k[5][0]*t0+k[5][1]*t1+k[5][2]*t2+k[5][3]*t3+k[5][4]*t4+k[5][5]*t5+k[5][6]*t6+k[5][7]*t7+k[5][8]*t8;
                    op6[roff+c] += k[6][0]*t0+k[6][1]*t1+k[6][2]*t2+k[6][3]*t3+k[6][4]*t4+k[6][5]*t5+k[6][6]*t6+k[6][7]*t7+k[6][8]*t8;
                    op7[roff+c] += k[7][0]*t0+k[7][1]*t1+k[7][2]*t2+k[7][3]*t3+k[7][4]*t4+k[7][5]*t5+k[7][6]*t6+k[7][7]*t7+k[7][8]*t8;
                }
            }
            #undef ZV6_NFMA8_TAP
        }
    }
#endif
    for (; oc + 3 < Cout; oc += 4) {
        float * restrict op0 = out + (oc + 0) * S2_out;
        float * restrict op1 = out + (oc + 1) * S2_out;
        float * restrict op2 = out + (oc + 2) * S2_out;
        float * restrict op3 = out + (oc + 3) * S2_out;
        memset(op0, 0, sizeof(float) * (size_t)(4 * S2_out));

        for (int ic = 0; ic < Cin; ++ic) {
            float k0[9], k1[9], k2[9], k3[9];
            zv6_dequant_slice(w, (uint32_t)((oc + 0) * oc_stride + ic * 9), 9u, k0);
            zv6_dequant_slice(w, (uint32_t)((oc + 1) * oc_stride + ic * 9), 9u, k1);
            zv6_dequant_slice(w, (uint32_t)((oc + 2) * oc_stride + ic * 9), 9u, k2);
            zv6_dequant_slice(w, (uint32_t)((oc + 3) * oc_stride + ic * 9), 9u, k3);

            const float * restrict ip = in + ic * S2_in;
            for (int r = 0; r < Sout; ++r) {
                const float * restrict r0 = ip + r * Sin;
                const float * restrict r1 = r0 + Sin;
                const float * restrict r2 = r1 + Sin;
                float * restrict o0 = op0 + r * Sout;
                float * restrict o1 = op1 + r * Sout;
                float * restrict o2 = op2 + r * Sout;
                float * restrict o3 = op3 + r * Sout;
                int c = 0;
#if ZV6_USE_AVX2
                #define ZV6_FMA4_TAP(xv, t) do { \
                    a0 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k0[t]), a0); \
                    a1 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k1[t]), a1); \
                    a2 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k2[t]), a2); \
                    a3 = _mm256_fmadd_ps((xv), _mm256_set1_ps(k3[t]), a3); \
                } while (0)
                for (; c + 7 < Sout; c += 8) {
                    __m256 a0 = _mm256_loadu_ps(o0 + c), a1 = _mm256_loadu_ps(o1 + c);
                    __m256 a2 = _mm256_loadu_ps(o2 + c), a3 = _mm256_loadu_ps(o3 + c);
                    ZV6_FMA4_TAP(_mm256_loadu_ps(r0 + c + 0), 0);
                    ZV6_FMA4_TAP(_mm256_loadu_ps(r0 + c + 1), 1);
                    ZV6_FMA4_TAP(_mm256_loadu_ps(r0 + c + 2), 2);
                    ZV6_FMA4_TAP(_mm256_loadu_ps(r1 + c + 0), 3);
                    ZV6_FMA4_TAP(_mm256_loadu_ps(r1 + c + 1), 4);
                    ZV6_FMA4_TAP(_mm256_loadu_ps(r1 + c + 2), 5);
                    ZV6_FMA4_TAP(_mm256_loadu_ps(r2 + c + 0), 6);
                    ZV6_FMA4_TAP(_mm256_loadu_ps(r2 + c + 1), 7);
                    ZV6_FMA4_TAP(_mm256_loadu_ps(r2 + c + 2), 8);
                    _mm256_storeu_ps(o0 + c, a0); _mm256_storeu_ps(o1 + c, a1);
                    _mm256_storeu_ps(o2 + c, a2); _mm256_storeu_ps(o3 + c, a3);
                }
                #undef ZV6_FMA4_TAP
                if (c + 3 < Sout) {
                    __m128 a0 = _mm_loadu_ps(o0 + c), a1 = _mm_loadu_ps(o1 + c);
                    __m128 a2 = _mm_loadu_ps(o2 + c), a3 = _mm_loadu_ps(o3 + c);
                    #define ZV6_SFMA4_TAP(xv, t) do { \
                        a0 = _mm_fmadd_ps((xv), _mm_set1_ps(k0[t]), a0); \
                        a1 = _mm_fmadd_ps((xv), _mm_set1_ps(k1[t]), a1); \
                        a2 = _mm_fmadd_ps((xv), _mm_set1_ps(k2[t]), a2); \
                        a3 = _mm_fmadd_ps((xv), _mm_set1_ps(k3[t]), a3); \
                    } while (0)
                    ZV6_SFMA4_TAP(_mm_loadu_ps(r0 + c + 0), 0);
                    ZV6_SFMA4_TAP(_mm_loadu_ps(r0 + c + 1), 1);
                    ZV6_SFMA4_TAP(_mm_loadu_ps(r0 + c + 2), 2);
                    ZV6_SFMA4_TAP(_mm_loadu_ps(r1 + c + 0), 3);
                    ZV6_SFMA4_TAP(_mm_loadu_ps(r1 + c + 1), 4);
                    ZV6_SFMA4_TAP(_mm_loadu_ps(r1 + c + 2), 5);
                    ZV6_SFMA4_TAP(_mm_loadu_ps(r2 + c + 0), 6);
                    ZV6_SFMA4_TAP(_mm_loadu_ps(r2 + c + 1), 7);
                    ZV6_SFMA4_TAP(_mm_loadu_ps(r2 + c + 2), 8);
                    #undef ZV6_SFMA4_TAP
                    _mm_storeu_ps(o0 + c, a0); _mm_storeu_ps(o1 + c, a1);
                    _mm_storeu_ps(o2 + c, a2); _mm_storeu_ps(o3 + c, a3);
                    c += 4;
                }
                if (c + 1 < Sout) {
                    __m128 a0 = zv6_load2(o0 + c), a1 = zv6_load2(o1 + c);
                    __m128 a2 = zv6_load2(o2 + c), a3 = zv6_load2(o3 + c);
                    #define ZV6_SFMA4B_TAP(xv, t) do { \
                        a0 = _mm_fmadd_ps((xv), _mm_set1_ps(k0[t]), a0); \
                        a1 = _mm_fmadd_ps((xv), _mm_set1_ps(k1[t]), a1); \
                        a2 = _mm_fmadd_ps((xv), _mm_set1_ps(k2[t]), a2); \
                        a3 = _mm_fmadd_ps((xv), _mm_set1_ps(k3[t]), a3); \
                    } while (0)
                    ZV6_SFMA4B_TAP(zv6_load2(r0 + c + 0), 0);
                    ZV6_SFMA4B_TAP(zv6_load2(r0 + c + 1), 1);
                    ZV6_SFMA4B_TAP(zv6_load2(r0 + c + 2), 2);
                    ZV6_SFMA4B_TAP(zv6_load2(r1 + c + 0), 3);
                    ZV6_SFMA4B_TAP(zv6_load2(r1 + c + 1), 4);
                    ZV6_SFMA4B_TAP(zv6_load2(r1 + c + 2), 5);
                    ZV6_SFMA4B_TAP(zv6_load2(r2 + c + 0), 6);
                    ZV6_SFMA4B_TAP(zv6_load2(r2 + c + 1), 7);
                    ZV6_SFMA4B_TAP(zv6_load2(r2 + c + 2), 8);
                    #undef ZV6_SFMA4B_TAP
                    zv6_store2(o0 + c, a0); zv6_store2(o1 + c, a1);
                    zv6_store2(o2 + c, a2); zv6_store2(o3 + c, a3);
                    c += 2;
                }
#elif ZV6_USE_NEON
                for (; c + 3 < Sout; c += 4) {
                    float32x4_t a0 = vld1q_f32(o0 + c), a1 = vld1q_f32(o1 + c);
                    float32x4_t a2 = vld1q_f32(o2 + c), a3 = vld1q_f32(o3 + c);
                    float32x4_t x0 = vld1q_f32(r0 + c), x1 = vld1q_f32(r0 + c + 1), x2 = vld1q_f32(r0 + c + 2);
                    a0 = vfmaq_n_f32(a0, x0, k0[0]); a1 = vfmaq_n_f32(a1, x0, k1[0]);
                    a2 = vfmaq_n_f32(a2, x0, k2[0]); a3 = vfmaq_n_f32(a3, x0, k3[0]);
                    a0 = vfmaq_n_f32(a0, x1, k0[1]); a1 = vfmaq_n_f32(a1, x1, k1[1]);
                    a2 = vfmaq_n_f32(a2, x1, k2[1]); a3 = vfmaq_n_f32(a3, x1, k3[1]);
                    a0 = vfmaq_n_f32(a0, x2, k0[2]); a1 = vfmaq_n_f32(a1, x2, k1[2]);
                    a2 = vfmaq_n_f32(a2, x2, k2[2]); a3 = vfmaq_n_f32(a3, x2, k3[2]);
                    x0 = vld1q_f32(r1 + c); x1 = vld1q_f32(r1 + c + 1); x2 = vld1q_f32(r1 + c + 2);
                    a0 = vfmaq_n_f32(a0, x0, k0[3]); a1 = vfmaq_n_f32(a1, x0, k1[3]);
                    a2 = vfmaq_n_f32(a2, x0, k2[3]); a3 = vfmaq_n_f32(a3, x0, k3[3]);
                    a0 = vfmaq_n_f32(a0, x1, k0[4]); a1 = vfmaq_n_f32(a1, x1, k1[4]);
                    a2 = vfmaq_n_f32(a2, x1, k2[4]); a3 = vfmaq_n_f32(a3, x1, k3[4]);
                    a0 = vfmaq_n_f32(a0, x2, k0[5]); a1 = vfmaq_n_f32(a1, x2, k1[5]);
                    a2 = vfmaq_n_f32(a2, x2, k2[5]); a3 = vfmaq_n_f32(a3, x2, k3[5]);
                    x0 = vld1q_f32(r2 + c); x1 = vld1q_f32(r2 + c + 1); x2 = vld1q_f32(r2 + c + 2);
                    a0 = vfmaq_n_f32(a0, x0, k0[6]); a1 = vfmaq_n_f32(a1, x0, k1[6]);
                    a2 = vfmaq_n_f32(a2, x0, k2[6]); a3 = vfmaq_n_f32(a3, x0, k3[6]);
                    a0 = vfmaq_n_f32(a0, x1, k0[7]); a1 = vfmaq_n_f32(a1, x1, k1[7]);
                    a2 = vfmaq_n_f32(a2, x1, k2[7]); a3 = vfmaq_n_f32(a3, x1, k3[7]);
                    a0 = vfmaq_n_f32(a0, x2, k0[8]); a1 = vfmaq_n_f32(a1, x2, k1[8]);
                    a2 = vfmaq_n_f32(a2, x2, k2[8]); a3 = vfmaq_n_f32(a3, x2, k3[8]);
                    vst1q_f32(o0 + c, a0); vst1q_f32(o1 + c, a1);
                    vst1q_f32(o2 + c, a2); vst1q_f32(o3 + c, a3);
                }
#endif
                for (; c < Sout; ++c) {
                    float t0 = r0[c], t1 = r0[c + 1], t2 = r0[c + 2];
                    float t3 = r1[c], t4 = r1[c + 1], t5 = r1[c + 2];
                    float t6 = r2[c], t7 = r2[c + 1], t8 = r2[c + 2];
                    o0[c] += k0[0]*t0 + k0[1]*t1 + k0[2]*t2 + k0[3]*t3 + k0[4]*t4 + k0[5]*t5 + k0[6]*t6 + k0[7]*t7 + k0[8]*t8;
                    o1[c] += k1[0]*t0 + k1[1]*t1 + k1[2]*t2 + k1[3]*t3 + k1[4]*t4 + k1[5]*t5 + k1[6]*t6 + k1[7]*t7 + k1[8]*t8;
                    o2[c] += k2[0]*t0 + k2[1]*t1 + k2[2]*t2 + k2[3]*t3 + k2[4]*t4 + k2[5]*t5 + k2[6]*t6 + k2[7]*t7 + k2[8]*t8;
                    o3[c] += k3[0]*t0 + k3[1]*t1 + k3[2]*t2 + k3[3]*t3 + k3[4]*t4 + k3[5]*t5 + k3[6]*t6 + k3[7]*t7 + k3[8]*t8;
                }
            }
        }
    }
    for (; oc < Cout; ++oc) {
        float * restrict op = out + oc * S2_out;
        memset(op, 0, sizeof(float) * (size_t)S2_out);
        for (int ic = 0; ic < Cin; ++ic) {
            float k[9];
            zv6_dequant_slice(w, (uint32_t)(oc * oc_stride + ic * 9), 9u, k);
            const float * restrict ip = in + ic * S2_in;
            for (int r = 0; r < Sout; ++r) {
                const float * restrict r0 = ip + r * Sin;
                const float * restrict r1 = r0 + Sin;
                const float * restrict r2 = r1 + Sin;
                float * restrict orow = op + r * Sout;
                int c = 0;
#if ZV6_USE_AVX2
                for (; c + 7 < Sout; c += 8) {
                    __m256 a = _mm256_loadu_ps(orow + c);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c),     _mm256_set1_ps(k[0]), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c + 1), _mm256_set1_ps(k[1]), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c + 2), _mm256_set1_ps(k[2]), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c),     _mm256_set1_ps(k[3]), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c + 1), _mm256_set1_ps(k[4]), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c + 2), _mm256_set1_ps(k[5]), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c),     _mm256_set1_ps(k[6]), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c + 1), _mm256_set1_ps(k[7]), a);
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c + 2), _mm256_set1_ps(k[8]), a);
                    _mm256_storeu_ps(orow + c, a);
                }
                if (c + 3 < Sout) {
                    __m128 a = _mm_loadu_ps(orow + c);
                    a = _mm_fmadd_ps(_mm_loadu_ps(r0 + c),     _mm_set1_ps(k[0]), a);
                    a = _mm_fmadd_ps(_mm_loadu_ps(r0 + c + 1), _mm_set1_ps(k[1]), a);
                    a = _mm_fmadd_ps(_mm_loadu_ps(r0 + c + 2), _mm_set1_ps(k[2]), a);
                    a = _mm_fmadd_ps(_mm_loadu_ps(r1 + c),     _mm_set1_ps(k[3]), a);
                    a = _mm_fmadd_ps(_mm_loadu_ps(r1 + c + 1), _mm_set1_ps(k[4]), a);
                    a = _mm_fmadd_ps(_mm_loadu_ps(r1 + c + 2), _mm_set1_ps(k[5]), a);
                    a = _mm_fmadd_ps(_mm_loadu_ps(r2 + c),     _mm_set1_ps(k[6]), a);
                    a = _mm_fmadd_ps(_mm_loadu_ps(r2 + c + 1), _mm_set1_ps(k[7]), a);
                    a = _mm_fmadd_ps(_mm_loadu_ps(r2 + c + 2), _mm_set1_ps(k[8]), a);
                    _mm_storeu_ps(orow + c, a);
                    c += 4;
                }
#elif ZV6_USE_NEON
                for (; c + 3 < Sout; c += 4) {
                    float32x4_t a = vld1q_f32(orow + c);
                    a = vfmaq_n_f32(a, vld1q_f32(r0 + c),     k[0]);
                    a = vfmaq_n_f32(a, vld1q_f32(r0 + c + 1), k[1]);
                    a = vfmaq_n_f32(a, vld1q_f32(r0 + c + 2), k[2]);
                    a = vfmaq_n_f32(a, vld1q_f32(r1 + c),     k[3]);
                    a = vfmaq_n_f32(a, vld1q_f32(r1 + c + 1), k[4]);
                    a = vfmaq_n_f32(a, vld1q_f32(r1 + c + 2), k[5]);
                    a = vfmaq_n_f32(a, vld1q_f32(r2 + c),     k[6]);
                    a = vfmaq_n_f32(a, vld1q_f32(r2 + c + 1), k[7]);
                    a = vfmaq_n_f32(a, vld1q_f32(r2 + c + 2), k[8]);
                    vst1q_f32(orow + c, a);
                }
#endif
                for (; c < Sout; ++c) {
                    orow[c] +=
                        k[0]*r0[c] + k[1]*r0[c+1] + k[2]*r0[c+2] +
                        k[3]*r1[c] + k[4]*r1[c+1] + k[5]*r1[c+2] +
                        k[6]*r2[c] + k[7]*r2[c+1] + k[8]*r2[c+2];
                }
            }
        }
    }
}

/* Depthwise Valid 3x3 Convolution (groups = C) with On-the-Fly Dequantization (ZERO VMASKMOVPS!) */
static void zv6_conv3x3_dw_valid(
    const float * restrict in, const Zv6TensorView *w, float * restrict out,
    int C, int Sin
) {
    int Sout = Sin - 2;
    int S2_in = Sin * Sin;
    int S2_out = Sout * Sout;
    for (int ch = 0; ch < C; ++ch) {
        float k[9];
        zv6_dequant_slice(w, (uint32_t)(ch * 9), 9u, k);
        const float * restrict ip = in + ch * S2_in;
        float * restrict op = out + ch * S2_out;
        for (int r = 0; r < Sout; ++r) {
            const float * restrict r0 = ip + r * Sin;
            const float * restrict r1 = r0 + Sin;
            const float * restrict r2 = r1 + Sin;
            float * restrict orow = op + r * Sout;
            int c = 0;
#if ZV6_USE_AVX2
            for (; c + 7 < Sout; c += 8) {
                __m256 a = _mm256_mul_ps(_mm256_loadu_ps(r0 + c), _mm256_set1_ps(k[0]));
                a = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c + 1), _mm256_set1_ps(k[1]), a);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c + 2), _mm256_set1_ps(k[2]), a);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c),     _mm256_set1_ps(k[3]), a);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c + 1), _mm256_set1_ps(k[4]), a);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c + 2), _mm256_set1_ps(k[5]), a);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c),     _mm256_set1_ps(k[6]), a);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c + 1), _mm256_set1_ps(k[7]), a);
                a = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c + 2), _mm256_set1_ps(k[8]), a);
                _mm256_storeu_ps(orow + c, a);
            }
            if (c + 3 < Sout) {
                __m128 a = _mm_mul_ps(_mm_loadu_ps(r0 + c), _mm_set1_ps(k[0]));
                a = _mm_fmadd_ps(_mm_loadu_ps(r0 + c + 1), _mm_set1_ps(k[1]), a);
                a = _mm_fmadd_ps(_mm_loadu_ps(r0 + c + 2), _mm_set1_ps(k[2]), a);
                a = _mm_fmadd_ps(_mm_loadu_ps(r1 + c),     _mm_set1_ps(k[3]), a);
                a = _mm_fmadd_ps(_mm_loadu_ps(r1 + c + 1), _mm_set1_ps(k[4]), a);
                a = _mm_fmadd_ps(_mm_loadu_ps(r1 + c + 2), _mm_set1_ps(k[5]), a);
                a = _mm_fmadd_ps(_mm_loadu_ps(r2 + c),     _mm_set1_ps(k[6]), a);
                a = _mm_fmadd_ps(_mm_loadu_ps(r2 + c + 1), _mm_set1_ps(k[7]), a);
                a = _mm_fmadd_ps(_mm_loadu_ps(r2 + c + 2), _mm_set1_ps(k[8]), a);
                _mm_storeu_ps(orow + c, a);
                c += 4;
            }
            if (c + 1 < Sout) {
                __m128 a = _mm_mul_ps(zv6_load2(r0 + c), _mm_set1_ps(k[0]));
                a = _mm_fmadd_ps(zv6_load2(r0 + c + 1), _mm_set1_ps(k[1]), a);
                a = _mm_fmadd_ps(zv6_load2(r0 + c + 2), _mm_set1_ps(k[2]), a);
                a = _mm_fmadd_ps(zv6_load2(r1 + c),     _mm_set1_ps(k[3]), a);
                a = _mm_fmadd_ps(zv6_load2(r1 + c + 1), _mm_set1_ps(k[4]), a);
                a = _mm_fmadd_ps(zv6_load2(r1 + c + 2), _mm_set1_ps(k[5]), a);
                a = _mm_fmadd_ps(zv6_load2(r2 + c),     _mm_set1_ps(k[6]), a);
                a = _mm_fmadd_ps(zv6_load2(r2 + c + 1), _mm_set1_ps(k[7]), a);
                a = _mm_fmadd_ps(zv6_load2(r2 + c + 2), _mm_set1_ps(k[8]), a);
                zv6_store2(orow + c, a);
                c += 2;
            }
#elif ZV6_USE_NEON
            for (; c + 3 < Sout; c += 4) {
                float32x4_t a = vmulq_n_f32(vld1q_f32(r0 + c), k[0]);
                a = vfmaq_n_f32(a, vld1q_f32(r0 + c + 1), k[1]);
                a = vfmaq_n_f32(a, vld1q_f32(r0 + c + 2), k[2]);
                a = vfmaq_n_f32(a, vld1q_f32(r1 + c),     k[3]);
                a = vfmaq_n_f32(a, vld1q_f32(r1 + c + 1), k[4]);
                a = vfmaq_n_f32(a, vld1q_f32(r1 + c + 2), k[5]);
                a = vfmaq_n_f32(a, vld1q_f32(r2 + c),     k[6]);
                a = vfmaq_n_f32(a, vld1q_f32(r2 + c + 1), k[7]);
                a = vfmaq_n_f32(a, vld1q_f32(r2 + c + 2), k[8]);
                vst1q_f32(orow + c, a);
            }
#endif
            for (; c < Sout; ++c) {
                orow[c] =
                    k[0]*r0[c] + k[1]*r0[c+1] + k[2]*r0[c+2] +
                    k[3]*r1[c] + k[4]*r1[c+1] + k[5]*r1[c+2] +
                    k[6]*r2[c] + k[7]*r2[c+1] + k[8]*r2[c+2];
            }
        }
    }
}

/* General strided 2D convolution with fast 4-OC SIMD K=4 specialization (HVC head1 & head2!) */
static void zv6_conv_kxk_strided(
    const float * restrict in, const Zv6TensorView *w, float * restrict out,
    int Cin, int Cout, int Sin, int K, int stride, int groups
) {
    int Sout = (Sin - K) / stride + 1;
    int S2_in = Sin * Sin;
    int S2_out = Sout * Sout;
    int K2 = K * K;
    int cin_g = Cin / groups;
    int cout_g = Cout / groups;

    if (K == 1 && stride == 1 && groups == 1) {
        zv6_conv1x1(in, w, out, Cin, Cout, S2_in);
        return;
    }

#if ZV6_USE_AVX2 || ZV6_USE_NEON
    int oc_start = 0;
    if (K == 4 && groups == 1) {
        int oc = 0;
        for (; oc + 3 < Cout; oc += 4) {
            float * restrict op0 = out + (oc + 0) * S2_out;
            float * restrict op1 = out + (oc + 1) * S2_out;
            float * restrict op2 = out + (oc + 2) * S2_out;
            float * restrict op3 = out + (oc + 3) * S2_out;
            memset(op0, 0, sizeof(float) * (size_t)(4 * S2_out));
            for (int ic = 0; ic < Cin; ++ic) {
                float k0[16], k1[16], k2[16], k3[16];
                zv6_dequant_slice(w, (uint32_t)(((oc + 0) * Cin + ic) * 16), 16u, k0);
                zv6_dequant_slice(w, (uint32_t)(((oc + 1) * Cin + ic) * 16), 16u, k1);
                zv6_dequant_slice(w, (uint32_t)(((oc + 2) * Cin + ic) * 16), 16u, k2);
                zv6_dequant_slice(w, (uint32_t)(((oc + 3) * Cin + ic) * 16), 16u, k3);
                const float * restrict ip = in + ic * S2_in;
#if ZV6_USE_AVX2
                __m128 w00 = _mm_loadu_ps(k0 + 0), w01 = _mm_loadu_ps(k0 + 4), w02 = _mm_loadu_ps(k0 + 8), w03 = _mm_loadu_ps(k0 + 12);
                __m128 w10 = _mm_loadu_ps(k1 + 0), w11 = _mm_loadu_ps(k1 + 4), w12 = _mm_loadu_ps(k1 + 8), w13 = _mm_loadu_ps(k1 + 12);
                __m128 w20 = _mm_loadu_ps(k2 + 0), w21 = _mm_loadu_ps(k2 + 4), w22 = _mm_loadu_ps(k2 + 8), w23 = _mm_loadu_ps(k2 + 12);
                __m128 w30 = _mm_loadu_ps(k3 + 0), w31 = _mm_loadu_ps(k3 + 4), w32 = _mm_loadu_ps(k3 + 8), w33 = _mm_loadu_ps(k3 + 12);
                for (int r = 0; r < Sout; ++r) {
                    const float *base = ip + (r * stride) * Sin;
                    int roff = r * Sout;
                    for (int c = 0; c < Sout; ++c) {
                        const float *p = base + c * stride;
                        __m128 x0 = _mm_loadu_ps(p);
                        __m128 x1 = _mm_loadu_ps(p + Sin);
                        __m128 x2 = _mm_loadu_ps(p + 2 * Sin);
                        __m128 x3 = _mm_loadu_ps(p + 3 * Sin);
                        __m128 s0 = _mm_fmadd_ps(x3, w03, _mm_fmadd_ps(x2, w02, _mm_fmadd_ps(x1, w01, _mm_mul_ps(x0, w00))));
                        __m128 s1 = _mm_fmadd_ps(x3, w13, _mm_fmadd_ps(x2, w12, _mm_fmadd_ps(x1, w11, _mm_mul_ps(x0, w10))));
                        __m128 s2 = _mm_fmadd_ps(x3, w23, _mm_fmadd_ps(x2, w22, _mm_fmadd_ps(x1, w21, _mm_mul_ps(x0, w20))));
                        __m128 s3 = _mm_fmadd_ps(x3, w33, _mm_fmadd_ps(x2, w32, _mm_fmadd_ps(x1, w31, _mm_mul_ps(x0, w30))));
                        /* Horizontal sum 4x4 via transpose */
                        _MM_TRANSPOSE4_PS(s0, s1, s2, s3);
                        __m128 sum4 = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
                        float tmp[4]; _mm_storeu_ps(tmp, sum4);
                        op0[roff + c] += tmp[0]; op1[roff + c] += tmp[1];
                        op2[roff + c] += tmp[2]; op3[roff + c] += tmp[3];
                    }
                }
#else
                float32x4_t w00 = vld1q_f32(k0 + 0), w01 = vld1q_f32(k0 + 4), w02 = vld1q_f32(k0 + 8), w03 = vld1q_f32(k0 + 12);
                float32x4_t w10 = vld1q_f32(k1 + 0), w11 = vld1q_f32(k1 + 4), w12 = vld1q_f32(k1 + 8), w13 = vld1q_f32(k1 + 12);
                float32x4_t w20 = vld1q_f32(k2 + 0), w21 = vld1q_f32(k2 + 4), w22 = vld1q_f32(k2 + 8), w23 = vld1q_f32(k2 + 12);
                float32x4_t w30 = vld1q_f32(k3 + 0), w31 = vld1q_f32(k3 + 4), w32 = vld1q_f32(k3 + 8), w33 = vld1q_f32(k3 + 12);
                for (int r = 0; r < Sout; ++r) {
                    const float *base = ip + (r * stride) * Sin;
                    int roff = r * Sout;
                    for (int c = 0; c < Sout; ++c) {
                        const float *p = base + c * stride;
                        float32x4_t x0 = vld1q_f32(p);
                        float32x4_t x1 = vld1q_f32(p + Sin);
                        float32x4_t x2 = vld1q_f32(p + 2 * Sin);
                        float32x4_t x3 = vld1q_f32(p + 3 * Sin);
                        float32x4_t s0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x0, w00), x1, w01), x2, w02), x3, w03);
                        float32x4_t s1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x0, w10), x1, w11), x2, w12), x3, w13);
                        float32x4_t s2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x0, w20), x1, w21), x2, w22), x3, w23);
                        float32x4_t s3 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(x0, w30), x1, w31), x2, w32), x3, w33);
                        op0[roff + c] += vaddvq_f32(s0); op1[roff + c] += vaddvq_f32(s1);
                        op2[roff + c] += vaddvq_f32(s2); op3[roff + c] += vaddvq_f32(s3);
                    }
                }
#endif
            }
        }
        oc_start = oc;
        if (oc == Cout) return;
    }
#else
    int oc_start = 0;
#endif

    for (int oc = oc_start; oc < Cout; ++oc) {
        int g = oc / cout_g;
        int ic_start = g * cin_g;
        float * restrict op = out + oc * S2_out;
        memset(op, 0, sizeof(float) * (size_t)S2_out);
        for (int lic = 0; lic < cin_g; ++lic) {
            float kv[64]; /* K <= 8 -> K2 <= 64 */
            zv6_dequant_slice(w, (uint32_t)((oc * cin_g + lic) * K2), (uint32_t)K2, kv);
            const float * restrict ip = in + (ic_start + lic) * S2_in;
            for (int r = 0; r < Sout; ++r) {
                int ir0 = r * stride;
                for (int c = 0; c < Sout; ++c) {
                    int ic0 = c * stride;
                    float acc = 0.0f;
                    for (int kr = 0; kr < K; ++kr) {
                        const float *irow = ip + (ir0 + kr) * Sin + ic0;
                        const float *krow = kv + kr * K;
                        for (int kc = 0; kc < K; ++kc) acc += irow[kc] * krow[kc];
                    }
                    op[r * Sout + c] += acc;
                }
            }
        }
    }
}

static void zv6_mixedpool2x2(const float * restrict in, float * restrict out, int C, int Sin) {
    int Sout = Sin / 2;
    for (int c = 0; c < C; ++c) {
        const float *ic = in + c * Sin * Sin;
        float *oc = out + c * Sout * Sout;
        for (int r = 0; r < Sout; ++r) {
            const float *r0 = ic + (2 * r) * Sin;
            const float *r1 = r0 + Sin;
            for (int col = 0; col < Sout; ++col) {
                int c2 = 2 * col;
                float v00 = r0[c2], v01 = r0[c2 + 1];
                float v10 = r1[c2], v11 = r1[c2 + 1];
                float a = v00 > v01 ? v00 : v01;
                float b = v10 > v11 ? v10 : v11;
                float mx = a > b ? a : b;
                float av = 0.25f * (v00 + v01 + v10 + v11);
                oc[r * Sout + col] = 0.5f * (mx + av);
            }
        }
    }
}

static void zv6_linear_add(
    const float * restrict x, const Zv6TensorView *w, const Zv6TensorView *b,
    float * restrict y, int in_f, int out_f, int accumulate
) {
    float bv[128];
    zv6_dequant_slice(b, 0u, (uint32_t)out_f, bv);
    float wrow[256];
    for (int o = 0; o < out_f; ++o) {
        zv6_dequant_slice(w, (uint32_t)(o * in_f), (uint32_t)in_f, wrow);
        float acc = bv[o];
        int i = 0;
#if ZV6_USE_AVX2
        __m256 va = _mm256_setzero_ps();
        for (; i + 7 < in_f; i += 8) {
            va = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(wrow + i), va);
        }
        acc += zv6_hsum8(va);
#elif ZV6_USE_NEON
        float32x4_t va = vdupq_n_f32(0.0f);
        for (; i + 3 < in_f; i += 4) {
            va = vfmaq_f32(va, vld1q_f32(x + i), vld1q_f32(wrow + i));
        }
        acc += vaddvq_f32(va);
#endif
        for (; i < in_f; ++i) acc += x[i] * wrow[i];
        y[o] = accumulate ? (y[o] + acc) : acc;
    }
}

static int zv6_gn_groups_auto(int c) {
    if (c % 8 == 0 && c / 8 >= 2) return 8;
    if (c % 4 == 0 && c / 4 >= 2) return 4;
    if (c % 2 == 0 && c / 2 >= 2) return 2;
    return 1;
}

/* =========================================================================
 * Tier-1 Forward Pass (Supports ZV6_T1_ZFV3 and ZV6_T1_DWSEP)
 * ========================================================================= */

static void zv6_infer_tier1(
    const Zv6Engine *eng, const float *raw_img, float out_logits[10]
) {
    const Zv6Tier1Cfg *cfg = &eng->t1_cfg;
    const Zv6TensorView *T = eng->tensors + cfg->first_tensor;
    int ti = 0;

    int in_ch = (cfg->field_mode == 2) ? N_CH_V4 : ((cfg->field_mode == 1) ? 17 : N_CH_V3);
    int n_inv = (cfg->field_mode == 2) ? N_INV_V4 : N_INV_V3;
    int use_dial = (eng->hdr.flags & ZV6_FLAG_DIAL_HOMOLOGY) ? 1 : 0;

    float fields[N_CH_V4 * NPIX];
    float inv[N_INV_V4];
    zv6_extract_fields_core(
        raw_img, cfg->deskew_strength, (int)cfg->canon_mode, (int)cfg->field_mode,
        use_dial, 0, NULL, fields, inv
    );

    int c0 = (int)cfg->c0, c1 = (int)cfg->c1, c2 = (int)cfg->c2,
        c3 = (int)cfg->c3, c4 = (int)cfg->c4;
    int g0 = (int)cfg->g0, g1 = (int)cfg->g1, g2 = (int)cfg->g2,
        g3 = (int)cfg->g3, g4 = (int)cfg->g4;

    /* Stem 1x1: [in_ch, 28, 28] -> [c0, 28, 28] */
    float h0[MAX_T1_CH * 28 * 28];
    zv6_conv1x1(fields, &T[ti], h0, in_ch, c0, 784); ti += 1;
    zv6_norm_silu(h0, c0, 784, g0, &T[ti], &T[ti + 1]); ti += 2;

    float h1[MAX_T1_CH * 26 * 26];
    float h2[MAX_T1_CH * 24 * 24];

    if (cfg->arch == ZV6_T1_ZFV3) {
        /* Dense 3x3 valid: 28->26, 26->24 */
        zv6_conv3x3_valid(h0, &T[ti], h1, c0, c1, 28); ti += 1;
        zv6_norm_silu(h1, c1, 676, g1, &T[ti], &T[ti + 1]); ti += 2;

        zv6_conv3x3_valid(h1, &T[ti], h2, c1, c2, 26); ti += 1;
        zv6_norm_silu(h2, c2, 576, g2, &T[ti], &T[ti + 1]); ti += 2;
    } else {
        /* ZV6_T1_DWSEP: Ultra-fast Depthwise-Separable 3x3 DW + 1x1 PW at full 28x28 res! */
        float dw_tmp[MAX_T1_CH * 26 * 26];
        zv6_conv3x3_dw_valid(h0, &T[ti], dw_tmp, c0, 28); ti += 1;
        if (cfg->dw_mode == 1) {
            zv6_norm_silu(dw_tmp, c0, 676, g0, &T[ti], &T[ti + 1]); ti += 2;
        }
        zv6_conv1x1(dw_tmp, &T[ti], h1, c0, c1, 676); ti += 1;
        zv6_norm_silu(h1, c1, 676, g1, &T[ti], &T[ti + 1]); ti += 2;

        zv6_conv3x3_dw_valid(h1, &T[ti], dw_tmp, c1, 26); ti += 1;
        if (cfg->dw_mode == 1) {
            zv6_norm_silu(dw_tmp, c1, 576, g1, &T[ti], &T[ti + 1]); ti += 2;
        }
        zv6_conv1x1(dw_tmp, &T[ti], h2, c1, c2, 576); ti += 1;
        zv6_norm_silu(h2, c2, 576, g2, &T[ti], &T[ti + 1]); ti += 2;
    }

    /* MixedPool(24->12) + CoordConv12 -> [c2+2, 12, 12] */
    float in3[(MAX_T1_CH + 2) * 144];
    zv6_mixedpool2x2(h2, in3, c2, 24);
    for (int r = 0; r < 12; ++r) {
        float gy = -1.0f + 2.0f * (float)r / 11.0f;
        for (int c = 0; c < 12; ++c) {
            float gx = -1.0f + 2.0f * (float)c / 11.0f;
            in3[c2 * 144 + r * 12 + c] = gx;
            in3[(c2 + 1) * 144 + r * 12 + c] = gy;
        }
    }

    /* Stage 2: Dense 3x3 valid (12->10->8) */
    float h3[MAX_T1_CH * 100];
    zv6_conv3x3_valid(in3, &T[ti], h3, c2 + 2, c3, 12); ti += 1;
    zv6_norm_silu(h3, c3, 100, g3, &T[ti], &T[ti + 1]); ti += 2;

    float h4_8[MAX_T1_CH * 64];
    zv6_conv3x3_valid(h3, &T[ti], h4_8, c3, c4, 10); ti += 1;
    zv6_norm_silu(h4_8, c4, 64, g4, &T[ti], &T[ti + 1]); ti += 2;

    /* Optional Topology-Conditioned FiLM Modulation from white-box invariants */
    if (cfg->has_film) {
        float fh[MAX_T1_CH], gb[MAX_T1_CH * 2];
        zv6_linear_add(inv, &T[ti], &T[ti + 1], fh, n_inv, c4, 0); ti += 2;
        for (int i = 0; i < c4; ++i) fh[i] = zv6_fast_siluf(fh[i]);
        zv6_linear_add(fh, &T[ti], &T[ti + 1], gb, c4, 2 * c4, 0); ti += 2;
        for (int c = 0; c < c4; ++c) {
            float sc = 1.0f + 0.5f * zv6_fast_tanhf(gb[c]);
            float bi = 0.5f * gb[c4 + c];
            float *hc = h4_8 + c * 64;
            for (int i = 0; i < 64; ++i) hc[i] = hc[i] * sc + bi;
        }
    }

    /* MixedPool(8->4) -> [c4, 4, 4] */
    float h4_4[MAX_T1_CH * 16];
    zv6_mixedpool2x2(h4_8, h4_4, c4, 8);

    /* Spatial HVC Head: Conv4x4(c4 -> c4*k_cap, groups=c4) + LayerNorm + SiLU */
    int k_cap = (int)cfg->k_cap;
    int n_cap = c4 * k_cap;
    float cap[MAX_T1_CH * 4], cap_b[MAX_T1_CH * 4];
    zv6_dequant_slice(&T[ti + 1], 0u, (uint32_t)n_cap, cap_b);
    for (int oc = 0; oc < n_cap; ++oc) {
        int ic = oc / k_cap;
        const float *ip = h4_4 + ic * 16;
        float kv[16];
        zv6_dequant_slice(&T[ti], (uint32_t)(oc * 16), 16u, kv);
        float acc = cap_b[oc];
        for (int i = 0; i < 16; ++i) acc += kv[i] * ip[i];
        cap[oc] = acc;
    }
    ti += 2;

    float ln_w[MAX_T1_CH * 4], ln_b[MAX_T1_CH * 4];
    zv6_dequant_slice(&T[ti],     0u, (uint32_t)n_cap, ln_w);
    zv6_dequant_slice(&T[ti + 1], 0u, (uint32_t)n_cap, ln_b);
    ti += 2;

    float mean = 0.0f;
    for (int i = 0; i < n_cap; ++i) mean += cap[i];
    mean /= (float)n_cap;
    float var = 0.0f;
    for (int i = 0; i < n_cap; ++i) { float d = cap[i] - mean; var += d * d; }
    float inv_std = 1.0f / sqrtf(var / (float)n_cap + 1e-5f);

    float feat[MAX_T1_CH * 5 + N_INV_V4];
    for (int i = 0; i < n_cap; ++i) {
        float v = (cap[i] - mean) * inv_std * ln_w[i] + ln_b[i];
        feat[i] = zv6_fast_siluf(v);
    }
    for (int c = 0; c < c4; ++c) {
        const float *hc = h4_8 + c * 64;
        float mx = hc[0];
        for (int i = 1; i < 64; ++i) if (hc[i] > mx) mx = hc[i];
        feat[n_cap + c] = mx;
    }
    for (int i = 0; i < n_inv; ++i) feat[n_cap + c4 + i] = inv[i];

    zv6_linear_add(feat, &T[ti], &T[ti + 1], out_logits, n_cap + c4 + n_inv, 10, 0);
}

/* =========================================================================
 * Stage-2/3 Zero-Pool ZebraHVC Forward Pass (Pure C99, Zero PyTorch!)
 * ========================================================================= */

static void zv6_run_spatial_hvc_head(
    const float * restrict x, int in_ch, int in_size,
    int cap_dim, int proj_k, int proj_s, int use_bn, int has_inv, const float *inv,
    const Zv6TensorView *T, int *ti_io, float out_logits[10]
) {
    int ti = *ti_io;
    int nc = 10 * cap_dim;
    int out_size = (in_size - proj_k) / proj_s + 1;
    int os2 = out_size * out_size;

    float h[MAX_HVC_CAP * 64]; /* max 80 * 64 = 5120 floats */
    zv6_conv_kxk_strided(x, &T[ti], h, in_ch, nc, in_size, proj_k, proj_s, 1); ti += 1;
    zv6_norm_silu(h, nc, os2, use_bn ? 0 : 10, &T[ti], &T[ti + 1]); ti += 2;

    /* Depthwise k=out_size HVC templates (groups = 10*cap_dim) -> [10, cap_dim] */
    float hvc_b[MAX_HVC_CAP];
    zv6_dequant_slice(&T[ti + 1], 0u, (uint32_t)nc, hvc_b);
    float v[MAX_HVC_CAP];
    for (int oc = 0; oc < nc; ++oc) {
        float kv[64];
        zv6_dequant_slice(&T[ti], (uint32_t)(oc * os2), (uint32_t)os2, kv);
        const float *ip = h + oc * os2;
        float acc = hvc_b[oc];
        for (int i = 0; i < os2; ++i) acc += kv[i] * ip[i];
        v[oc] = acc;
    }
    ti += 2;

    /* Per-class LayerNorm(cap_dim) + SiLU + dot(cls_w[k], v[k]) + cls_b[k] */
    float ln_w[16], ln_b[16], cls_w[MAX_HVC_CAP], cls_b[10];
    zv6_dequant_slice(&T[ti],     0u, (uint32_t)cap_dim, ln_w);
    zv6_dequant_slice(&T[ti + 1], 0u, (uint32_t)cap_dim, ln_b);
    zv6_dequant_slice(&T[ti + 2], 0u, (uint32_t)nc,      cls_w);
    zv6_dequant_slice(&T[ti + 3], 0u, 10u,               cls_b);
    ti += 4;

    for (int k = 0; k < 10; ++k) {
        const float *vk = v + k * cap_dim;
        float mean = 0.0f;
        for (int d = 0; d < cap_dim; ++d) mean += vk[d];
        mean /= (float)cap_dim;
        float var = 0.0f;
        for (int d = 0; d < cap_dim; ++d) { float df = vk[d] - mean; var += df * df; }
        float inv_std = 1.0f / sqrtf(var / (float)cap_dim + 1e-5f);
        float acc = cls_b[k];
        const float *wk = cls_w + k * cap_dim;
        for (int d = 0; d < cap_dim; ++d) {
            float z = (vk[d] - mean) * inv_std * ln_w[d] + ln_b[d];
            acc += zv6_fast_siluf(z) * wk[d];
        }
        out_logits[k] = acc;
    }

    if (has_inv) {
        zv6_linear_add(inv, &T[ti], &T[ti + 1], out_logits, N_INV_V4, 10, 1);
        ti += 2;
    }
    *ti_io = ti;
}

static void zv6_run_shared_hvc_head(
    const float * restrict x, int in_ch, int in_size,
    int k_cap, int proj_k, int proj_s, int use_bn, int has_inv, const float *inv,
    const Zv6TensorView *T, int *ti_io, float out_logits[10]
) {
    int ti = *ti_io;
    int s2 = in_size * in_size;
    float gmax[MAX_HVC_CH];
    for (int c = 0; c < in_ch; ++c) {
        const float *xc = x + c * s2;
        float mx = xc[0];
        for (int i = 1; i < s2; ++i) if (xc[i] > mx) mx = xc[i];
        gmax[c] = mx;
    }

    int out_size = (in_size - proj_k) / proj_s + 1;
    int os2 = out_size * out_size;
    float h_down[MAX_HVC_CH * 64];
    const float *h_src = x;

    if (proj_k > 1 || proj_s > 1) {
        zv6_conv_kxk_strided(x, &T[ti], h_down, in_ch, in_ch, in_size, proj_k, proj_s, in_ch); ti += 1;
        zv6_norm_silu(h_down, in_ch, os2, use_bn ? 0 : zv6_gn_groups_auto(in_ch), &T[ti], &T[ti + 1]); ti += 2;
        h_src = h_down;
    }

    int n_cap = in_ch * k_cap;
    float cap_b[MAX_HVC_CAP];
    zv6_dequant_slice(&T[ti + 1], 0u, (uint32_t)n_cap, cap_b);
    float cap[MAX_HVC_CAP];
    for (int oc = 0; oc < n_cap; ++oc) {
        int ic = oc / k_cap;
        float kv[64];
        zv6_dequant_slice(&T[ti], (uint32_t)(oc * os2), (uint32_t)os2, kv);
        const float *ip = h_src + ic * os2;
        float acc = cap_b[oc];
        for (int i = 0; i < os2; ++i) acc += kv[i] * ip[i];
        cap[oc] = acc;
    }
    ti += 2;

    float ln_w[MAX_HVC_CAP], ln_b[MAX_HVC_CAP];
    zv6_dequant_slice(&T[ti],     0u, (uint32_t)n_cap, ln_w);
    zv6_dequant_slice(&T[ti + 1], 0u, (uint32_t)n_cap, ln_b);
    ti += 2;

    float mean = 0.0f;
    for (int i = 0; i < n_cap; ++i) mean += cap[i];
    mean /= (float)n_cap;
    float var = 0.0f;
    for (int i = 0; i < n_cap; ++i) { float d = cap[i] - mean; var += d * d; }
    float inv_std = 1.0f / sqrtf(var / (float)n_cap + 1e-5f);

    float feat[MAX_HVC_CAP + MAX_HVC_CH + N_INV_V4];
    for (int i = 0; i < n_cap; ++i) {
        float z = (cap[i] - mean) * inv_std * ln_w[i] + ln_b[i];
        feat[i] = zv6_fast_siluf(z);
    }
    for (int c = 0; c < in_ch; ++c) feat[n_cap + c] = gmax[c];
    int nf = n_cap + in_ch;
    if (has_inv) {
        for (int i = 0; i < N_INV_V4; ++i) feat[nf + i] = inv[i];
        nf += N_INV_V4;
    }
    zv6_linear_add(feat, &T[ti], &T[ti + 1], out_logits, nf, 10, 0);
    ti += 2;
    *ti_io = ti;
}

static void zv6_infer_hvc_from_fields(
    const Zv6Engine *eng, const Zv6HvcViewCfg *vc,
    const float *fields, const float *inv, float out_logits[10]
) {
    const Zv6TensorView *T = eng->tensors + vc->first_tensor;
    int ti = 0;
    int use_bn = (int)vc->use_bn;
    int in_fields = vc->raw_ch_only ? 1 : N_CH_V4;
    int has_inv = vc->raw_ch_only ? 0 : 1;
    int c1 = (int)vc->c1, c2 = (int)vc->c2, c3 = (int)vc->c3, c4 = (int)vc->c4;
    int d  = (int)vc->cap_dim;

    /* Concatenate [fields(in_fields), coord28(2)] -> [(in_fields+2), 28, 28] */
    float stem_in[(N_CH_V4 + 2) * NPIX];
    memcpy(stem_in, fields, sizeof(float) * (size_t)in_fields * NPIX);
    float *gx_p = stem_in + in_fields * NPIX;
    float *gy_p = stem_in + (in_fields + 1) * NPIX;
    for (int r = 0; r < 28; ++r) {
        float gy = -1.0f + 2.0f * (float)r / 27.0f;
        for (int c = 0; c < 28; ++c) {
            gx_p[r * 28 + c] = -1.0f + 2.0f * (float)c / 27.0f;
            gy_p[r * 28 + c] = gy;
        }
    }

    /* Ping-pong stack buffers (max 32 * 784 = 25,088 floats = 100 KB each) */
    float buf_a[MAX_HVC_CH * 28 * 28];
    float buf_b[MAX_HVC_CH * 26 * 26];

    /* Stem: 1x1 -> [c1, 28, 28] */
    zv6_conv1x1(stem_in, &T[ti], buf_a, in_fields + 2, c1, 784); ti += 1;
    zv6_norm_silu(buf_a, c1, 784, use_bn ? 0 : zv6_gn_groups_auto(c1), &T[ti], &T[ti + 1]); ti += 2;

    /* Stage 1 (ZERO pooling): 28 -> 26 -> 24 -> 22 */
    zv6_conv3x3_valid(buf_a, &T[ti], buf_b, c1, c1, 28); ti += 1;
    zv6_norm_silu(buf_b, c1, 676, use_bn ? 0 : zv6_gn_groups_auto(c1), &T[ti], &T[ti + 1]); ti += 2;

    zv6_conv3x3_valid(buf_b, &T[ti], buf_a, c1, c2, 26); ti += 1;
    zv6_norm_silu(buf_a, c2, 576, use_bn ? 0 : zv6_gn_groups_auto(c2), &T[ti], &T[ti + 1]); ti += 2;

    zv6_conv3x3_valid(buf_a, &T[ti], buf_b, c2, c2, 24); ti += 1;
    zv6_norm_silu(buf_b, c2, 484, use_bn ? 0 : zv6_gn_groups_auto(c2), &T[ti], &T[ti + 1]); ti += 2;
    /* h1 is in buf_b [c2, 22, 22] */
    int ti_head1 = ti + 9 + 12; /* heads stored after stage2(9) & stage3(12) */

    /* Stage 2 (ZERO pooling): 22 -> 20 -> 18 -> 16 */
    zv6_conv3x3_valid(buf_b, &T[ti], buf_a, c2, c2, 22); ti += 1;
    zv6_norm_silu(buf_a, c2, 400, use_bn ? 0 : zv6_gn_groups_auto(c2), &T[ti], &T[ti + 1]); ti += 2;

    /* Run Head 1 while buf_b still holds h1! */
    float z1[10], z2[10], z3[10];
    int th = ti_head1;
    if (vc->shared_heads) zv6_run_shared_hvc_head(buf_b, c2, 22, d, 4, 3, use_bn, 0, NULL, T, &th, z1);
    else                  zv6_run_spatial_hvc_head(buf_b, c2, 22, d, 4, 3, use_bn, 0, NULL, T, &th, z1);

    zv6_conv3x3_valid(buf_a, &T[ti], buf_b, c2, c3, 20); ti += 1;
    zv6_norm_silu(buf_b, c3, 324, use_bn ? 0 : zv6_gn_groups_auto(c3), &T[ti], &T[ti + 1]); ti += 2;

    zv6_conv3x3_valid(buf_b, &T[ti], buf_a, c3, c3, 18); ti += 1;
    zv6_norm_silu(buf_a, c3, 256, use_bn ? 0 : zv6_gn_groups_auto(c3), &T[ti], &T[ti + 1]); ti += 2;
    /* h2 is in buf_a [c3, 16, 16] */

    if (vc->shared_heads) zv6_run_shared_hvc_head(buf_a, c3, 16, d, 4, 2, use_bn, has_inv, inv, T, &th, z2);
    else                  zv6_run_spatial_hvc_head(buf_a, c3, 16, d, 4, 2, use_bn, has_inv, inv, T, &th, z2);

    /* Stage 3 (ZERO pooling): 16 -> 14 -> 12 -> 10 -> 8 */
    zv6_conv3x3_valid(buf_a, &T[ti], buf_b, c3, c3, 16); ti += 1;
    zv6_norm_silu(buf_b, c3, 196, use_bn ? 0 : zv6_gn_groups_auto(c3), &T[ti], &T[ti + 1]); ti += 2;

    zv6_conv3x3_valid(buf_b, &T[ti], buf_a, c3, c4, 14); ti += 1;
    zv6_norm_silu(buf_a, c4, 144, use_bn ? 0 : zv6_gn_groups_auto(c4), &T[ti], &T[ti + 1]); ti += 2;

    zv6_conv3x3_valid(buf_a, &T[ti], buf_b, c4, c4, 12); ti += 1;
    zv6_norm_silu(buf_b, c4, 100, use_bn ? 0 : zv6_gn_groups_auto(c4), &T[ti], &T[ti + 1]); ti += 2;

    zv6_conv3x3_valid(buf_b, &T[ti], buf_a, c4, c4, 10); ti += 1;
    zv6_norm_silu(buf_a, c4, 64,  use_bn ? 0 : zv6_gn_groups_auto(c4), &T[ti], &T[ti + 1]); ti += 2;
    /* h3 is in buf_a [c4, 8, 8] */

    if (vc->shared_heads) zv6_run_shared_hvc_head(buf_a, c4, 8, d, 1, 1, use_bn, has_inv, inv, T, &th, z3);
    else                  zv6_run_spatial_hvc_head(buf_a, c4, 8, d, 1, 1, use_bn, has_inv, inv, T, &th, z3);

    for (int k = 0; k < 10; ++k) out_logits[k] = (z1[k] + z2[k] + z3[k]) * (1.0f / 3.0f);
}

/* =========================================================================
 * Softmax / Log-Softmax & Fail-Closed Input Validation
 * ========================================================================= */

static int zv6_validate_input(const float *img) {
    if (img == NULL) return ZV6_ERR_NULL;
    float vmin = 1e30f, vmax = -1e30f;
    for (int i = 0; i < NPIX; ++i) {
        float v = img[i];
        /* IEEE-754 bit check for NaN/Inf: immune to -ffast-math/-ffinite-math-only */
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        if ((bits & 0x7F800000u) == 0x7F800000u) return ZV6_ERR_NONFINITE;
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    if (vmax < 1e-4f) return ZV6_ERR_BLANK;
    if ((vmax - vmin) < 1e-4f || vmin > 0.90f) return ZV6_ERR_SATURATED;
    return ZV6_OK;
}

static void zv6_softmax_stats(const float logits[10], float probs[10], int *top1_idx, float *top1_p, float *margin) {
    float mx = logits[0];
    for (int k = 1; k < 10; ++k) if (logits[k] > mx) mx = logits[k];
    float sum = 0.0f;
    for (int k = 0; k < 10; ++k) {
        probs[k] = zv6_fast_expf(logits[k] - mx);
        sum += probs[k];
    }
    float inv_sum = 1.0f / sum;
    int b1 = 0;
    float p1 = -1.0f, p2 = -1.0f;
    for (int k = 0; k < 10; ++k) {
        probs[k] *= inv_sum;
        if (probs[k] > p1) { p2 = p1; p1 = probs[k]; b1 = k; }
        else if (probs[k] > p2) { p2 = probs[k]; }
    }
    *top1_idx = b1;
    *top1_p = p1;
    *margin = p1 - p2;
}

static void zv6_add_log_softmax(const float logits[10], float weight, float lp_sum[10]) {
    float mx = logits[0];
    for (int k = 1; k < 10; ++k) if (logits[k] > mx) mx = logits[k];
    float sum = 0.0f;
    for (int k = 0; k < 10; ++k) sum += zv6_fast_expf(logits[k] - mx);
    float lse = mx + logf(sum);
    for (int k = 0; k < 10; ++k) lp_sum[k] += weight * (logits[k] - lse);
}

/* =========================================================================
 * Verified Fail-Closed Binary Blob Loader & Lifecycle API
 * ========================================================================= */

static int zv6_count_expected_t1_tensors(const Zv6Tier1Cfg *c) {
    int n = 3; /* stem */
    if (c->arch == ZV6_T1_ZFV3) {
        n += 6; /* 2 dense 3x3 blocks */
    } else if (c->arch == ZV6_T1_DWSEP) {
        n += (c->dw_mode == 1) ? 12 : 8; /* 2x (DW + [norm] + PW + norm) */
    } else {
        return -1;
    }
    n += 6; /* stage2 2 dense 3x3 blocks */
    if (c->has_film) n += 4;
    n += 6; /* cap + ln + fc */
    return n;
}

static int zv6_count_expected_hvc_tensors(const Zv6HvcViewCfg *v) {
    int n = 3 + 9 + 9 + 12; /* stem + s1 + s2 + s3 = 33 */
    if (v->shared_heads) {
        n += 9 + 9 + 6; /* head1(down) + head2(down) + head3(no down) = 24 => 57 */
    } else {
        n += 9 + (v->raw_ch_only ? 9 : 11) + (v->raw_ch_only ? 9 : 11); /* 64 or 60 */
    }
    return n;
}

Zv6Engine *zv6_load_blob(const uint8_t *blob, size_t blob_size, int *out_err) {
    if (out_err) *out_err = ZV6_OK;
    if (blob == NULL || blob_size < sizeof(Zv6Header)) {
        if (out_err) *out_err = ZV6_ERR_BLOB;
        return NULL;
    }

    Zv6Header hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    if (memcmp(hdr.magic, "ZV6\0", 4) != 0 || hdr.version != 1u ||
        hdr.total_size != blob_size || hdr.n_stage2_views > MAX_VIEWS ||
        hdr.n_tier2_views > hdr.n_stage2_views || hdr.n_tensors == 0u ||
        hdr.n_tensors > 4096u) {
        if (out_err) *out_err = ZV6_ERR_BLOB;
        return NULL;
    }

    /* Verify IEEE-802.3 CRC32 over entire blob (with crc32 field zeroed) */
    uint8_t hdr_copy[sizeof(Zv6Header)];
    memcpy(hdr_copy, blob, sizeof(Zv6Header));
    memset(hdr_copy + offsetof(Zv6Header, crc32), 0, sizeof(uint32_t));
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < sizeof(Zv6Header); ++i) {
        crc ^= (uint32_t)hdr_copy[i];
        crc = (crc >> 4) ^ ZV6_CRC32_NIB[crc & 0xFu];
        crc = (crc >> 4) ^ ZV6_CRC32_NIB[crc & 0xFu];
    }
    for (size_t i = sizeof(Zv6Header); i < blob_size; ++i) {
        crc ^= (uint32_t)blob[i];
        crc = (crc >> 4) ^ ZV6_CRC32_NIB[crc & 0xFu];
        crc = (crc >> 4) ^ ZV6_CRC32_NIB[crc & 0xFu];
    }
    if ((~crc) != hdr.crc32) {
        if (out_err) *out_err = ZV6_ERR_BLOB;
        return NULL;
    }

    /* Bounds-check config & descriptor tables */
    size_t cfg_bytes = sizeof(Zv6Tier1Cfg) + (size_t)hdr.n_stage2_views * sizeof(Zv6HvcViewCfg);
    size_t desc_bytes = (size_t)hdr.n_tensors * sizeof(Zv6TensorDesc);
    if ((size_t)hdr.cfg_offset < sizeof(Zv6Header) ||
        (size_t)hdr.cfg_offset + cfg_bytes > blob_size ||
        (size_t)hdr.desc_offset < sizeof(Zv6Header) ||
        (size_t)hdr.desc_offset + desc_bytes > blob_size ||
        (size_t)hdr.data_offset > blob_size) {
        if (out_err) *out_err = ZV6_ERR_BLOB;
        return NULL;
    }

    Zv6Engine *eng = (Zv6Engine *)calloc(1, sizeof(Zv6Engine));
    if (!eng) { if (out_err) *out_err = ZV6_ERR_ALLOC; return NULL; }
    eng->blob = (uint8_t *)malloc(blob_size);
    eng->tensors = (Zv6TensorView *)calloc(hdr.n_tensors, sizeof(Zv6TensorView));
    if (!eng->blob || !eng->tensors) {
        zv6_free(eng);
        if (out_err) *out_err = ZV6_ERR_ALLOC;
        return NULL;
    }
    memcpy(eng->blob, blob, blob_size);
    eng->blob_size = blob_size;
    eng->hdr = hdr;
    eng->n_tensors = hdr.n_tensors;
    eng->tier1_thr = hdr.tier1_margin_thr;
    eng->tier2_thr = hdr.tier2_margin_thr;
    eng->tier2_policy = hdr.tier2_policy;

    memcpy(&eng->t1_cfg, eng->blob + hdr.cfg_offset, sizeof(Zv6Tier1Cfg));
    if (hdr.n_stage2_views > 0u) {
        memcpy(eng->views, eng->blob + hdr.cfg_offset + sizeof(Zv6Tier1Cfg),
               (size_t)hdr.n_stage2_views * sizeof(Zv6HvcViewCfg));
    }

    /* Validate Tier-1 config */
    int exp_t1 = zv6_count_expected_t1_tensors(&eng->t1_cfg);
    if (exp_t1 < 0 || eng->t1_cfg.n_tensors != (uint32_t)exp_t1 ||
        eng->t1_cfg.first_tensor + eng->t1_cfg.n_tensors > hdr.n_tensors ||
        eng->t1_cfg.c0 == 0u || eng->t1_cfg.c0 > MAX_T1_CH ||
        eng->t1_cfg.c1 > MAX_T1_CH || eng->t1_cfg.c2 > MAX_T1_CH ||
        eng->t1_cfg.c3 > MAX_T1_CH || eng->t1_cfg.c4 > MAX_T1_CH ||
        eng->t1_cfg.k_cap == 0u || eng->t1_cfg.k_cap > 4u ||
        eng->t1_cfg.canon_mode > 2u || eng->t1_cfg.field_mode > 2u) {
        zv6_free(eng);
        if (out_err) *out_err = ZV6_ERR_BLOB;
        return NULL;
    }

    /* Validate Stage-2/3 view configs */
    for (uint32_t vi = 0; vi < hdr.n_stage2_views; ++vi) {
        const Zv6HvcViewCfg *v = &eng->views[vi];
        int exp_v = zv6_count_expected_hvc_tensors(v);
        if (exp_v < 0 || v->n_tensors != (uint32_t)exp_v ||
            v->first_tensor + v->n_tensors > hdr.n_tensors ||
            v->c1 == 0u || v->c1 > MAX_HVC_CH || v->c2 > MAX_HVC_CH ||
            v->c3 > MAX_HVC_CH || v->c4 > MAX_HVC_CH ||
            v->cap_dim == 0u || (v->shared_heads ? (v->c4 * v->cap_dim > MAX_HVC_CAP) : (10u * v->cap_dim > MAX_HVC_CAP)) ||
            v->canon_mode > 2u || v->field_group_id >= MAX_VIEWS) {
            zv6_free(eng);
            if (out_err) *out_err = ZV6_ERR_BLOB;
            return NULL;
        }
    }

    /* Validate every tensor descriptor & bind direct pointers inside compact blob */
    const Zv6TensorDesc *descs = (const Zv6TensorDesc *)(eng->blob + hdr.desc_offset);
    for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
        const Zv6TensorDesc *d = &descs[i];
        uint32_t exp_b = zv6_expected_tensor_bytes(d->qtype, d->numel, d->dim0);
        if (d->numel == 0u || exp_b == 0u || d->byte_len != exp_b ||
            (size_t)d->data_offset < (size_t)hdr.data_offset ||
            (size_t)d->data_offset + (size_t)d->byte_len > blob_size ||
            (d->qtype == ZV6_QT_INT8_CH && (d->dim0 == 0u || (d->numel % d->dim0) != 0u))) {
            zv6_free(eng);
            if (out_err) *out_err = ZV6_ERR_BLOB;
            return NULL;
        }
        eng->tensors[i].ptr      = eng->blob + d->data_offset;
        eng->tensors[i].qtype    = d->qtype;
        eng->tensors[i].numel    = d->numel;
        eng->tensors[i].dim0     = d->dim0;
        eng->tensors[i].dim1     = d->dim1;
        eng->tensors[i].dim2     = d->dim2;
        eng->tensors[i].dim3     = d->dim3;
        eng->tensors[i].byte_len = d->byte_len;
    }

    size_t t1_b = 0, s2_b = 0;
    for (uint32_t i = 0; i < eng->t1_cfg.n_tensors; ++i) {
        t1_b += eng->tensors[eng->t1_cfg.first_tensor + i].byte_len;
    }
    for (uint32_t vi = 0; vi < hdr.n_stage2_views; ++vi) {
        const Zv6HvcViewCfg *v = &eng->views[vi];
        for (uint32_t i = 0; i < v->n_tensors; ++i) {
            s2_b += eng->tensors[v->first_tensor + i].byte_len;
        }
    }
    eng->tier1_bytes = t1_b;
    eng->stage2_bytes = s2_b;
    return eng;
}

Zv6Engine *zv6_load_file(const char *path, int *out_err) {
    if (out_err) *out_err = ZV6_OK;
    if (path == NULL) { if (out_err) *out_err = ZV6_ERR_NULL; return NULL; }
    FILE *fp = fopen(path, "rb");
    if (!fp) { if (out_err) *out_err = ZV6_ERR_BLOB; return NULL; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); if (out_err) *out_err = ZV6_ERR_BLOB; return NULL; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 64L * 1024L * 1024L) { fclose(fp); if (out_err) *out_err = ZV6_ERR_BLOB; return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); if (out_err) *out_err = ZV6_ERR_ALLOC; return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (nr != (size_t)sz) { free(buf); if (out_err) *out_err = ZV6_ERR_BLOB; return NULL; }
    Zv6Engine *eng = zv6_load_blob(buf, (size_t)sz, out_err);
    free(buf);
    return eng;
}

void zv6_free(Zv6Engine *eng) {
    if (!eng) return;
    free(eng->blob);
    free(eng->tensors);
    free(eng);
}

size_t zv6_total_weight_bytes(const Zv6Engine *eng)  { return eng ? (eng->tier1_bytes + eng->stage2_bytes) : 0u; }
size_t zv6_tier1_weight_bytes(const Zv6Engine *eng)  { return eng ? eng->tier1_bytes : 0u; }
size_t zv6_stage2_weight_bytes(const Zv6Engine *eng) { return eng ? eng->stage2_bytes : 0u; }
size_t zv6_blob_size(const Zv6Engine *eng)           { return eng ? eng->blob_size : 0u; }

void zv6_set_thresholds(Zv6Engine *eng, float tier1_thr, float tier2_thr, uint32_t tier2_policy) {
    if (!eng) return;
    eng->tier1_thr = tier1_thr;
    eng->tier2_thr = tier2_thr;
    eng->tier2_policy = tier2_policy;
}

/* =========================================================================
 * Public 3-Tier Progressive Consensus Cascade Inference API
 * ========================================================================= */

int zv6_predict_single(const Zv6Engine *eng, const float *img_28x28, Zv6Result *out) {
    if (out == NULL) return ZV6_ERR_NULL;
    memset(out, 0, sizeof(*out));
    out->digit = -1;
    if (eng == NULL || img_28x28 == NULL) {
        out->status = ZV6_ERR_NULL;
        return ZV6_ERR_NULL;
    }
    int vrc = zv6_validate_input(img_28x28);
    if (vrc != ZV6_OK) {
        out->status = vrc;
        return vrc;
    }

    /* ---- Tier 1: Fast L1-Resident Gatekeeper (~98.5%-99% exit immediately!) ---- */
    float l1[10], p1[10];
    int d1 = 0;
    float top1_p = 0.0f, margin1 = 0.0f;
    zv6_infer_tier1(eng, img_28x28, l1);
    zv6_softmax_stats(l1, p1, &d1, &top1_p, &margin1);

    if (eng->hdr.n_stage2_views == 0u || margin1 >= eng->tier1_thr) {
        out->digit = d1;
        out->status = ZV6_OK;
        out->tier_used = 1;
        out->margin = margin1;
        out->top1_prob = top1_p;
        memcpy(out->logits, l1, sizeof(l1));
        return ZV6_OK;
    }

    /* ---- Tier 2 & Tier 3: Pure-C99 Multi-Geometry Zero-Pool ZebraHVC Committee ----
     * Cache extracted v4 fields per field_group_id so views sharing (canon_mode, deskew)
     * NEVER extract fields twice! */
    uint8_t grp_ready[MAX_VIEWS];
    memset(grp_ready, 0, sizeof(grp_ready));
    float grp_fields[MAX_VIEWS][N_CH_V4 * NPIX];
    float grp_inv[MAX_VIEWS][N_INV_V4];
    int use_dial = (eng->hdr.flags & ZV6_FLAG_DIAL_HOMOLOGY) ? 1 : 0;

    float lp_sum[10];
    memset(lp_sum, 0, sizeof(lp_sum));
    float w_sum = 0.0f;
    uint32_t n_views = eng->hdr.n_stage2_views;
    uint32_t n_t2 = eng->hdr.n_tier2_views;

    if (n_t2 > 0u && n_t2 < n_views) {
        int t2_first_pred = -1;
        int t2_unanimous = 1;
        for (uint32_t vi = 0; vi < n_t2; ++vi) {
            const Zv6HvcViewCfg *vc = &eng->views[vi];
            uint32_t gid = vc->field_group_id;
            if (!grp_ready[gid]) {
                zv6_extract_fields_core(
                    img_28x28, vc->deskew_strength, (int)vc->canon_mode, 2,
                    use_dial, 0, NULL, grp_fields[gid], grp_inv[gid]
                );
                grp_ready[gid] = 1u;
            }
            float lv[10];
            zv6_infer_hvc_from_fields(eng, vc, grp_fields[gid], grp_inv[gid], lv);
            int pv = 0;
            for (int k = 1; k < 10; ++k) if (lv[k] > lv[pv]) pv = k;
            if (t2_first_pred < 0) t2_first_pred = pv;
            else if (pv != t2_first_pred) t2_unanimous = 0;

            float vw = (vc->view_weight > 0.0f) ? vc->view_weight : 1.0f;
            zv6_add_log_softmax(lv, vw, lp_sum);
            w_sum += vw;
        }

        /* Evaluate Tier-2 consensus early exit */
        float avg_lp[10], p2[10];
        float inv_w = 1.0f / (w_sum > 0.0f ? w_sum : 1.0f);
        for (int k = 0; k < 10; ++k) avg_lp[k] = lp_sum[k] * inv_w;
        int d2 = 0;
        float p2_top1 = 0.0f, margin2 = 0.0f;
        zv6_softmax_stats(avg_lp, p2, &d2, &p2_top1, &margin2);

        int exit_t2 = 0;
        if (eng->tier2_policy == 0u) {
            /* Strict: all Tier-2 views agree AND consensus margin >= tier2_thr */
            exit_t2 = (t2_unanimous && margin2 >= eng->tier2_thr);
        } else {
            /* Progressive: (Tier-1 + all Tier-2 agree AND margin2 >= 0.70) OR (Tier-2 unanimous AND margin2 >= tier2_thr) */
            exit_t2 = (t2_unanimous && ((d2 == d1 && margin2 >= 0.70f) || (margin2 >= eng->tier2_thr)));
        }

        if (exit_t2) {
            out->digit = d2;
            out->status = ZV6_OK;
            out->tier_used = 2;
            out->margin = margin2;
            out->top1_prob = p2_top1;
            memcpy(out->logits, avg_lp, sizeof(avg_lp));
            return ZV6_OK;
        }

        /* ---- Tier 3: Remaining diverse views on hardest ~0.3% digits ---- */
        for (uint32_t vi = n_t2; vi < n_views; ++vi) {
            const Zv6HvcViewCfg *vc = &eng->views[vi];
            uint32_t gid = vc->field_group_id;
            if (!grp_ready[gid]) {
                zv6_extract_fields_core(
                    img_28x28, vc->deskew_strength, (int)vc->canon_mode, 2,
                    use_dial, 0, NULL, grp_fields[gid], grp_inv[gid]
                );
                grp_ready[gid] = 1u;
            }
            float lv[10];
            zv6_infer_hvc_from_fields(eng, vc, grp_fields[gid], grp_inv[gid], lv);
            float vw = (vc->view_weight > 0.0f) ? vc->view_weight : 1.0f;
            zv6_add_log_softmax(lv, vw, lp_sum);
            w_sum += vw;
        }
        inv_w = 1.0f / (w_sum > 0.0f ? w_sum : 1.0f);
        for (int k = 0; k < 10; ++k) avg_lp[k] = lp_sum[k] * inv_w;
        int d3 = 0;
        float p3_top1 = 0.0f, margin3 = 0.0f;
        zv6_softmax_stats(avg_lp, p2, &d3, &p3_top1, &margin3);
        out->digit = d3;
        out->status = ZV6_OK;
        out->tier_used = 3;
        out->margin = margin3;
        out->top1_prob = p3_top1;
        memcpy(out->logits, avg_lp, sizeof(avg_lp));
        return ZV6_OK;
    }

    /* 2-stage mode (n_tier2_views == 0 or == n_stage2_views): run all views */
    for (uint32_t vi = 0; vi < n_views; ++vi) {
        const Zv6HvcViewCfg *vc = &eng->views[vi];
        uint32_t gid = vc->field_group_id;
        if (!grp_ready[gid]) {
            zv6_extract_fields_core(
                img_28x28, vc->deskew_strength, (int)vc->canon_mode, 2,
                use_dial, 0, NULL, grp_fields[gid], grp_inv[gid]
            );
            grp_ready[gid] = 1u;
        }
        float lv[10];
        zv6_infer_hvc_from_fields(eng, vc, grp_fields[gid], grp_inv[gid], lv);
        float vw = (vc->view_weight > 0.0f) ? vc->view_weight : 1.0f;
        zv6_add_log_softmax(lv, vw, lp_sum);
        w_sum += vw;
    }
    float avg_lp[10], p2[10];
    float inv_w = 1.0f / (w_sum > 0.0f ? w_sum : 1.0f);
    for (int k = 0; k < 10; ++k) avg_lp[k] = lp_sum[k] * inv_w;
    int d2 = 0;
    float p2_top1 = 0.0f, margin2 = 0.0f;
    zv6_softmax_stats(avg_lp, p2, &d2, &p2_top1, &margin2);
    out->digit = d2;
    out->status = ZV6_OK;
    out->tier_used = 2;
    out->margin = margin2;
    out->top1_prob = p2_top1;
    memcpy(out->logits, avg_lp, sizeof(avg_lp));
    return ZV6_OK;
}

int zv6_predict_batch(
    const Zv6Engine *eng,
    const float *imgs,
    int B,
    int num_threads,
    int32_t *out_digits,
    int32_t *out_tiers,
    float   *out_margins,
    float   *out_logits
) {
    if (eng == NULL || imgs == NULL || out_digits == NULL || B <= 0) return ZV6_ERR_NULL;
    int first_err = ZV6_OK;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16) if(num_threads > 1 && B >= 32) num_threads(num_threads > 1 ? num_threads : 1)
#else
    (void)num_threads;
#endif
    for (int b = 0; b < B; ++b) {
        Zv6Result res;
        int rc = zv6_predict_single(eng, imgs + (size_t)b * NPIX, &res);
        out_digits[b] = res.digit;
        if (out_tiers)   out_tiers[b] = res.tier_used;
        if (out_margins) out_margins[b] = res.margin;
        if (out_logits)  memcpy(out_logits + (size_t)b * 10, res.logits, sizeof(res.logits));
        if (rc != ZV6_OK && first_err == ZV6_OK) first_err = rc;
    }
    return first_err;
}

int zv6_eval_tier1_only(const Zv6Engine *eng, const float *img_28x28, float *out_logits_10) {
    if (eng == NULL || img_28x28 == NULL || out_logits_10 == NULL) return ZV6_ERR_NULL;
    int rc = zv6_validate_input(img_28x28);
    if (rc != ZV6_OK) return rc;
    zv6_infer_tier1(eng, img_28x28, out_logits_10);
    return ZV6_OK;
}

int zv6_eval_view_only(const Zv6Engine *eng, int view_idx, const float *img_28x28, float *out_logits_10) {
    if (eng == NULL || img_28x28 == NULL || out_logits_10 == NULL) return ZV6_ERR_NULL;
    if (view_idx < 0 || (uint32_t)view_idx >= eng->hdr.n_stage2_views) return ZV6_ERR_BLOB;
    int rc = zv6_validate_input(img_28x28);
    if (rc != ZV6_OK) return rc;
    const Zv6HvcViewCfg *vc = &eng->views[view_idx];
    int use_dial = (eng->hdr.flags & ZV6_FLAG_DIAL_HOMOLOGY) ? 1 : 0;
    float fields[N_CH_V4 * NPIX], inv[N_INV_V4];
    zv6_extract_fields_core(
        img_28x28, vc->deskew_strength, (int)vc->canon_mode, 2,
        use_dial, 0, NULL, fields, inv
    );
    zv6_infer_hvc_from_fields(eng, vc, fields, inv, out_logits_10);
    return ZV6_OK;
}

void zv6_extract_batch_v3(
    const float *imgs, int B, int num_threads,
    float deskew_strength, int canon_mode, int add_log_ch,
    int aug_active, const float *aug_params,
    float *out_fields, float *out_inv
) {
    int fmode = add_log_ch ? 1 : 0;
    int n_ch = add_log_ch ? 17 : N_CH_V3;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(num_threads > 1 && B >= 64) num_threads(num_threads > 1 ? num_threads : 1)
#else
    (void)num_threads;
#endif
    for (int b = 0; b < B; ++b) {
        zv6_extract_fields_core(
            imgs + (size_t)b * NPIX, deskew_strength, canon_mode, fmode, 0,
            aug_active, (aug_active && aug_params) ? (aug_params + (size_t)b * 39) : NULL,
            out_fields + (size_t)b * (size_t)n_ch * NPIX,
            out_inv + (size_t)b * N_INV_V3
        );
    }
}

void zv6_extract_batch_v4(
    const float *imgs, int B, int num_threads,
    float deskew_strength, int canon_mode, int use_dial_homology,
    int aug_active, const float *aug_params,
    float *out_fields, float *out_inv
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(num_threads > 1 && B >= 64) num_threads(num_threads > 1 ? num_threads : 1)
#else
    (void)num_threads;
#endif
    for (int b = 0; b < B; ++b) {
        zv6_extract_fields_core(
            imgs + (size_t)b * NPIX, deskew_strength, canon_mode, 2, use_dial_homology,
            aug_active, (aug_active && aug_params) ? (aug_params + (size_t)b * 40) : NULL,
            out_fields + (size_t)b * N_CH_V4 * NPIX,
            out_inv + (size_t)b * N_INV_V4
        );
    }
}
