/*
 * Zebra-v6 Pure-C99 L1-Resident Quantized SIMD Cascade Engine
 *
 * Zero PyTorch, zero writable static state (0 B writable .data/.bss), thread-safe,
 * fail-closed binary weight blobs & input validation, on-the-fly INT4/NF4/INT8
 * dequantization inside AVX2+FMA / ARM64 NEON / ISO C99 scalar microkernels.
 */

#ifndef ZEBRA_V6_ENGINE_H
#define ZEBRA_V6_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fail-closed status codes */
#define ZV6_OK               0
#define ZV6_ERR_NULL        -1   /* NULL engine, image, or output pointer */
#define ZV6_ERR_NONFINITE   -2   /* NaN or +/-Inf pixel detected */
#define ZV6_ERR_BLANK       -3   /* All-zero or near-blank input (max < 1e-4) */
#define ZV6_ERR_SATURATED   -4   /* Constant / saturated input (range < 1e-4 or min > 0.90) */
#define ZV6_ERR_BLOB        -5   /* Invalid magic, version, CRC32, size, or OOB descriptor */
#define ZV6_ERR_ALLOC       -6   /* Out of memory */

/* Tensor quantization storage formats (dequantized strictly on-the-fly in registers) */
#define ZV6_QT_FP32          0   /* Raw float32 [numel] */
#define ZV6_QT_INT8_CH       1   /* Per-channel symmetric int8: fp16 scale[dim0] (4B pad) + int8[numel] */
#define ZV6_QT_NF4_G32       2   /* 4-bit NormalFloat group-32: fp16 scale[ng] (4B pad) + uint8[(numel+1)/2] */
#define ZV6_QT_INT4_G32      3   /* 4-bit symmetric int4 group-32: fp16 scale[ng] (4B pad) + uint8[(numel+1)/2] */
#define ZV6_QT_FP16          4   /* Raw IEEE-754 float16 [numel] */

/* Tier-1 architecture kinds */
#define ZV6_T1_ZFV3          1   /* Exact ZebraFieldV3 (16->c0->c1->c2->MP+CC->c3->c4->MP->HVC) */
#define ZV6_T1_DWSEP         2   /* Zebra-v6 L1-resident DW-Sep 28x28 + Dense 12x12 + opt FiLM + HVC */

/* Canonicalization modes */
#define ZV6_CANON_MOMENT     0   /* Catmull-Rom continuous moment canonicalization */
#define ZV6_CANON_RAW        1   /* Zero-warp pixel-native frame */
#define ZV6_CANON_MINMOD     2   /* PDE minmod(raw_shear, bot_stem_shear) stem-consistent deskew */

/* Header flags */
#define ZV6_FLAG_DIAL_HOMOLOGY  (1u << 0)  /* Use O(N) 256-bucket Dial priority-flood homology */
#define ZV6_FLAG_USE_EXACT_EXP  (1u << 1)  /* Debug/parity flag (default uses fast polynomial SIMD expf) */

/* Fixed binary header (64 bytes, little-endian) */
typedef struct {
    uint8_t  magic[4];            /* "ZV6\0" */
    uint32_t version;             /* 1 */
    uint32_t total_size;          /* Total blob byte length */
    uint32_t crc32;               /* IEEE-802.3 CRC32 over blob with crc32 field zeroed */
    uint32_t flags;               /* ZV6_FLAG_* */
    uint32_t tier1_arch;          /* ZV6_T1_ZFV3 or ZV6_T1_DWSEP */
    uint32_t n_stage2_views;      /* 0..16 */
    uint32_t n_tier2_views;       /* 0..n_stage2_views (0 => all views run in single stage 2) */
    float    tier1_margin_thr;    /* Exit Tier 1 if top1_prob - top2_prob >= tier1_margin_thr */
    float    tier2_margin_thr;    /* Exit Tier 2 if unanimous/agreed & margin >= tier2_margin_thr */
    uint32_t tier2_policy;        /* 0=tier2_unanimous_and_margin, 1=t1_and_t2_agree_or_high_margin */
    uint32_t n_tensors;           /* Number of Zv6TensorDesc records */
    uint32_t cfg_offset;          /* Byte offset to Zv6Tier1Cfg followed by Zv6HvcViewCfg[n_stage2] */
    uint32_t desc_offset;         /* Byte offset to Zv6TensorDesc[n_tensors] */
    uint32_t data_offset;         /* Byte offset to 16-byte-aligned tensor payloads */
    uint32_t reserved;            /* Must be 0 */
} Zv6Header;

/* Per-tensor descriptor (32 bytes) */
typedef struct {
    uint32_t qtype;               /* ZV6_QT_* */
    uint32_t numel;               /* Total scalar element count */
    uint32_t dim0;                /* Output channels / rows */
    uint32_t dim1;                /* Input channels / cols */
    uint32_t dim2;                /* Kernel H or 1 */
    uint32_t dim3;                /* Kernel W or 1 */
    uint32_t data_offset;         /* Byte offset from start of blob */
    uint32_t byte_len;            /* Exact stored byte length */
} Zv6TensorDesc;

/* Tier-1 model configuration (64 bytes) */
typedef struct {
    uint32_t arch;                /* ZV6_T1_ZFV3 or ZV6_T1_DWSEP */
    uint32_t canon_mode;          /* 0, 1, or 2 */
    float    deskew_strength;     /* e.g. 0.85f */
    uint32_t field_mode;          /* 0=v3(16ch,10inv), 1=v3+LoG(17ch,10inv), 2=v4(20ch,16inv) */
    uint32_t c0, c1, c2, c3, c4;  /* Channel widths */
    uint32_t g0, g1, g2, g3, g4;  /* GroupNorm groups (0 => folded BN affine) */
    uint32_t dw_mode;             /* For ZV6_T1_DWSEP: 0=DW+PW_GN, 1=DW_GN+PW_GN */
    uint32_t has_film;            /* 0 or 1: Topology FiLM before HVC */
    uint32_t k_cap;               /* Spatial capsule templates per channel (default 2) */
    uint32_t first_tensor;        /* Index of first tensor in descriptor table */
    uint32_t n_tensors;           /* Number of tensors belonging to Tier 1 */
    uint32_t reserved;            /* 0 */
} Zv6Tier1Cfg;

/* Stage-2/3 ZebraHVC view configuration (64 bytes) */
typedef struct {
    uint32_t canon_mode;          /* 0, 1, or 2 */
    float    deskew_strength;     /* e.g. 0.85f, 0.45f, 0.0f */
    uint32_t use_bn;              /* 1=folded BN affine (scale+bias), 0=GroupNorm */
    uint32_t shared_heads;        /* 1=SharedSpatialHVCHead, 0=SpatialHVCHead */
    uint32_t raw_ch_only;         /* 0=full 20ch+16inv, 1=1ch+0inv */
    uint32_t c1, c2, c3, c4;      /* Channel widths */
    uint32_t cap_dim;             /* Capsule dim d (SpatialHVCHead) or k_cap (SharedSpatialHVCHead=2) */
    uint32_t first_tensor;        /* Index of first tensor in descriptor table */
    uint32_t n_tensors;           /* Number of tensors belonging to this view */
    uint32_t tier;                /* 2=Tier-2 fast consensus view, 3=Tier-3 deep view */
    uint32_t field_group_id;      /* Views sharing (canon_mode, deskew) share extracted fields! */
    float    view_weight;         /* Log-prob ensemble weight (default 1.0f) */
    uint32_t reserved;            /* 0 */
} Zv6HvcViewCfg;

/* Single-digit prediction result */
typedef struct {
    int32_t  digit;               /* 0..9 on success, -1 on error */
    int32_t  status;              /* ZV6_OK or ZV6_ERR_* */
    int32_t  tier_used;           /* 1, 2, or 3 */
    float    margin;              /* Calibrated top1 - top2 probability margin */
    float    top1_prob;           /* Top-1 probability */
    float    logits[10];          /* Final stage logits or averaged log-probs */
} Zv6Result;

/* Opaque engine handle (zero static mutable state) */
typedef struct Zv6Engine Zv6Engine;

/* Public Engine Lifecycle & Inspection API */
uint32_t zv6_crc32(const uint8_t *data, size_t len);
const char *zv6_simd_backend(void);

Zv6Engine *zv6_load_blob(const uint8_t *blob, size_t blob_size, int *out_err);
Zv6Engine *zv6_load_file(const char *path, int *out_err);
void zv6_free(Zv6Engine *eng);

size_t zv6_total_weight_bytes(const Zv6Engine *eng);
size_t zv6_tier1_weight_bytes(const Zv6Engine *eng);
size_t zv6_stage2_weight_bytes(const Zv6Engine *eng);
size_t zv6_blob_size(const Zv6Engine *eng);
void   zv6_set_thresholds(Zv6Engine *eng, float tier1_thr, float tier2_thr, uint32_t tier2_policy);

/* Public Inference API (thread-safe, zero heap allocation per call) */
int zv6_predict_single(const Zv6Engine *eng, const float *img_28x28, Zv6Result *out);
int zv6_predict_batch(
    const Zv6Engine *eng,
    const float *imgs,            /* [B, 784] */
    int B,
    int num_threads,
    int32_t *out_digits,          /* [B] */
    int32_t *out_tiers,           /* [B] or NULL */
    float   *out_margins,         /* [B] or NULL */
    float   *out_logits           /* [B, 10] or NULL */
);

/* Direct stage / view diagnostics (for bit-exact parity auditing against PyTorch) */
int zv6_eval_tier1_only(const Zv6Engine *eng, const float *img_28x28, float *out_logits_10);
int zv6_eval_view_only(const Zv6Engine *eng, int view_idx, const float *img_28x28, float *out_logits_10);

/* Direct white-box field extractors (for PyTorch training & parity verification) */
void zv6_extract_batch_v3(
    const float *imgs, int B, int num_threads,
    float deskew_strength, int canon_mode, int add_log_ch,
    int aug_active, const float *aug_params,
    float *out_fields, float *out_inv
);

void zv6_extract_batch_v4(
    const float *imgs, int B, int num_threads,
    float deskew_strength, int canon_mode, int use_dial_homology,
    int aug_active, const float *aug_params,
    float *out_fields, float *out_inv
);

#ifdef __cplusplus
}
#endif

#endif /* ZEBRA_V6_ENGINE_H */
