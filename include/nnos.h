/* SPDX-License-Identifier: GPL-2.0 */
/* NNOS (Neural Network for OS) ABI draft for eBPF-callable operators */

#ifndef _SUANZI_NNOS_H
#define _SUANZI_NNOS_H

#include <linux/types.h>
#include <linux/stddef.h>

#ifndef __KERNEL__
#include <stdint.h>
typedef int8_t s8;
typedef int16_t s16;
typedef int32_t s32;
typedef int64_t s64;
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#endif

/* ABI versioning */
#define NNOS_ABI_VERSION       1

/* Supported Q formats (fixed-point). Qm.n where m+n<=16 for int16, <=32 for int32. */
typedef int nnos_qfmt_t;

#define NNOS_QFMT_Q8_8   0
#define NNOS_QFMT_Q4_12  1
#define NNOS_QFMT_Q16_16 2
#define NNOS_QFMT_FP32   100  /* optional float path */

/* Operator identifiers (expandable) */
enum nnos_op_id {
    NNOS_OP_LINEAR = 0,
    NNOS_OP_RELU   = 1,
    NNOS_OP_LEAKY_RELU = 2,
    NNOS_OP_ELEMWISE_ADD = 3,
    NNOS_OP_ELEMWISE_MUL = 4,
    NNOS_OP_ELEMWISE_MAX = 5,
    NNOS_OP_CLAMP = 6,
    NNOS_OP_QUANT = 7,
    NNOS_OP_DEQUANT = 8,
    NNOS_OP_REQUANT = 9,
    NNOS_OP_SOFTMAX_LITE = 10,
    NNOS_OP_LAYER_NORM_LITE = 11,
    NNOS_OP_POOL_MAX_1D = 12,
    NNOS_OP_POOL_AVG_1D = 13,
};

/* Error codes (negative errno) */
#define NNOS_OK             0
#define NNOS_E_INVAL       -22 /* -EINVAL: invalid dims/qfmt/args */
#define NNOS_E_TOOBIG      -7  /* -E2BIG: exceeds limits */
#define NNOS_E_NOMEM       -12 /* -ENOMEM: scratch insufficient */
#define NNOS_E_NOSUPP      -95 /* -EOPNOTSUPP: op disabled */

/* Limits for verifier friendliness and safety */
#define NNOS_DIM_MAX       256 /* max input/output dim for matvec */
#define NNOS_BATCH_MAX      32 /* reserved for future batched ops */

struct nnos_qparams {
    nnos_qfmt_t qfmt;
    /* scale and zero_point for quantized paths; zero_point unused for symmetric */
    s32 scale_numer;   /* numerator */
    s32 scale_denom;   /* denominator (>0) */
    s32 zero_point;    /* zero-point, usually 0 for symmetric */
};

struct nnos_linear_meta {
    u16 in_dim;
    u16 out_dim;
    u16 stride;      /* bytes per output row; allow padding */
    u8 has_bias;
    struct nnos_qparams q_in;
    struct nnos_qparams q_w;
    struct nnos_qparams q_out;
};

struct nnos_model_meta {
    u32 version;      /* user-managed version */
    u16 op_flags;     /* capability bits per op family */
    u16 reserved;
};

/* kfunc prototypes (to be implemented/exported by suanzi core)
 * Caller must ensure pointers refer to accessible memory (BPF map or kernel) and
 * sizes match metadata. All functions return 0 or -errno as defined above.
 */

/* BPF-callable kfunc - use s32* for verifier compatibility */
int bpf_nnos_linear(u32 in_dim, u32 out_dim,
                    s32 *input_output_buf, u32 buf_size,
                    s32 *weights_buf);

int bpf_nnos_relu(s32 *data, u32 len_bytes, nnos_qfmt_t qfmt);
int bpf_nnos_leaky_relu(void *data, u32 len_bytes, nnos_qfmt_t qfmt, s16 slope_q15);

int bpf_nnos_requant(const void *in, void *out, u32 len,
                    const struct nnos_qparams *src,
                    const struct nnos_qparams *dst);
/* Fixed-point quant/dequant (内核禁用浮点量化接口) */
int bpf_nnos_quant_int(const s32 *in, void *out, u32 len, const struct nnos_qparams *qp);
int bpf_nnos_dequant_int(const void *in, s32 *out, u32 len, const struct nnos_qparams *qp);

int bpf_nnos_elemwise_add(void *dst, const void *src, u32 len, nnos_qfmt_t qfmt);
int bpf_nnos_elemwise_mul(void *dst, const void *src, u32 len, nnos_qfmt_t qfmt);
int bpf_nnos_elemwise_max(void *dst, const void *src, u32 len, nnos_qfmt_t qfmt);
int bpf_nnos_clamp(void *data, u32 len, nnos_qfmt_t qfmt, s32 min_q, s32 max_q);

/* Optional lightweight softmax/norm for small vectors (e.g., len<=64) */
int bpf_nnos_softmax_lite(void *data, u32 len, nnos_qfmt_t qfmt);
int bpf_nnos_layer_norm_lite(void *data, u32 len, nnos_qfmt_t qfmt,
                            const struct nnos_qparams *q_out);

int bpf_nnos_pool_max_1d(const void *in, void *out, u32 len, u32 window, nnos_qfmt_t qfmt);
int bpf_nnos_pool_avg_1d(const void *in, void *out, u32 len, u32 window, nnos_qfmt_t qfmt);

#endif /* _SUANZI_NNOS_H */
