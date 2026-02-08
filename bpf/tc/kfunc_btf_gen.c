// SPDX-License-Identifier: GPL-2.0
/* Generate BTF for Suanzi kfuncs - compile and extract BTF */

#include <linux/types.h>

typedef int nnos_qfmt_t;

#define NNOS_QFMT_Q8_8   0
#define NNOS_QFMT_Q4_12  1
#define NNOS_QFMT_Q16_16 2
#define NNOS_QFMT_FP32   100

/* Declare kfunc signatures for BTF generation */
int bpf_nnos_linear(__u32 in_dim, __u32 out_dim,
                    void *input_output_buf, __u32 buf_size,
                    void *weights_buf);

int bpf_nnos_relu(void *data, __u32 len_bytes, nnos_qfmt_t qfmt);

int bpf_nnos_leaky_relu(void *data, __u32 len_bytes,
                        nnos_qfmt_t qfmt, __s32 neg_slope_q);

int bpf_nnos_quant_int(void *input, void *output, __u32 count,
                       __s32 scale_numer, __s32 scale_denom,
                       __s32 zero_point, nnos_qfmt_t qfmt);

int bpf_nnos_dequant_int(void *input, void *output, __u32 count,
                         __s32 scale_numer, __s32 scale_denom,
                         __s32 zero_point, nnos_qfmt_t qfmt);

int bpf_nnos_requant(void *data, __u32 count,
                     __s32 old_scale_n, __s32 old_scale_d,
                     __s32 new_scale_n, __s32 new_scale_d,
                     nnos_qfmt_t old_qfmt, nnos_qfmt_t new_qfmt);

int bpf_nnos_elemwise_add(void *a, void *b, void *out, __u32 count, nnos_qfmt_t qfmt);

int bpf_nnos_elemwise_mul(void *a, void *b, void *out, __u32 count, nnos_qfmt_t qfmt);

int bpf_nnos_elemwise_max(void *a, void *b, void *out, __u32 count, nnos_qfmt_t qfmt);

int bpf_nnos_clamp(void *data, __u32 count, __s32 min_val, __s32 max_val, nnos_qfmt_t qfmt);

int bpf_nnos_softmax_lite(void *data, __u32 len, nnos_qfmt_t qfmt);

int bpf_nnos_layer_norm_lite(void *data, __u32 len, nnos_qfmt_t qfmt);

int bpf_nnos_pool_max_1d(void *input, void *output, __u32 in_len,
                         __u32 kernel_size, __u32 stride, nnos_qfmt_t qfmt);

int bpf_nnos_pool_avg_1d(void *input, void *output, __u32 in_len,
                         __u32 kernel_size, __u32 stride, nnos_qfmt_t qfmt);
