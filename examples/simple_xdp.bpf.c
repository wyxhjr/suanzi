// SPDX-License-Identifier: GPL-2.0
/* Suanzi 简单推理示例 - XDP 程序 */

#include <linux/bpf.h>
#include <linux/types.h>
#include <bpf/bpf_helpers.h>

/* 从内核导入的 kfunc - 必须与内核定义完全匹配 */
enum nnos_qfmt {
    NNOS_QFMT_Q8_8   = 0,
    NNOS_QFMT_Q4_12  = 1,
    NNOS_QFMT_Q16_16 = 2,
    NNOS_QFMT_FP32   = 100,
};

struct nnos_qparams {
    enum nnos_qfmt qfmt;
    __s32 scale_numer;
    __s32 scale_denom;
    __s32 zero_point;
};

struct nnos_linear_meta {
    __u16 in_dim;
    __u16 out_dim;
    __u16 stride;
    __u8 has_bias;
    struct nnos_qparams q_in;
    struct nnos_qparams q_w;
    struct nnos_qparams q_out;
};

extern int bpf_nnos_linear(const struct nnos_linear_meta *meta,
                           const void *input,
                           const void *weights,
                           const void *bias,
                           void *output) __ksym;

extern int bpf_nnos_relu(void *data, __u32 len_bytes, enum nnos_qfmt qfmt) __ksym;

/* 定义一个简单的 2 层网络: Linear(4->2) -> ReLU */
#define INPUT_DIM 4
#define HIDDEN_DIM 2
#define OUTPUT_DIM 2

/* 权重和偏置 (Q8.8 格式，即 256 = 1.0) */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct nnos_linear_meta);
} meta_map SEC(".maps");

struct weight_matrix {
    __s16 w[HIDDEN_DIM][INPUT_DIM];  // 2x4 权重矩阵
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct weight_matrix);
} weight_map SEC(".maps");

struct bias_vector {
    __s32 b[HIDDEN_DIM];  // 2 个偏置
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct bias_vector);
} bias_map SEC(".maps");

/* 统计信息 */
struct stats {
    __u64 total_packets;
    __u64 inference_count;
    __u64 errors;
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct stats);
} stats_map SEC(".maps");

SEC("xdp")
int suanzi_xdp_inference(struct xdp_md *ctx)
{
    __u32 key = 0;
    struct stats *st;
    struct nnos_linear_meta *meta;
    struct weight_matrix *weights;
    struct bias_vector *bias;

    // 更新统计
    st = bpf_map_lookup_elem(&stats_map, &key);
    if (st) {
        __sync_fetch_and_add(&st->total_packets, 1);
    }

    // 获取元数据
    meta = bpf_map_lookup_elem(&meta_map, &key);
    if (!meta) {
        if (st) __sync_fetch_and_add(&st->errors, 1);
        return XDP_PASS;
    }

    // 获取权重
    weights = bpf_map_lookup_elem(&weight_map, &key);
    if (!weights) {
        if (st) __sync_fetch_and_add(&st->errors, 1);
        return XDP_PASS;
    }

    // 获取偏置
    bias = bpf_map_lookup_elem(&bias_map, &key);
    if (!bias) {
        if (st) __sync_fetch_and_add(&st->errors, 1);
        return XDP_PASS;
    }

    // 准备输入数据 (简化示例，使用固定值)
    __s16 input[INPUT_DIM] = {256, 128, 64, 32};  // Q8.8: 1.0, 0.5, 0.25, 0.125
    __s16 output[HIDDEN_DIM] = {0};

    // 执行线性变换: output = input * weight^T + bias
    int ret = bpf_nnos_linear(meta, input, weights->w, bias->b, output);
    if (ret != 0) {
        if (st) __sync_fetch_and_add(&st->errors, 1);
        return XDP_PASS;
    }

    // 执行 ReLU 激活
    ret = bpf_nnos_relu(output, sizeof(output), NNOS_QFMT_Q8_8);
    if (ret != 0) {
        if (st) __sync_fetch_and_add(&st->errors, 1);
        return XDP_PASS;
    }

    // 更新推理计数
    if (st) {
        __sync_fetch_and_add(&st->inference_count, 1);
    }

    // 根据推理结果决定动作
    // 示例：如果 output[0] > 0，则通过；否则丢弃
    if (output[0] > 0) {
        return XDP_PASS;
    } else {
        return XDP_DROP;
    }
}

char _license[] SEC("license") = "GPL";
