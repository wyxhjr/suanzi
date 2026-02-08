// SPDX-License-Identifier: GPL-2.0
// Auto-generated Suanzi policy evaluator (value-only updates)

#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

typedef int nnos_qfmt_t;

#define NNOS_QFMT_Q8_8 0
#define MAX_DIM 64
#define MAX_WEIGHT 8320
#define MAX_OUT 64
#define MAX_BUF 128
#define WEIGHT_BANKS 2
#define INT_MAX 2147483647
#define INT_MIN (-2147483647 - 1)


extern int bpf_nnos_clamp_s32(__s32 *data, __u32 len, __s32 min_q, __s32 max_q) __ksym;

struct suanzi_policy_contract {
    __u32 model_id;
    __u32 model_version;
    __u32 feature_schema_id;
    __u32 opset_id;
    __u32 quant_id;
    __u32 checksum;
    __u16 dim_in;
    __u16 dim_out;
    __u16 dim_hidden;
    __u16 shift;
    __s32 input_min_q;
    __s32 input_max_q;
    __s32 hidden_min_q;
    __s32 hidden_max_q;
    __s32 output_min_q;
    __s32 output_max_q;
    __s32 weight_min_q;
    __s32 weight_max_q;
    __u32 max_linf_q;
    __u32 min_update_ms;
} ;

struct suanzi_policy_meta {
    __u32 active_slot;
    __u32 active_version;
    __u32 expected_feature_schema_id;
    __u32 expected_opset_id;
    __u32 expected_quant_id;
    __u32 reserved;
    __u64 last_commit_ns;
} ;

struct suanzi_policy_output {
    __s32 values[MAX_OUT];
    __u32 used_version;
    __s32 status;
    __u64 ts_ns;
} ;

struct inference_scratch {
    __s32 buffer[MAX_BUF];
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, MAX_WEIGHT * WEIGHT_BANKS);
    __type(key, __u32);
    __type(value, __s32);
} suanzi_w SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, __u32);
} suanzi_w_version SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct inference_scratch);
} suanzi_sc SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, WEIGHT_BANKS);
    __type(key, __u32);
    __type(value, struct suanzi_policy_contract);
} suanzi_contract SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct suanzi_policy_meta);
} suanzi_meta SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, __s32[MAX_DIM]);
} suanzi_input SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct suanzi_policy_output);
} suanzi_output SEC(".maps");

static __always_inline __u32 weight_base(__u32 slot)
{
    return slot * MAX_WEIGHT;
}

static __always_inline int load_weights(__u32 base, __u32 offset, __u32 count, __s32 *dst)
{
    __u32 i;

    for (i = 0; i < count; i++) {
        __u32 key = base + offset + i;
        __s32 *val = bpf_map_lookup_elem(&suanzi_w, &key);
        dst[i] = val ? *val : 0;
    }

    return 0;
}

static __always_inline int suanzi_policy_eval(__s32 *input_map, struct suanzi_policy_output *output_map)
{
    __u32 scratch_key = 0;
    struct inference_scratch *scratch;
    __u32 i;
    int ret;
    __u32 meta_key = 0;
    const struct suanzi_policy_meta *meta;
    const struct suanzi_policy_contract *contract;

    scratch = bpf_map_lookup_elem(&suanzi_sc, &scratch_key);
    if (!scratch)
        return -1;

    meta = bpf_map_lookup_elem(&suanzi_meta, &meta_key);
    if (!meta)
        return -22;
    contract = bpf_map_lookup_elem(&suanzi_contract, &meta->active_slot);
    if (!contract)
        return -22;
    if (contract->feature_schema_id != meta->expected_feature_schema_id)
        return -22;
    if (contract->opset_id != meta->expected_opset_id)
        return -22;
    if (contract->quant_id != meta->expected_quant_id)
        return -22;
    if (contract->model_version != meta->active_version)
        return -22;
    if (contract->dim_in > MAX_DIM || contract->dim_out > MAX_DIM)
        return -22;
    if (contract->dim_hidden > MAX_DIM)
        return -22;
    if (contract->shift != 8)
        return -22;
#pragma unroll
    for (i = 0; i < MAX_DIM; i++)
        scratch->buffer[i] = (input_map && i < contract->dim_in) ? input_map[i] : 0;

    if (contract->dim_hidden > 0) {
#pragma unroll
        for (i = 0; i < MAX_DIM; i++) {
            if (i >= contract->dim_hidden)
                continue;
            __s64 acc = 0;
#pragma unroll
            for (int j = 0; j < MAX_DIM; j++) {
                if (j >= contract->dim_in)
                    continue;
                __u32 off = i * contract->dim_in + j;
                __u32 key = weight_base(meta->active_slot) + off;
                __s32 *w = bpf_map_lookup_elem(&suanzi_w, &key);
                if (w)
                    acc += (__s64)(*w) * (__s64)scratch->buffer[j];
            }
            acc = acc >> 8;
            scratch->buffer[MAX_DIM + i] = (acc > INT_MAX) ? INT_MAX : (acc < INT_MIN) ? INT_MIN : acc;
        }
#pragma unroll
        for (i = 0; i < MAX_DIM; i++) {
            if (i >= contract->dim_hidden)
                continue;
            __u32 off = contract->dim_in * contract->dim_hidden + i;
            __u32 key = weight_base(meta->active_slot) + off;
            __s32 *b = bpf_map_lookup_elem(&suanzi_w, &key);
            if (b)
                scratch->buffer[MAX_DIM + i] += *b;
            if (scratch->buffer[MAX_DIM + i] < 0)
                scratch->buffer[MAX_DIM + i] = 0;
        }
#pragma unroll
        for (i = 0; i < MAX_DIM; i++)
            scratch->buffer[i] = scratch->buffer[MAX_DIM + i];
    }

#pragma unroll
    for (i = 0; i < MAX_DIM; i++) {
        if (i >= contract->dim_out)
            continue;
        __s64 acc = 0;
#pragma unroll
        for (int j = 0; j < MAX_DIM; j++) {
            if (j >= (contract->dim_hidden ? contract->dim_hidden : contract->dim_in))
                continue;
            __u32 base_off = contract->dim_in * contract->dim_hidden + contract->dim_hidden;
            if (!contract->dim_hidden)
                base_off = 0;
            __u32 off = base_off + i * (contract->dim_hidden ? contract->dim_hidden : contract->dim_in) + j;
            __u32 key = weight_base(meta->active_slot) + off;
            __s32 *w = bpf_map_lookup_elem(&suanzi_w, &key);
            if (w)
                acc += (__s64)(*w) * (__s64)scratch->buffer[j];
        }
        acc = acc >> 8;
        scratch->buffer[MAX_DIM + i] = (acc > INT_MAX) ? INT_MAX : (acc < INT_MIN) ? INT_MIN : acc;
    }
#pragma unroll
    for (i = 0; i < MAX_DIM; i++) {
        if (i >= contract->dim_out)
            continue;
        __u32 base_off = contract->dim_in * contract->dim_hidden + contract->dim_hidden;
        if (!contract->dim_hidden)
            base_off = contract->dim_in * contract->dim_out;
        if (contract->dim_hidden)
            base_off += contract->dim_out * contract->dim_hidden;
        __u32 off = base_off + i;
        __u32 key = weight_base(meta->active_slot) + off;
        __s32 *b = bpf_map_lookup_elem(&suanzi_w, &key);
        if (b)
            scratch->buffer[MAX_DIM + i] += *b;
    }

    if (output_map) {
        if (contract->output_min_q < contract->output_max_q) {
            ret = bpf_nnos_clamp_s32(&scratch->buffer[MAX_DIM],
                                 contract->dim_out, contract->output_min_q,
                                 contract->output_max_q);
            if (ret < 0)
                return ret;
        }
#pragma unroll
        for (i = 0; i < MAX_DIM; i++)
            output_map->values[i] = (i < contract->dim_out) ? scratch->buffer[MAX_DIM + i] : 0;
        output_map->used_version = meta->active_version;
        output_map->status = 0;
        output_map->ts_ns = bpf_ktime_get_ns();
    }
    return 0;
}

SEC("fentry/schedule")
int suanzi_policy_hook(void *ctx)
{
    __u32 io_key = 0;
    __s32 *input_map;
    struct suanzi_policy_output *output_map;
    int ret;

    input_map = bpf_map_lookup_elem(&suanzi_input, &io_key);
    output_map = bpf_map_lookup_elem(&suanzi_output, &io_key);

    ret = suanzi_policy_eval(input_map, output_map);
    if (ret && output_map) {
        output_map->status = ret;
        output_map->used_version = 0;
        output_map->ts_ns = bpf_ktime_get_ns();
    }
    return 0;
}

char _license[] SEC("license") = "GPL";
