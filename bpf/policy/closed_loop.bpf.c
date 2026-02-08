// SPDX-License-Identifier: GPL-2.0
/*
 * Suanzi eBPF closed-loop demo:
 * - run MLP inference in eBPF using NNOS kfuncs
 * - emit (x, label, y_hat) samples via a ringbuf map
 * - userspace trains and updates weights with value-only map updates
 */

#include <linux/types.h>
#include <linux/bpf.h>
#include <linux/pkt_cls.h>
#include <bpf/bpf_helpers.h>

/* NNOS kfuncs provided by the kernel (see drivers/suanzi/include/nnos.h). */
typedef int nnos_qfmt_t;
#define NNOS_QFMT_Q8_8   0
#define NNOS_QFMT_Q16_16 2

extern int bpf_nnos_linear(__u32 in_dim, __u32 out_dim,
                           __s32 *input_output_buf, __u32 buf_size,
                           __s32 *weights_buf) __ksym;
/* Keep non-linear ops in BPF to avoid qfmt/type confusion. */

/* Model shape bounds (verifier-friendly). */
#ifndef MAX_LAYERS
#define MAX_LAYERS 4
#endif
#ifndef MAX_DIM
#define MAX_DIM 64
#endif

/* Default input dims for synthetic features. */
#ifndef DIM_IN
#define DIM_IN 4
#endif

#define WEIGHT_BANKS 2
#define MAX_WEIGHT (MAX_LAYERS * (MAX_DIM * MAX_DIM + MAX_DIM))
#define SHADOW_INVALID 0x7fffffff

#define LAYOUT_MAGIC 0x53555A4C
#define LAYOUT_VERSION 1

#define ACT_NONE  0
#define ACT_RELU  1
#define ACT_CLAMP 2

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
};

struct suanzi_policy_meta {
    __u32 active_slot;
    __u32 active_version;
    __u32 expected_feature_schema_id;
    __u32 expected_opset_id;
    __u32 expected_quant_id;
    __u32 shadow_rate;
    __u32 shadow_slot;
    __u32 prev_slot;
    __u64 shadow_counter;
    __u64 last_commit_ns;
    __u64 guard_until_ns;
    __u64 cooldown_until_ns;
};

struct suanzi_policy_output {
    __s32 values[MAX_DIM];
    __u32 used_version;
    __s32 status;
    __u64 ts_ns;
};

/* Match userspace/tools/ringbuf_reader.c */
struct suanzi_sample {
	__u64 timestamp;
	__u32 model_id;
	__s32 features[8];
	__s32 output[2];
	__u32 label;
	__u32 context;
};

struct inference_scratch {
    __s32 in[MAX_DIM];
    __s32 out[MAX_DIM];
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, MAX_WEIGHT * WEIGHT_BANKS);
    __type(key, __u32);
    __type(value, __s32);
} suanzi_w SEC(".maps");

struct suanzi_layer_desc {
    __u32 w_off;
    __u32 b_off;
    __u16 dim_in;
    __u16 dim_out;
    __u16 act;
    __u16 reserved;
};

struct suanzi_layout {
    __u32 magic;
    __u16 version;
    __u16 num_layers;
    __u32 total_elems;
    struct suanzi_layer_desc layers[MAX_LAYERS];
} __attribute__((aligned(8)));

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, WEIGHT_BANKS);
    __type(key, __u32);
    __type(value, struct suanzi_layout);
} suanzi_layout SEC(".maps");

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
    __type(value, struct suanzi_policy_output);
} suanzi_output SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct inference_scratch);
} suanzi_sc SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 1 << 22);
} suanzi_samples SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, __u64);
} suanzi_last_sample_ns SEC(".maps");

static __always_inline __u32 weight_base(__u32 slot)
{
    return slot * MAX_WEIGHT;
}

static __always_inline int validate_layout(const struct suanzi_layout *layout,
                                           const struct suanzi_policy_contract *contract)
{
    __u16 prev_out = 0;
    __u32 num_layers;

    if (!layout)
        return -22;
    if (layout->magic != LAYOUT_MAGIC || layout->version != LAYOUT_VERSION)
        return -22;
    num_layers = layout->num_layers;
    if (num_layers == 0)
        return -22;
    if (num_layers > MAX_LAYERS)
        return -22;
    if (layout->total_elems == 0 || layout->total_elems > MAX_WEIGHT)
        return -22;
    if (contract->shift > 30)
        return -22;

#pragma clang loop unroll(disable)
    for (__u32 i = 0; i < MAX_LAYERS; i++) {
        const struct suanzi_layer_desc *layer;
        __u32 w_size;
        __u32 b_size;

        if (i >= num_layers)
            break;
        layer = &layout->layers[i];

        if (layer->dim_in == 0 || layer->dim_out == 0)
            return -22;
        if (layer->dim_in > MAX_DIM || layer->dim_out > MAX_DIM)
            return -22;
        if (i > 0 && layer->dim_in != prev_out)
            return -22;
        if (layer->act > ACT_CLAMP)
            return -22;

        w_size = (__u32)layer->dim_in * (__u32)layer->dim_out;
        b_size = (__u32)layer->dim_out;
        if (layer->w_off + w_size > layout->total_elems)
            return -22;
        if (layer->b_off + b_size > layout->total_elems)
            return -22;

        prev_out = layer->dim_out;
    }

    if (contract->dim_in && contract->dim_in != layout->layers[0].dim_in)
        return -22;
    if (contract->dim_out && contract->dim_out != prev_out)
        return -22;

    return 0;
}

static __always_inline void apply_activation(__s32 *vec,
                                             __u16 act,
                                             __u16 dim,
                                             const struct suanzi_policy_contract *contract,
                                             int is_last)
{
    __s32 min_q = contract->hidden_min_q;
    __s32 max_q = contract->hidden_max_q;

    if (is_last) {
        min_q = contract->output_min_q;
        max_q = contract->output_max_q;
    }

    if (act == ACT_NONE)
        return;

#pragma clang loop unroll(disable)
    for (__u32 i = 0; i < MAX_DIM; i++) {
        if (i >= dim)
            continue;
        if (act == ACT_RELU) {
            if (vec[i] < 0)
                vec[i] = 0;
        } else if (act == ACT_CLAMP) {
            if (vec[i] < min_q)
                vec[i] = min_q;
            if (vec[i] > max_q)
                vec[i] = max_q;
        }
    }
}

static __always_inline int infer_layout(struct inference_scratch *sc,
                                        const struct suanzi_layout *layout,
                                        const struct suanzi_policy_contract *contract,
                                        __u32 slot,
                                        const __s32 *features,
                                        __s32 *out)
{
    __u32 base = weight_base(slot);
    __u16 num_layers = layout->num_layers;
    __u16 input_dim = layout->layers[0].dim_in;
    __u32 shift = contract->shift;

#pragma clang loop unroll(disable)
    for (__u32 i = 0; i < MAX_DIM; i++)
        sc->in[i] = (i < DIM_IN && i < input_dim) ? features[i] : 0;

#pragma clang loop unroll(disable)
    for (__u32 li = 0; li < MAX_LAYERS; li++) {
        const struct suanzi_layer_desc *layer;
        __u16 dim_in;
        __u16 dim_out;
        __u32 w_off;
        __u32 b_off;
        int is_last;

        if (li >= num_layers)
            break;
        layer = &layout->layers[li];
        dim_in = layer->dim_in;
        dim_out = layer->dim_out;
        w_off = layer->w_off;
        b_off = layer->b_off;
        is_last = (li + 1) == num_layers;

#pragma clang loop unroll(disable)
        for (__u32 o = 0; o < MAX_DIM; o++) {
            __s64 acc = 0;
            __s32 bias = 0;
            if (o >= dim_out) {
                sc->out[o] = 0;
                continue;
            }

#pragma clang loop unroll(disable)
            for (__u32 j = 0; j < MAX_DIM; j++) {
                __u32 idx;
                __s32 *w;
                if (j >= dim_in)
                    break;
                idx = base + w_off + (o * dim_in) + j;
                w = bpf_map_lookup_elem(&suanzi_w, &idx);
                if (w)
                    acc += (__s64)(*w) * (__s64)sc->in[j];
            }
            acc = acc >> shift;

            {
                __u32 b_idx = base + b_off + o;
                __s32 *b = bpf_map_lookup_elem(&suanzi_w, &b_idx);
                if (b)
                    bias = *b;
            }
            acc += bias;

            if (acc > 2147483647)
                acc = 2147483647;
            if (acc < -2147483648LL)
                acc = -2147483648LL;
            sc->out[o] = (__s32)acc;
        }

        apply_activation(sc->out, layer->act, dim_out, contract, is_last);

        if (!is_last) {
#pragma clang loop unroll(disable)
            for (__u32 j = 0; j < MAX_DIM; j++)
                sc->in[j] = (j < dim_out) ? sc->out[j] : 0;
        }
    }

#pragma clang loop unroll(disable)
    for (__u32 i = 0; i < MAX_DIM; i++)
        out[i] = sc->out[i];

    return 0;
}

static __always_inline __u32 make_label(const __s32 *x)
{
    /* Synthetic binary label: y = (x0 + x1 - x2) > 0 */
    __s64 s = (__s64)x[0] + (__s64)x[1] - (__s64)x[2];
    return s > 0 ? 1 : 0;
}

SEC("tc")
int suanzi_closed_loop(struct __sk_buff *skb)
{
	(void)skb;
	__u32 key0 = 0;
    struct inference_scratch *sc;
    struct suanzi_policy_meta *meta;
    const struct suanzi_policy_contract *contract;
    const struct suanzi_layout *layout;
    struct suanzi_layout layout_local;
    struct suanzi_layout shadow_layout_local;
    struct suanzi_policy_output *out;
    struct suanzi_sample *sample;
    __u32 slot;
    int ret;
    __s32 y_old0 = 0;
    __s32 y_new0 = SHADOW_INVALID;

    sc = bpf_map_lookup_elem(&suanzi_sc, &key0);
    if (!sc)
        return 0;
    meta = bpf_map_lookup_elem(&suanzi_meta, &key0);
    if (!meta)
        return 0;

    slot = meta->active_slot & 1;
    contract = bpf_map_lookup_elem(&suanzi_contract, &slot);
    if (!contract)
        return 0;
    layout = bpf_map_lookup_elem(&suanzi_layout, &slot);
    if (!layout)
        return 0;
    __builtin_memcpy(&layout_local, layout, sizeof(layout_local));
    if (validate_layout(&layout_local, contract))
        return 0;

    out = bpf_map_lookup_elem(&suanzi_output, &key0);
    if (!out)
        return 0;

    /* Rate-limit sample emission (avoid flooding ringbuf). */
    __u64 now = bpf_ktime_get_ns();
    __u64 *last = bpf_map_lookup_elem(&suanzi_last_sample_ns, &key0);
    if (last && now - *last < 5 * 1000 * 1000)
        return 0;
    if (last)
        *last = now;

    sample = bpf_ringbuf_reserve(&suanzi_samples, sizeof(*sample), 0);
    if (!sample)
        return 0;
    __builtin_memset(sample, 0, sizeof(*sample));
    sample->timestamp = now;
    sample->model_id = contract->model_id;

    __u32 r = bpf_get_prandom_u32();
    sample->features[0] = (__s32)((r & 0x3ff) - 512);
    sample->features[1] = (__s32)(((r >> 10) & 0x3ff) - 512);
    sample->features[2] = (__s32)(((r >> 20) & 0x3ff) - 512);
    sample->features[3] = (__s32)((bpf_get_smp_processor_id() & 0xff) << 2);
    sample->label = make_label(sample->features);
    sample->context = 0;

    ret = infer_layout(sc, &layout_local, contract, slot, sample->features, sc->out);
    if (ret)
        goto out_err;

    y_old0 = sc->out[0];
    out->values[0] = y_old0;
    sample->output[0] = y_old0;
    sample->output[1] = SHADOW_INVALID;

    if (meta->shadow_rate > 0) {
        __u64 rate = meta->shadow_rate;
        __u64 cnt = meta->shadow_counter + 1;
        int do_shadow = 0;

        if (rate <= 1) {
            do_shadow = 1;
        } else if (cnt >= rate) {
            do_shadow = 1;
            cnt = 0;
        }
        meta->shadow_counter = cnt;

        if (do_shadow) {
            __u32 shadow_slot = meta->shadow_slot & 1;
            if (shadow_slot != slot) {
                const struct suanzi_policy_contract *shadow_contract;

                shadow_contract = bpf_map_lookup_elem(&suanzi_contract, &shadow_slot);
                layout = bpf_map_lookup_elem(&suanzi_layout, &shadow_slot);
                if (shadow_contract && layout) {
                    __builtin_memcpy(&shadow_layout_local, layout, sizeof(shadow_layout_local));
                }
                if (shadow_contract && layout && !validate_layout(&shadow_layout_local, shadow_contract)) {
                    ret = infer_layout(sc, &shadow_layout_local, shadow_contract, shadow_slot, sample->features, sc->out);
                    if (!ret) {
                        y_new0 = sc->out[0];
                        sample->output[1] = y_new0;
                    }
                }
            }
        }
    }
    out->used_version = meta->active_version;
    out->status = 0;
	out->ts_ns = now;

    bpf_ringbuf_submit(sample, 0);
    return 0;

out_err:
    out->status = ret;
    out->used_version = 0;
    out->ts_ns = now;
    bpf_ringbuf_discard(sample, 0);
    return 0;
}

char _license[] SEC("license") = "GPL";
