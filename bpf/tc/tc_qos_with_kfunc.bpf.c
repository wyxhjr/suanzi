// SPDX-License-Identifier: GPL-2.0
/* TC QoS Classifier - Using actual kfunc calls with per-CPU maps */

#include <linux/types.h>
#include <linux/bpf.h>
#include <linux/pkt_cls.h>
#include <bpf/bpf_helpers.h>

/* Network protocol definitions */
#define ETH_P_IP 0x0800
#define IPPROTO_TCP 6
#define IPPROTO_UDP 17

#define bpf_ntohs(x) __builtin_bswap16(x)

struct ethhdr {
    unsigned char h_dest[6];
    unsigned char h_source[6];
    __be16 h_proto;
} __attribute__((packed));

struct iphdr {
    __u8 ihl:4, version:4;
    __u8 tos;
    __be16 tot_len;
    __be16 id;
    __be16 frag_off;
    __u8 ttl;
    __u8 protocol;
    __u16 check;
    __u32 saddr;
    __u32 daddr;
} __attribute__((packed));

/* NNOS types - must match kernel module */
typedef int nnos_qfmt_t;

#define NNOS_QFMT_Q8_8   0
#define NNOS_QFMT_Q4_12  1
#define NNOS_QFMT_Q16_16 2
#define NNOS_QFMT_FP32   100

/* Extern kfunc declarations - use s32* for verifier compatibility */
extern int bpf_nnos_linear(__u32 in_dim, __u32 out_dim,
                           __s32 *input_output_buf, __u32 buf_size,
                           __s32 *weights_buf) __ksym;

extern int bpf_nnos_relu(__s32 *data, __u32 len_bytes, nnos_qfmt_t qfmt) __ksym;

/* Data structures */
struct suanzi_stats {
    __u64 inference_count;
    __u64 total_latency_ns;
    __u64 max_latency_ns;
    __u64 error_count;
};

/* Benchmark stats (always available; avoids hash pre-population). */
struct suanzi_bench_stats {
	__u64 inference_count;
	__u64 total_latency_ns;
	__u64 max_latency_ns;
	__u64 error_count;
};

struct suanzi_sample {
    __u64 timestamp;
    __u32 model_id;
    __s32 features[8];
    __s32 output[2];
    __u32 label;
    __u32 context;
};

/* Scratch buffer for inference */
struct inference_scratch {
    __s16 buffer[128];  /* input + hidden + output + temp */
    __s16 weights[114]; /* W1(64) + b1(16) + W2(32) + b2(2) */
};

/* BPF Maps */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 256);
    __type(key, __u32);
    __type(value, __s16);
} weight_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_HASH);
    __uint(max_entries, 8);
    __type(key, __u32);
    __type(value, struct suanzi_stats);
} stats_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 256 * 1024);
} sample_ringbuf SEC(".maps");

/* Per-CPU scratch space to avoid stack overflow */
struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct inference_scratch);
} scratch_map SEC(".maps");

/* Per-CPU benchmark stats; key is always 0. */
struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct suanzi_bench_stats);
} bench_stats SEC(".maps");

/* Extract network flow features */
static __always_inline int extract_flow_features(struct __sk_buff *skb,
                                                  __s32 *features)
{
    void *data = (void *)(long)skb->data;
    void *data_end = (void *)(long)skb->data_end;

    /* Initialize features */
    features[0] = 0;
    features[1] = 0;
    features[2] = 0;
    features[3] = 0;

    /* Check ethernet header */
    struct ethhdr *eth = data;
    if ((void *)(eth + 1) > data_end)
        return -1;

    /* Only process IPv4 */
    __u16 h_proto = bpf_ntohs(eth->h_proto);
    if (h_proto != ETH_P_IP)
        return -1;

    /* Check IP header */
    struct iphdr *ip = (void *)(eth + 1);
    if ((void *)(ip + 1) > data_end)
        return -1;

    /* Extract basic features (Q8.8 format) */
    features[0] = (__s32)((ip->saddr >> 24) & 0xFF) << 8;
    features[1] = (__s32)((ip->daddr >> 24) & 0xFF) << 8;
    features[2] = (__s32)ip->protocol << 8;

    __u32 pkt_len = skb->len;
    if (pkt_len > 1500)
        pkt_len = 1500;
    features[3] = (__s32)(pkt_len * 256 / 1500);

    return 0;
}

/* Inference using kfunc - uses per-CPU scratch map */
static __always_inline int kfunc_inference(__s32 *input, __s32 *output)
{
    __u32 scratch_key = 0;
    struct inference_scratch *scratch;
    int ret;
    __u32 i;

    /* Get per-CPU scratch buffer */
    scratch = bpf_map_lookup_elem(&scratch_map, &scratch_key);
    if (!scratch)
        return -1;

    /* Copy input to buffer */
    #pragma unroll
    for (i = 0; i < 4; i++) {
        scratch->buffer[i] = (__s16)input[i];
    }

    /* Load weights from map - Layer 1: W1 (4x16) + b1 (16) */
    #pragma unroll
    for (i = 0; i < 80; i++) {  /* 64 + 16 */
        __u32 idx = i;
        __s16 *w = bpf_map_lookup_elem(&weight_map, &idx);
        if (w)
            scratch->weights[i] = *w;
        else
            scratch->weights[i] = 0;
    }

    /* Layer 1: Linear (4 -> 16) using kfunc */
    ret = bpf_nnos_linear(4, 16, (__s32 *)scratch->buffer, sizeof(scratch->buffer),
                          (__s32 *)scratch->weights);
    if (ret < 0)
        return ret;

    /* ReLU activation using kfunc */
    ret = bpf_nnos_relu((__s32 *)&scratch->buffer[4], 16 * sizeof(__s16), NNOS_QFMT_Q8_8);
    if (ret < 0)
        return ret;

    /* Load weights for Layer 2: W2 (16x2) + b2 (2) */
    #pragma unroll
    for (i = 0; i < 34; i++) {  /* 32 + 2 */
        __u32 idx = 80 + i;
        __s16 *w = bpf_map_lookup_elem(&weight_map, &idx);
        if (w)
            scratch->weights[80 + i] = *w;
        else
            scratch->weights[80 + i] = 0;
    }

    /* Copy hidden layer output to input position for layer 2 */
    #pragma unroll
    for (i = 0; i < 16; i++) {
        scratch->buffer[i] = scratch->buffer[4 + i];
    }

    /* Layer 2: Linear (16 -> 2) using kfunc */
    ret = bpf_nnos_linear(16, 2, (__s32 *)scratch->buffer, sizeof(scratch->buffer),
                          (__s32 *)&scratch->weights[80]);
    if (ret < 0)
        return ret;

    /* Copy output */
    output[0] = scratch->buffer[16];
    output[1] = scratch->buffer[17];

    return 0;
}

/* TC classifier main program */
SEC("classifier")
int tc_qos_classifier(struct __sk_buff *skb)
{
    __s32 features[4];
    __s32 output[2];
    __u32 model_id = 1;
    int ret;
    __u32 key0 = 0;
    __u64 t0, t1, dt;

    /* Extract features */
    ret = extract_flow_features(skb, features);
    if (ret < 0)
        return TC_ACT_OK;

    /* Execute inference using kfunc */
    t0 = bpf_ktime_get_ns();
    ret = kfunc_inference(features, output);
    t1 = bpf_ktime_get_ns();
    dt = t1 - t0;
    {
        struct suanzi_bench_stats *bs = bpf_map_lookup_elem(&bench_stats, &key0);
        if (bs) {
            __sync_fetch_and_add(&bs->inference_count, 1);
            __sync_fetch_and_add(&bs->total_latency_ns, dt);
            if (dt > bs->max_latency_ns)
                bs->max_latency_ns = dt;
            if (ret < 0)
                __sync_fetch_and_add(&bs->error_count, 1);
        }
    }
    if (ret < 0) {
        /* Update error count */
        struct suanzi_stats *stats = bpf_map_lookup_elem(&stats_map, &model_id);
        if (stats) {
            __sync_fetch_and_add(&stats->error_count, 1);
        }
        return TC_ACT_OK;
    }

    /* Set priority based on output */
    if (output[1] > output[0]) {
        skb->priority = 1;
        skb->mark = 0x100;
    } else {
        skb->priority = 0;
        skb->mark = 0x200;
    }

    /* Update statistics */
    struct suanzi_stats *stats = bpf_map_lookup_elem(&stats_map, &model_id);
    if (stats) {
        __sync_fetch_and_add(&stats->inference_count, 1);
    }

    /* Sample data (1 in 1000 packets) */
    if ((bpf_get_prandom_u32() % 1000) == 0) {
        struct suanzi_sample *sample;

        sample = bpf_ringbuf_reserve(&sample_ringbuf,
                                     sizeof(*sample), 0);
        if (sample) {
            sample->timestamp = bpf_ktime_get_ns();
            sample->model_id = model_id;

            sample->features[0] = features[0];
            sample->features[1] = features[1];
            sample->features[2] = features[2];
            sample->features[3] = features[3];
            sample->features[4] = 0;
            sample->features[5] = 0;
            sample->features[6] = 0;
            sample->features[7] = 0;

            sample->output[0] = output[0];
            sample->output[1] = output[1];
            sample->label = (output[1] > output[0]) ? 1 : 0;

            bpf_ringbuf_submit(sample, 0);
        }
    }

    return TC_ACT_OK;
}

char _license[] SEC("license") = "GPL";
