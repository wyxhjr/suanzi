// SPDX-License-Identifier: GPL-2.0
/* TC QoS Classifier - Simplified version that works with verifier */

#include <linux/types.h>
#include <linux/bpf.h>
#include <linux/pkt_cls.h>
#include <bpf/bpf_helpers.h>

/* Network protocol definitions */
#define ETH_P_IP 0x0800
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

/* Data structures */
struct suanzi_stats {
    __u64 inference_count;
    __u64 kfunc_call_count;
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

/* BPF Maps */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 256);
    __type(key, __u32);
    __type(value, __s32);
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

/* Simplified inference using inline code + weight map */
static __always_inline int simple_inference(__s32 *features, __s32 *output)
{
    __s32 hidden[16];
    __s64 acc;
    __u32 i, j;

    /* Layer 1: Linear (4 -> 16) */
    #pragma unroll
    for (i = 0; i < 16; i++) {
        acc = 0;

        /* W1 @ input */
        #pragma unroll
        for (j = 0; j < 4; j++) {
            __u32 w_idx = i * 4 + j;  /* W1[i][j] */
            __s32 *weight = bpf_map_lookup_elem(&weight_map, &w_idx);
            if (weight) {
                acc += ((__s64)features[j] * (*weight)) >> 8;  /* Q8.8 */
            }
        }

        /* Add bias */
        __u32 b_idx = 64 + i;  /* b1[i] */
        __s32 *bias = bpf_map_lookup_elem(&weight_map, &b_idx);
        if (bias) {
            acc += *bias;
        }

        /* ReLU activation */
        hidden[i] = (acc > 0) ? (__s32)acc : 0;
    }

    /* Layer 2: Linear (16 -> 2) */
    #pragma unroll
    for (i = 0; i < 2; i++) {
        acc = 0;

        /* W2 @ hidden */
        #pragma unroll
        for (j = 0; j < 16; j++) {
            __u32 w_idx = 80 + i * 16 + j;  /* W2[i][j] */
            __s32 *weight = bpf_map_lookup_elem(&weight_map, &w_idx);
            if (weight) {
                acc += ((__s64)hidden[j] * (*weight)) >> 8;  /* Q8.8 */
            }
        }

        /* Add bias */
        __u32 b_idx = 112 + i;  /* b2[i] */
        __s32 *bias = bpf_map_lookup_elem(&weight_map, &b_idx);
        if (bias) {
            acc += *bias;
        }

        output[i] = (__s32)acc;
    }

    return 0;
}

/* Extract network flow features */
static __always_inline int extract_features(struct __sk_buff *skb, __s32 *features)
{
    void *data = (void *)(long)skb->data;
    void *data_end = (void *)(long)skb->data_end;

    /* Initialize */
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

    /* Extract features (Q8.8 format) */
    features[0] = (__s32)((ip->saddr >> 24) & 0xFF) << 8;
    features[1] = (__s32)((ip->daddr >> 24) & 0xFF) << 8;
    features[2] = (__s32)ip->protocol << 8;

    __u32 pkt_len = skb->len;
    if (pkt_len > 1500)
        pkt_len = 1500;
    features[3] = (__s32)(pkt_len * 256 / 1500);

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

    /* Extract features */
    ret = extract_features(skb, features);
    if (ret < 0)
        return TC_ACT_OK;

    /* Execute inference */
    ret = simple_inference(features, output);
    if (ret < 0) {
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

    /* Sample data (1 in 100 packets for testing) */
    if ((bpf_get_prandom_u32() % 100) == 0) {
        struct suanzi_sample *sample;

        sample = bpf_ringbuf_reserve(&sample_ringbuf, sizeof(*sample), 0);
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
            sample->context = 0;

            bpf_ringbuf_submit(sample, 0);
        }
    }

    return TC_ACT_OK;
}

char _license[] SEC("license") = "GPL";
