// SPDX-License-Identifier: GPL-2.0
/* TC QoS Classifier - Ultra-simple version for verifier compliance */

#include <linux/types.h>
#include <linux/bpf.h>
#include <linux/pkt_cls.h>

/* BPF map definition macros */
#define __uint(name, val) int (*name)[val]
#define __type(name, val) typeof(val) *name

/* BPF helper functions */
static void *(*bpf_map_lookup_elem)(void *map, const void *key) = (void *) 1;
static void *(*bpf_ringbuf_reserve)(void *ringbuf, __u64 size, __u64 flags) = (void *) 131;
static void (*bpf_ringbuf_submit)(void *data, __u64 flags) = (void *) 132;
static __u64 (*bpf_ktime_get_ns)(void) = (void *) 5;
static __u32 (*bpf_get_prandom_u32)(void) = (void *) 7;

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

struct tcphdr {
    __be16 source;
    __be16 dest;
    __u32 seq;
    __u32 ack_seq;
    __u16 res1:4, doff:4, fin:1, syn:1, rst:1, psh:1, ack:1, urg:1, ece:1, cwr:1;
    __be16 window;
    __u16 check;
    __be16 urg_ptr;
} __attribute__((packed));

struct udphdr {
    __be16 source;
    __be16 dest;
    __be16 len;
    __u16 check;
} __attribute__((packed));

/* Data structures */
struct suanzi_stats {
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

/* BPF Maps - Simplified */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 64);
    __type(key, __u32);
    __type(value, __s32);
} weight_map __attribute__((section(".maps"), used));

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_HASH);
    __uint(max_entries, 8);
    __type(key, __u32);
    __type(value, struct suanzi_stats);
} stats_map __attribute__((section(".maps"), used));

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 256 * 1024);
} sample_ringbuf __attribute__((section(".maps"), used));

/* Extract network flow features - simplified */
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

    /* Extract basic features */
    features[0] = (__s32)((ip->saddr >> 24) & 0xFF) << 8;
    features[1] = (__s32)((ip->daddr >> 24) & 0xFF) << 8;
    features[2] = (__s32)ip->protocol << 8;

    __u32 pkt_len = skb->len;
    if (pkt_len > 1500)
        pkt_len = 1500;
    features[3] = (__s32)(pkt_len * 256 / 1500);

    return 0;
}

/* Ultra-simple inference: 4 inputs -> 2 outputs (no hidden layer) */
static __always_inline int simple_inference(__s32 *input, __s32 *output)
{
    __s64 acc0 = 0, acc1 = 0;

    /* Output 0: weighted sum of inputs */
    for (int i = 0; i < 4; i++) {
        __u32 w_idx = i;
        __s32 *weight = bpf_map_lookup_elem(&weight_map, &w_idx);
        if (weight) {
            acc0 += ((__s64)input[i] * (*weight)) >> 8;
        }
    }

    /* Output 1: weighted sum with different weights */
    for (int i = 0; i < 4; i++) {
        __u32 w_idx = 4 + i;
        __s32 *weight = bpf_map_lookup_elem(&weight_map, &w_idx);
        if (weight) {
            acc1 += ((__s64)input[i] * (*weight)) >> 8;
        }
    }

    /* Add bias */
    __u32 b0_idx = 8;
    __s32 *bias0 = bpf_map_lookup_elem(&weight_map, &b0_idx);
    if (bias0)
        acc0 += *bias0;

    __u32 b1_idx = 9;
    __s32 *bias1 = bpf_map_lookup_elem(&weight_map, &b1_idx);
    if (bias1)
        acc1 += *bias1;

    /* Clamp */
    if (acc0 > 32767) acc0 = 32767;
    if (acc0 < -32768) acc0 = -32768;
    if (acc1 > 32767) acc1 = 32767;
    if (acc1 < -32768) acc1 = -32768;

    output[0] = (__s32)acc0;
    output[1] = (__s32)acc1;

    return 0;
}

/* TC classifier main program */
__attribute__((section("tc"), used))
int tc_qos_classifier(struct __sk_buff *skb)
{
    __s32 features[4];
    __s32 output[2];
    __u32 model_id = 1;
    int ret;

    /* Extract features */
    ret = extract_flow_features(skb, features);
    if (ret < 0)
        return TC_ACT_OK;

    /* Execute inference */
    ret = simple_inference(features, output);
    if (ret < 0)
        return TC_ACT_OK;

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

char _license[] __attribute__((section("license"), used)) = "GPL";
