// SPDX-License-Identifier: GPL-2.0
/* TC QoS classifier using direct kfunc calls via bpf_kfunc_call helper */

#include <linux/bpf.h>
#include <linux/pkt_cls.h>
#include <bpf/bpf_helpers.h>
#include <linux/if_ether.h>
#include <linux/ip.h>
#include <linux/tcp.h>

/* Define kfunc IDs - these will be resolved at load time */
#define KFUNC_bpf_nnos_linear 1
#define KFUNC_bpf_nnos_relu 2

/* Weight map for neural network */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 256);
    __type(key, __u32);
    __type(value, __s32);
} weight_map SEC(".maps");

/* Scratch buffer for inference */
struct inference_scratch {
    __s32 buffer[128];
    __s32 weights[128];
};

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct inference_scratch);
} scratch_map SEC(".maps");

/* Inline implementation of neural network operators */
static __always_inline int inline_linear(__s32 *input, __s32 *output,
                                         __u32 in_dim, __u32 out_dim,
                                         __s32 *weights)
{
    __u32 i, j;

    #pragma unroll
    for (i = 0; i < 16 && i < out_dim; i++) {
        __s64 acc = 0;

        #pragma unroll
        for (j = 0; j < 8 && j < in_dim; j++) {
            __u32 w_idx = i * in_dim + j;
            if (w_idx < 128) {
                acc += ((__s64)input[j] * weights[w_idx]) >> 8;  // Q8.8
            }
        }

        output[i] = (__s32)acc;
    }

    return 0;
}

static __always_inline int inline_relu(__s32 *data, __u32 len)
{
    __u32 i;

    #pragma unroll
    for (i = 0; i < 16 && i < len; i++) {
        if (data[i] < 0)
            data[i] = 0;
    }

    return 0;
}

/* Extract features from packet */
static __always_inline void extract_features(struct __sk_buff *skb, __s32 *features)
{
    void *data_end = (void *)(long)skb->data_end;
    void *data = (void *)(long)skb->data;
    struct ethhdr *eth = data;

    // Default features
    features[0] = 0;  // packet size (Q8.8)
    features[1] = 0;  // protocol
    features[2] = 0;  // src port
    features[3] = 0;  // dst port

    if ((void *)(eth + 1) > data_end)
        return;

    // Feature 0: packet size (normalized to Q8.8)
    __u32 pkt_len = skb->len;
    features[0] = (pkt_len << 8) / 1500;  // Normalize by MTU

    if (eth->h_proto == __constant_htons(ETH_P_IP)) {
        struct iphdr *ip = (void *)(eth + 1);
        if ((void *)(ip + 1) > data_end)
            return;

        // Feature 1: protocol
        features[1] = ip->protocol << 8;  // Q8.8

        if (ip->protocol == IPPROTO_TCP) {
            struct tcphdr *tcp = (void *)(ip + 1);
            if ((void *)(tcp + 1) > data_end)
                return;

            // Feature 2: src port (normalized)
            features[2] = (__bpf_ntohs(tcp->source) << 8) / 65535;

            // Feature 3: dst port (normalized)
            features[3] = (__bpf_ntohs(tcp->dest) << 8) / 65535;
        }
    }
}

/* Simple 2-layer MLP inference: 4 -> 8 -> 2 */
static __always_inline int simple_inference(__s32 *features, __s32 *output)
{
    __u32 scratch_key = 0;
    struct inference_scratch *scratch;
    __s32 hidden[8] = {0};
    __u32 i;

    scratch = bpf_map_lookup_elem(&scratch_map, &scratch_key);
    if (!scratch)
        return -1;

    // Load weights from map
    #pragma unroll
    for (i = 0; i < 64; i++) {
        __u32 key = i;
        __s32 *w = bpf_map_lookup_elem(&weight_map, &key);
        if (w)
            scratch->weights[i] = *w;
    }

    // Layer 1: Linear (4 -> 8)
    inline_linear(features, hidden, 4, 8, scratch->weights);

    // ReLU
    inline_relu(hidden, 8);

    // Layer 2: Linear (8 -> 2)
    inline_linear(hidden, output, 8, 2, &scratch->weights[32]);

    return 0;
}

SEC("classifier")
int tc_qos_classifier(struct __sk_buff *skb)
{
    __s32 features[4];
    __s32 output[2];
    int ret;

    // Extract features from packet
    extract_features(skb, features);

    // Run inference
    ret = simple_inference(features, output);
    if (ret < 0)
        return TC_ACT_OK;

    // Set QoS priority based on output
    // output[0] = low priority score, output[1] = high priority score
    if (output[1] > output[0]) {
        skb->priority = 1;  // High priority
    } else {
        skb->priority = 0;  // Low priority
    }

    return TC_ACT_OK;
}

char _license[] SEC("license") = "GPL";
