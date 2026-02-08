// SPDX-License-Identifier: GPL-2.0
/* TC QoS Classifier - Using kfunc for inference */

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

/* NNOS types - must match kernel definitions */
enum nnos_qfmt {
    NNOS_QFMT_Q8_8   = 0,
    NNOS_QFMT_Q4_12  = 1,
    NNOS_QFMT_Q16_16 = 2,
};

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
    __s16 features[8];  /* Q8.8 format */
    __s16 output[2];    /* Q8.8 format */
    __u32 label;
    __u32 context;
};

/* Model configuration */
struct model_config {
    __u32 in_dim;
    __u32 out_dim;
    __u32 weight_offset;  /* Offset in weight_map */
    __u32 enabled;
};

/* BPF Maps */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1024);  /* Store weights as s16 (Q8.8) */
    __type(key, __u32);
    __type(value, __s16);
} weight_map __attribute__((section(".maps"), used));

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct model_config);
} config_map __attribute__((section(".maps"), used));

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

/* Per-CPU buffer for inference */
struct inference_buf {
    __s16 input_output[8];  /* Combined buffer: input then output */
    __s16 weights[32];      /* Weights buffer (4 inputs * 2 outputs = 8 weights + bias) */
    __u32 in_use;
};

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct inference_buf);
} inference_buf_map __attribute__((section(".maps"), used));

/* Declare kfunc as function pointers - BPF CO-RE style */
static int (*bpf_nnos_linear)(
    __u32 in_dim,
    __u32 out_dim,
    void *input_output_buf,
    __u32 buf_size,
    void *weights_buf
) = (void *) 200;  /* Placeholder ID, will be resolved by libbpf */

static int (*bpf_nnos_relu)(
    void *data,
    __u32 len_bytes,
    enum nnos_qfmt qfmt
) = (void *) 201;  /* Placeholder ID */

/* Extract network flow features */
static __always_inline int extract_flow_features(struct __sk_buff *skb,
                                                  __s16 *features)
{
    void *data = (void *)(long)skb->data;
    void *data_end = (void *)(long)skb->data_end;

    /* Initialize features to 0 */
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

    /* Extract features in Q8.8 format (multiply by 256) */
    features[0] = (__s16)(((ip->saddr >> 24) & 0xFF));  /* Source IP high byte */
    features[1] = (__s16)(((ip->daddr >> 24) & 0xFF));  /* Dest IP high byte */
    features[2] = (__s16)(ip->protocol);                 /* Protocol */

    __u32 pkt_len = skb->len;
    if (pkt_len > 1500)
        pkt_len = 1500;
    features[3] = (__s16)(pkt_len / 6);  /* Normalized packet length */

    return 0;
}

/* Load weights from map to buffer */
static __always_inline int load_weights(struct inference_buf *buf,
                                        __u32 weight_offset,
                                        __u32 count)
{
    if (count > 32)
        return -1;

    /* Load weights one by one */
    for (__u32 i = 0; i < count && i < 32; i++) {
        __u32 idx = weight_offset + i;
        __s16 *w = bpf_map_lookup_elem(&weight_map, &idx);
        if (!w)
            return -1;
        buf->weights[i] = *w;
    }

    return 0;
}

/* TC classifier main program */
__attribute__((section("tc"), used))
int tc_qos_classifier(struct __sk_buff *skb)
{
    __u32 model_id = 1;
    __u32 buf_key = 0;
    __u32 cfg_key = 0;
    int ret;

    /* Get model configuration */
    struct model_config *cfg = bpf_map_lookup_elem(&config_map, &cfg_key);
    if (!cfg || !cfg->enabled)
        return TC_ACT_OK;

    /* Get per-CPU inference buffer */
    struct inference_buf *buf = bpf_map_lookup_elem(&inference_buf_map, &buf_key);
    if (!buf)
        return TC_ACT_OK;

    if (buf->in_use)
        return TC_ACT_OK;  /* Buffer busy */

    buf->in_use = 1;

    /* Extract features into input buffer */
    ret = extract_flow_features(skb, buf->input_output);
    if (ret < 0) {
        buf->in_use = 0;
        return TC_ACT_OK;
    }

    /* Load weights from map */
    __u32 weight_count = cfg->in_dim * cfg->out_dim + cfg->out_dim;  /* W + bias */
    ret = load_weights(buf, cfg->weight_offset, weight_count);
    if (ret < 0) {
        buf->in_use = 0;
        return TC_ACT_OK;
    }

    /* Call kfunc for linear layer inference
     * input_output buffer layout: [input0, input1, ..., inputN, output0, output1, ..., outputM]
     * The kfunc will read inputs and write outputs to the same buffer
     */
    __u32 buf_size = (cfg->in_dim + cfg->out_dim) * sizeof(__s16);
    ret = bpf_nnos_linear(
        cfg->in_dim,
        cfg->out_dim,
        buf->input_output,
        buf_size,
        buf->weights
    );

    if (ret < 0) {
        /* Inference failed */
        struct suanzi_stats *stats = bpf_map_lookup_elem(&stats_map, &model_id);
        if (stats)
            __sync_fetch_and_add(&stats->error_count, 1);
        buf->in_use = 0;
        return TC_ACT_OK;
    }

    /* Apply ReLU to outputs (in-place) */
    __u32 output_offset = cfg->in_dim;
    __u32 output_bytes = cfg->out_dim * sizeof(__s16);
    ret = bpf_nnos_relu(
        &buf->input_output[output_offset],
        output_bytes,
        NNOS_QFMT_Q8_8
    );

    /* Get outputs (after in_dim elements) */
    __s16 output0 = buf->input_output[cfg->in_dim];
    __s16 output1 = buf->input_output[cfg->in_dim + 1];

    /* Set priority based on output */
    if (output1 > output0) {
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

            /* Copy features (first 4 elements) */
            sample->features[0] = buf->input_output[0];
            sample->features[1] = buf->input_output[1];
            sample->features[2] = buf->input_output[2];
            sample->features[3] = buf->input_output[3];
            sample->features[4] = 0;
            sample->features[5] = 0;
            sample->features[6] = 0;
            sample->features[7] = 0;

            /* Copy outputs */
            sample->output[0] = output0;
            sample->output[1] = output1;
            sample->label = (output1 > output0) ? 1 : 0;

            bpf_ringbuf_submit(sample, 0);
        }
    }

    buf->in_use = 0;
    return TC_ACT_OK;
}

char _license[] __attribute__((section("license"), used)) = "GPL";
