// SPDX-License-Identifier: GPL-2.0
/* TC QoS Classifier - Standalone version (no vmlinux.h dependency) */

#include <linux/types.h>
#include <linux/bpf.h>
#include <linux/pkt_cls.h>

/* BPF map definition macros */
#define __uint(name, val) int (*name)[val]
#define __type(name, val) typeof(val) *name

/* BPF helper 函数声明 */
static void *(*bpf_map_lookup_elem)(void *map, const void *key) = (void *) 1;
static void *(*bpf_ringbuf_reserve)(void *ringbuf, __u64 size, __u64 flags) = (void *) 131;
static void (*bpf_ringbuf_submit)(void *data, __u64 flags) = (void *) 132;
static __u64 (*bpf_ktime_get_ns)(void) = (void *) 5;
static __u32 (*bpf_get_prandom_u32)(void) = (void *) 7;

/* 网络协议定义 */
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

/* 数据结构 */
struct suanzi_model_config {
    __u32 model_id;
    __u32 input_size;
    __u32 output_size;
    __u32 num_layers;
    __u8 quant_format;
    __u8 enabled;
    __u16 version;
};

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
    __s32 features[32];
    __s32 output[8];
    __u32 label;
    __u32 context;
};

struct suanzi_temp_buf {
    __s32 input[64];
    __s32 output[16];
    __u32 in_use;
};

/* BPF Maps */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 4096);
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
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct suanzi_temp_buf);
} temp_buf_map __attribute__((section(".maps"), used));

/* Per-CPU benchmark stats; key is always 0. */
struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct suanzi_bench_stats);
} bench_stats __attribute__((section(".maps"), used));

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 256 * 1024);
} sample_ringbuf __attribute__((section(".maps"), used));

/* 提取网络流特征 */
static __always_inline int extract_flow_features(struct __sk_buff *skb,
                                                  __s32 *features)
{
    void *data = (void *)(long)skb->data;
    void *data_end = (void *)(long)skb->data_end;

    /* 初始化特征 */
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        features[i] = 0;
    }

    /* 检查以太网头 */
    struct ethhdr *eth = data;
    if ((void *)(eth + 1) > data_end)
        return -1;

    /* 只处理 IPv4 */
    __u16 h_proto = bpf_ntohs(eth->h_proto);
    if (h_proto != ETH_P_IP)
        return -1;

    /* 检查 IP 头 */
    struct iphdr *ip = (void *)(eth + 1);
    if ((void *)(ip + 1) > data_end)
        return -1;

    /* 提取特征 */
    features[0] = (__s32)((ip->saddr >> 24) & 0xFF) << 8;
    features[1] = (__s32)((ip->daddr >> 24) & 0xFF) << 8;
    features[2] = (__s32)ip->protocol << 8;

    __u32 pkt_len = skb->len;
    if (pkt_len > 1500)
        pkt_len = 1500;
    features[3] = (__s32)(pkt_len * 256 / 1500);

    /* 提取端口 */
    __u16 src_port = 0, dst_port = 0;

    if (ip->protocol == IPPROTO_TCP) {
        struct tcphdr *tcp = (void *)(ip + 1);
        if ((void *)(tcp + 1) > data_end)
            return 0;
        src_port = bpf_ntohs(tcp->source);
        dst_port = bpf_ntohs(tcp->dest);
    } else if (ip->protocol == IPPROTO_UDP) {
        struct udphdr *udp = (void *)(ip + 1);
        if ((void *)(udp + 1) > data_end)
            return 0;
        src_port = bpf_ntohs(udp->source);
        dst_port = bpf_ntohs(udp->dest);
    }

    features[4] = (__s32)(src_port * 256 / 65535);
    features[5] = (__s32)(dst_port * 256 / 65535);

    /* 对数包长 */
    __u32 log_len = 0;
    __u32 len = pkt_len;
    #pragma unroll
    for (int i = 0; i < 12; i++) {
        if (len > 1) {
            len >>= 1;
            log_len++;
        }
    }
    features[6] = (__s32)log_len << 8;

    /* HTTP/HTTPS 标志 */
    features[7] = ((dst_port == 80 || dst_port == 443) ? 1 : 0) << 8;

    return 0;
}

/* 简化的 MLP 推理 */
static __always_inline int simple_mlp_inference(__s32 *input, __s32 *output)
{
    __u32 key = 0;
    struct suanzi_temp_buf *buf = bpf_map_lookup_elem(&temp_buf_map, &key);
    if (!buf)
        return -1;

    if (buf->in_use)
        return -2;

    buf->in_use = 1;

    /* 复制输入 */
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        buf->input[i] = input[i];
    }

    /* Layer 1: Linear(8, 16) + ReLU */
    __s32 hidden[16];

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        __s64 acc = 0;

        #pragma unroll
        for (int j = 0; j < 8; j++) {
            __u32 w_idx = i * 8 + j;
            __s32 *weight = bpf_map_lookup_elem(&weight_map, &w_idx);
            if (weight) {
                acc += ((__s64)buf->input[j] * (*weight)) >> 8;
            }
        }

        __u32 b_idx = 128 + i;
        __s32 *bias = bpf_map_lookup_elem(&weight_map, &b_idx);
        if (bias) {
            acc += *bias;
        }

        if (acc > 32767)
            acc = 32767;
        if (acc < -32768)
            acc = -32768;

        hidden[i] = (__s32)acc;

        if (hidden[i] < 0)
            hidden[i] = 0;
    }

    /* Layer 2: Linear(16, 2) */
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        __s64 acc = 0;

        #pragma unroll
        for (int j = 0; j < 16; j++) {
            __u32 w_idx = 144 + i * 16 + j;
            __s32 *weight = bpf_map_lookup_elem(&weight_map, &w_idx);
            if (weight) {
                acc += ((__s64)hidden[j] * (*weight)) >> 8;
            }
        }

        __u32 b_idx = 176 + i;
        __s32 *bias = bpf_map_lookup_elem(&weight_map, &b_idx);
        if (bias) {
            acc += *bias;
        }

        if (acc > 32767)
            acc = 32767;
        if (acc < -32768)
            acc = -32768;

        output[i] = (__s32)acc;
    }

    buf->in_use = 0;
    return 0;
}

/* TC 分类器主程序 */
__attribute__((section("tc"), used))
int tc_qos_classifier(struct __sk_buff *skb)
{
    __s32 features[8];
    __s32 output[2];
    __u32 model_id = 1;
    int ret;
    __u32 key0 = 0;
    __u64 t0, t1, dt;

    /* 提取特征 */
    ret = extract_flow_features(skb, features);
    if (ret < 0)
        return TC_ACT_OK;

    /* 执行推理 */
    t0 = bpf_ktime_get_ns();
    ret = simple_mlp_inference(features, output);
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
    if (ret < 0)
        return TC_ACT_OK;

    /* 设置优先级 */
    if (output[1] > output[0]) {
        skb->priority = 1;
        skb->mark = 0x100;
    } else {
        skb->priority = 0;
        skb->mark = 0x200;
    }

    /* 更新统计 */
    struct suanzi_stats *stats = bpf_map_lookup_elem(&stats_map, &model_id);
    if (stats) {
        __sync_fetch_and_add(&stats->inference_count, 1);
    }

    /* 采样数据 */
    if ((bpf_get_prandom_u32() % 1000) == 0) {
        struct suanzi_sample *sample;

        sample = bpf_ringbuf_reserve(&sample_ringbuf,
                                     sizeof(*sample), 0);
        if (sample) {
            sample->timestamp = bpf_ktime_get_ns();
            sample->model_id = model_id;

            #pragma unroll
            for (int i = 0; i < 8; i++) {
                sample->features[i] = features[i];
            }

            sample->output[0] = output[0];
            sample->output[1] = output[1];
            sample->label = (output[1] > output[0]) ? 1 : 0;

            bpf_ringbuf_submit(sample, 0);
        }
    }

    return TC_ACT_OK;
}

char _license[] __attribute__((section("license"), used)) = "GPL";
