// SPDX-License-Identifier: GPL-2.0
/* TC QoS Classifier - MLP (8->16->2) via NNOS kfuncs */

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

/* NNOS types */
typedef int nnos_qfmt_t;
#define NNOS_QFMT_Q8_8 0

extern int bpf_nnos_linear(__u32 in_dim, __u32 out_dim,
			   __s32 *input_output_buf, __u32 buf_size,
			   __s32 *weights_buf) __ksym;

struct suanzi_bench_stats {
	__u64 inference_count;
	__u64 total_latency_ns;
	__u64 max_latency_ns;
	__u64 error_count;
};

struct suanzi_scratch {
	/* For layer1 (8->16): [in8][out16] */
	__s32 io1[8 + 16];
	/* For layer2 (16->2): [in16][out2] */
	__s32 io2[16 + 2];

	__s32 w1[8 * 16];
	__s32 b1[16];
	__s32 w2[16 * 2];
	__s32 b2[2];
};

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 512);
	__type(key, __u32);
	__type(value, __s32);
} weight_map SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct suanzi_scratch);
} scratch_map SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct suanzi_bench_stats);
} bench_stats SEC(".maps");

static __always_inline int extract_flow_features(struct __sk_buff *skb, __s32 *features)
{
	void *data = (void *)(long)skb->data;
	void *data_end = (void *)(long)skb->data_end;
	struct ethhdr *eth;
	struct iphdr *ip;
	__u16 h_proto;
	__u32 pkt_len;
	__u16 src_port = 0, dst_port = 0;

	#pragma unroll
	for (int i = 0; i < 8; i++)
		features[i] = 0;

	eth = data;
	if ((void *)(eth + 1) > data_end)
		return -1;

	h_proto = bpf_ntohs(eth->h_proto);
	if (h_proto != ETH_P_IP)
		return -1;

	ip = (void *)(eth + 1);
	if ((void *)(ip + 1) > data_end)
		return -1;

	features[0] = (__s32)((ip->saddr >> 24) & 0xFF) << 8;
	features[1] = (__s32)((ip->daddr >> 24) & 0xFF) << 8;
	features[2] = (__s32)ip->protocol << 8;

	pkt_len = skb->len;
	if (pkt_len > 1500)
		pkt_len = 1500;
	features[3] = (__s32)(pkt_len * 256 / 1500);

	/* Try to read ports for TCP/UDP. */
	if (ip->protocol == 6) {
		struct tcphdr *tcp = (void *)ip + ip->ihl * 4;
		if ((void *)(tcp + 1) <= data_end) {
			src_port = bpf_ntohs(tcp->source);
			dst_port = bpf_ntohs(tcp->dest);
		}
	} else if (ip->protocol == 17) {
		struct udphdr *udp = (void *)ip + ip->ihl * 4;
		if ((void *)(udp + 1) <= data_end) {
			src_port = bpf_ntohs(udp->source);
			dst_port = bpf_ntohs(udp->dest);
		}
	}

	features[4] = (__s32)(src_port * 256 / 65535);
	features[5] = (__s32)(dst_port * 256 / 65535);
	features[6] = (__s32)((pkt_len > 0 ? 1 : 0) << 8);
	features[7] = (__s32)(((dst_port == 80 || dst_port == 443) ? 1 : 0) << 8);

	return 0;
}

static __always_inline int mlp_inference(struct suanzi_scratch *sc, const __s32 *in, __s32 *out)
{
	__u32 i;

	/* Copy input into io1 input region. */
	#pragma unroll
	for (i = 0; i < 8; i++)
		sc->io1[i] = in[i];

	/* Load weights from map: layout matches tc_qos_minimal.
	 * W1: 0..127, b1: 128..143, W2: 144..175, b2: 176..177
	 */
	#pragma unroll
	for (i = 0; i < 128; i++) {
		__u32 idx = i;
		__s32 *v = bpf_map_lookup_elem(&weight_map, &idx);
		sc->w1[i] = v ? *v : 0;
	}
	#pragma unroll
	for (i = 0; i < 16; i++) {
		__u32 idx = 128 + i;
		__s32 *v = bpf_map_lookup_elem(&weight_map, &idx);
		sc->b1[i] = v ? *v : 0;
	}
	#pragma unroll
	for (i = 0; i < 32; i++) {
		__u32 idx = 144 + i;
		__s32 *v = bpf_map_lookup_elem(&weight_map, &idx);
		sc->w2[i] = v ? *v : 0;
	}
	#pragma unroll
	for (i = 0; i < 2; i++) {
		__u32 idx = 176 + i;
		__s32 *v = bpf_map_lookup_elem(&weight_map, &idx);
		sc->b2[i] = v ? *v : 0;
	}

	if (bpf_nnos_linear(8, 16, sc->io1, sizeof(sc->io1), sc->w1) < 0)
		return -1;

	/* Add bias + ReLU on output region (io1[8..23]). */
	#pragma unroll
	for (i = 0; i < 16; i++) {
		__s32 v = sc->io1[8 + i] + sc->b1[i];
		if (v < 0)
			v = 0;
		sc->io1[8 + i] = v;
	}

	/* Prepare io2 input. */
	#pragma unroll
	for (i = 0; i < 16; i++)
		sc->io2[i] = sc->io1[8 + i];

	if (bpf_nnos_linear(16, 2, sc->io2, sizeof(sc->io2), sc->w2) < 0)
		return -1;

	out[0] = sc->io2[16] + sc->b2[0];
	out[1] = sc->io2[17] + sc->b2[1];
	return 0;
}

SEC("classifier")
int tc_qos_classifier(struct __sk_buff *skb)
{
	__u32 key0 = 0;
	struct suanzi_scratch *sc;
	struct suanzi_bench_stats *bs;
	__s32 features[8];
	__s32 output[2];
	__u64 t0, t1, dt;
	int ret;

	ret = extract_flow_features(skb, features);
	if (ret < 0)
		return TC_ACT_OK;

	sc = bpf_map_lookup_elem(&scratch_map, &key0);
	if (!sc)
		return TC_ACT_OK;

	t0 = bpf_ktime_get_ns();
	ret = mlp_inference(sc, features, output);
	t1 = bpf_ktime_get_ns();
	dt = t1 - t0;

	bs = bpf_map_lookup_elem(&bench_stats, &key0);
	if (bs) {
		__sync_fetch_and_add(&bs->inference_count, 1);
		__sync_fetch_and_add(&bs->total_latency_ns, dt);
		if (dt > bs->max_latency_ns)
			bs->max_latency_ns = dt;
		if (ret < 0)
			__sync_fetch_and_add(&bs->error_count, 1);
	}

	if (ret < 0)
		return TC_ACT_OK;

	/* Example action: mark high priority if class 1 wins. */
	if (output[1] > output[0]) {
		skb->priority = 1;
		skb->mark = 0x100;
	} else {
		skb->priority = 0;
		skb->mark = 0x200;
	}

	return TC_ACT_OK;
}

char _license[] SEC("license") = "GPL";
