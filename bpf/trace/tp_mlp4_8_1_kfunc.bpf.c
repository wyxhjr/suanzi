// SPDX-License-Identifier: GPL-2.0
/* TP_BTF sched_switch: MLP 4->8->1 using NNOS kfunc. */

#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_core_read.h>
#include <bpf/bpf_tracing.h>

extern int bpf_nnos_linear(__u32 in_dim, __u32 out_dim,
			   __s32 *input_output_buf, __u32 buf_size,
			   __s32 *weights_buf) __ksym;

struct suanzi_bench_stats {
	__u64 inference_count;
	__u64 total_latency_ns;
	__u64 max_latency_ns;
	__u64 error_count;
};

struct suanzi_bench_state {
	__u64 last_ts_ns;
	__u32 last_version;
};

struct suanzi_scratch {
	__s32 io1[4 + 8];
	__s32 io2[8 + 1];
	__s32 w1[4 * 8];
	__s32 b1[8];
	__s32 w2[8 * 1];
	__s32 b2[1];
};

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 128);
	__type(key, __u32);
	__type(value, __s32);
} weight_map SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, __u32);
} target_pid SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, __u32);
} version_map SEC(".maps");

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

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 256);
	__type(key, __u32);
	__type(value, __u64);
} bench_hist SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct suanzi_bench_state);
} bench_state SEC(".maps");

static __always_inline __s32 load_w(__u32 idx)
{
	__s32 *v = bpf_map_lookup_elem(&weight_map, &idx);
	return v ? *v : 0;
}

static __always_inline int mlp_inference(struct suanzi_scratch *sc, __s32 f0, __s32 f1, __s32 f2, __s32 f3)
{
	__u32 i;

	/* Load input. */
	sc->io1[0] = f0;
	sc->io1[1] = f1;
	sc->io1[2] = f2;
	sc->io1[3] = f3;

	/* Load weights from map: W1(0..31), b1(32..39), W2(40..47), b2(48). */
	#pragma unroll
	for (i = 0; i < 32; i++)
		sc->w1[i] = load_w(i);
	#pragma unroll
	for (i = 0; i < 8; i++)
		sc->b1[i] = load_w(32 + i);
	#pragma unroll
	for (i = 0; i < 8; i++)
		sc->w2[i] = load_w(40 + i);
	#pragma unroll
	for (i = 0; i < 1; i++)
		sc->b2[i] = load_w(48 + i);

	if (bpf_nnos_linear(4, 8, sc->io1, sizeof(sc->io1), sc->w1) < 0)
		return -1;

	#pragma unroll
	for (i = 0; i < 8; i++) {
		__s32 v = sc->io1[4 + i] + sc->b1[i];
		if (v < 0)
			v = 0;
		sc->io1[4 + i] = v;
	}

	#pragma unroll
	for (i = 0; i < 8; i++)
		sc->io2[i] = sc->io1[4 + i];

	if (bpf_nnos_linear(8, 1, sc->io2, sizeof(sc->io2), sc->w2) < 0)
		return -1;

	sc->io2[8] = sc->io2[8] + sc->b2[0];
	return 0;
}

SEC("tp_btf/sched_switch")
int BPF_PROG(tp_sched_switch, bool preempt, struct task_struct *prev, struct task_struct *next)
{
	__u32 key0 = 0;
	__u32 *pidp = bpf_map_lookup_elem(&target_pid, &key0);
	__u32 want = pidp ? *pidp : 0;
	__u32 pid = 0;
	__u32 nprio = 0;
	__u32 pprio = 0;
	__u32 *verp;
	__u32 version = 0;
	__u64 t0, t1, dt;
	struct suanzi_scratch *sc;
	struct suanzi_bench_stats *bs;
	struct suanzi_bench_state *st;
	int ret;

	if (next) {
		pid = BPF_CORE_READ(next, pid);
		nprio = BPF_CORE_READ(next, prio);
	}
	if (prev)
		pprio = BPF_CORE_READ(prev, prio);
	if (want && pid != want)
		return 0;

	sc = bpf_map_lookup_elem(&scratch_map, &key0);
	if (!sc)
		return 0;

	verp = bpf_map_lookup_elem(&version_map, &key0);
	if (verp)
		version = *verp;

	t0 = bpf_ktime_get_ns();
	ret = mlp_inference(sc,
			     (__s32)(pid & 0xFF) << 8,
			     (__s32)(nprio & 0xFF) << 8,
			     (__s32)(pprio & 0xFF) << 8,
			     (__s32)(preempt ? 1 : 0) << 8);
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

	{
		__u32 b = (__u32)(dt >> 4);
		if (b >= 256)
			b = 255;
		__u64 *hc = bpf_map_lookup_elem(&bench_hist, &b);
		if (hc)
			(*hc)++;
	}

	st = bpf_map_lookup_elem(&bench_state, &key0);
	if (st) {
		st->last_ts_ns = t1;
		st->last_version = version;
	}

	return 0;
}

char _license[] SEC("license") = "GPL";
