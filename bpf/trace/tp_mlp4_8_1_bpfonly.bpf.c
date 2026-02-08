// SPDX-License-Identifier: GPL-2.0
/* TP_BTF sched_switch: MLP 4->8->1 (pure eBPF). */

#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_core_read.h>
#include <bpf/bpf_tracing.h>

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
	__s32 in[4];
	__s32 hidden[8];
	__s32 out[1];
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
	int i, j;

	sc->in[0] = f0;
	sc->in[1] = f1;
	sc->in[2] = f2;
	sc->in[3] = f3;

	#pragma clang loop unroll(disable)
	for (i = 0; i < 8; i++) {
		__s64 acc = 0;
		#pragma clang loop unroll(disable)
		for (j = 0; j < 4; j++) {
			__u32 w_idx = (__u32)(i * 4 + j);
			acc += (__s64)load_w(w_idx) * (__s64)sc->in[j];
		}
		acc >>= 8;
		acc += (__s64)load_w((__u32)(32 + i));
		if (acc < 0)
			acc = 0;
		if (acc > 2147483647LL)
			acc = 2147483647LL;
		sc->hidden[i] = (__s32)acc;
	}

	{
		__s64 acc = 0;
		#pragma clang loop unroll(disable)
		for (j = 0; j < 8; j++) {
			__u32 w_idx = (__u32)(40 + j);
			acc += (__s64)load_w(w_idx) * (__s64)sc->hidden[j];
		}
		acc >>= 8;
		acc += (__s64)load_w(48);
		if (acc > 2147483647LL)
			acc = 2147483647LL;
		if (acc < -2147483648LL)
			acc = -2147483648LL;
		sc->out[0] = (__s32)acc;
	}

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
	mlp_inference(sc,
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
