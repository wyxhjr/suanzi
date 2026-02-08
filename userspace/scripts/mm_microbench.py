#!/usr/bin/env python3
"""Memory tracepoint microbench (mm_page_alloc): Suanzi vs LiteFlow."""

from __future__ import annotations

import argparse
import csv
import mmap
import os
import re
import struct
import threading
import time
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[4]
USERSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(USERSPACE))

from suanzi.maps import (
	get_map_fd,
	get_map_max_entries,
	get_map_value_size,
	map_lookup_percpu,
	map_update,
)
from train_switch_overhead import ensure_tmp_writable, sh


LITEFLOW = Path("/home/wangyuexiang/liteflow")

LITEFLOW_RE = re.compile(
	r"count=(?P<count>\d+)\s+avg_ns=(?P<avg>\d+)\s+p50_ns=(?P<p50>\d+)\s+"
	r"p99_ns=(?P<p99>\d+)\s+max_ns=(?P<max>\d+)\s+err=(?P<err>\d+)"
)


def build_suanzi_bpf() -> None:
	sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"], check=True)


def load_suanzi_module() -> None:
	mods = sh(["lsmod"], check=True, capture=True).stdout or ""
	if "suanzi_nnos" in mods:
		return
	sh(["sudo", "insmod", str(ROOT / "out" / "drivers" / "suanzi" / "suanzi_nnos.ko")], check=True)


def load_tp_prog(pin_dir: Path) -> None:
	obj = ROOT / "drivers" / "suanzi" / "bpf" / "trace" / "tp_mlp4_8_1_kfunc_mm.bpf.o"
	sh(["sudo", "rm", "-rf", str(pin_dir)], check=False)
	sh(["sudo", "mkdir", "-p", str(pin_dir)], check=True)
	sh([
		"sudo",
		"bpftool",
		"prog",
		"load",
		str(obj),
		str(pin_dir / "prog"),
		"pinmaps",
		str(pin_dir),
		"autoattach",
	], check=True)


def init_tp_weights(pin_dir: Path) -> None:
	fd = get_map_fd(pin_dir / "weight_map")
	w1 = [
		[256, 0, 0, 0],
		[0, 256, 0, 0],
		[0, 0, 256, 0],
		[0, 0, 0, 256],
		[128, 128, 0, 0],
		[0, 128, 128, 0],
		[0, 0, 128, 128],
		[128, 0, 0, 128],
	]
	idx = 0
	for i in range(8):
		for j in range(4):
			map_update(fd, struct.pack("<I", idx), struct.pack("<i", int(w1[i][j])))
			idx += 1
	for i in range(8):
		map_update(fd, struct.pack("<I", 32 + i), struct.pack("<i", 0))
	for i in range(8):
		map_update(fd, struct.pack("<I", 40 + i), struct.pack("<i", 64))
	map_update(fd, struct.pack("<I", 48), struct.pack("<i", 0))


def set_target_pid(pin_dir: Path, pid: int) -> None:
	fd = get_map_fd(pin_dir / "target_pid")
	map_update(fd, struct.pack("<I", 0), struct.pack("<I", int(pid)))


def set_version(pin_dir: Path, version: int) -> None:
	fd = get_map_fd(pin_dir / "version_map")
	map_update(fd, struct.pack("<I", 0), struct.pack("<I", int(version)))


def read_stats(pin_dir: Path) -> dict[str, int | float]:
	fd = get_map_fd(pin_dir / "bench_stats")
	value_size = get_map_value_size(fd)
	raw_list = map_lookup_percpu(fd, struct.pack("<I", 0), value_size)
	if raw_list is None:
		raise RuntimeError("bench_stats lookup failed")
	count = total = max_ns = err = 0
	for raw in raw_list:
		c, s, m, e = struct.unpack("<QQQQ", raw[:32])
		count += int(c)
		total += int(s)
		max_ns = max(max_ns, int(m))
		err += int(e)
	avg = float(total) / float(count) if count else 0.0
	return {"count": count, "avg_ns": avg, "max_ns": max_ns, "err": err}


def read_hist(pin_dir: Path) -> list[int]:
	fd = get_map_fd(pin_dir / "bench_hist")
	value_size = get_map_value_size(fd)
	max_entries = get_map_max_entries(fd)
	buckets = [0] * int(max_entries)
	for i in range(int(max_entries)):
		raw_list = map_lookup_percpu(fd, struct.pack("<I", i), value_size)
		if raw_list is None:
			continue
		s = 0
		for raw in raw_list:
			(sv,) = struct.unpack("<Q", raw[:8])
			s += int(sv)
		buckets[i] = s
	return buckets


def hist_percentile(buckets: list[int], q: float) -> int:
	if not buckets:
		return 0
	total = sum(buckets)
	if total <= 0:
		return 0
	target = int(total * q)
	if target <= 0:
		target = 1
	cum = 0
	for i, c in enumerate(buckets):
		cum += int(c)
		if cum >= target:
			return int(i) << 4
	return (len(buckets) - 1) << 4


def start_mm_worker(duration: float, alloc_kb: int) -> tuple[threading.Thread, int]:
	ready = threading.Event()
	pid_holder = {"tid": 0}
	alloc_size = int(alloc_kb) * 1024

	def worker() -> None:
		pid_holder["tid"] = threading.get_native_id()
		ready.set()
		end = time.time() + duration
		while time.time() < end:
			mm = mmap.mmap(-1, alloc_size, prot=mmap.PROT_READ | mmap.PROT_WRITE)
			mm[0:1] = b"x"
			mm.close()

	th = threading.Thread(target=worker, daemon=True)
	th.start()
	ready.wait(1.0)
	return th, int(pid_holder["tid"])


def liteflow_build() -> None:
	sh(["make", "-C", str(LITEFLOW / "build" / "datapath"), "all"], check=True)
	ksym = str(LITEFLOW / "build" / "datapath" / "Module.symvers")
	sh([
		"make",
		"-C",
		f"/lib/modules/{os.uname().release}/build",
		f"M={str(LITEFLOW / 'bench')}",
		f"KBUILD_EXTRA_SYMBOLS={ksym}",
		"modules",
	], check=True)


def liteflow_setup_mm(target_pid: int) -> None:
	sh(["sudo", "rmmod", "lf_model_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_1"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=False)
	sh(["sudo", "rmmod", "lf_bench_mm"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)

	sh(["sudo", "insmod", str(LITEFLOW / "build" / "datapath" / "lf_kernel.ko")], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_bench_mm.ko"), f"target_pid={target_pid}"], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_model_mlp_1.ko")], check=True)


def liteflow_teardown_mm() -> None:
	sh(["sudo", "rmmod", "lf_model_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_1"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=False)
	sh(["sudo", "rmmod", "lf_bench_mm"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)


def liteflow_read_stats() -> dict[str, int]:
	out = sh(["cat", "/proc/lf_bench_mm"], check=True, capture=True).stdout or ""
	m = LITEFLOW_RE.search(out)
	if not m:
		raise RuntimeError(f"failed to parse liteflow stats: {out!r}")
	return {
		"count": int(m.group("count")),
		"avg_ns": int(m.group("avg")),
		"p50_ns": int(m.group("p50")),
		"p99_ns": int(m.group("p99")),
		"max_ns": int(m.group("max")),
		"err": int(m.group("err")),
	}


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="mm_page_alloc tracepoint microbench")
	ap.add_argument("--runs", type=int, default=5)
	ap.add_argument("--duration", type=float, default=1.0)
	ap.add_argument("--alloc-kb", type=int, default=64)
	ap.add_argument("--out", default=str(Path.home() / "memory_infer.csv"))
	args = ap.parse_args(argv)

	ensure_tmp_writable()
	build_suanzi_bpf()
	load_suanzi_module()
	liteflow_build()

	out_csv = Path(str(args.out))
	out_csv.parent.mkdir(parents=True, exist_ok=True)

	with out_csv.open("w", newline="") as f:
		w = csv.writer(f)
		w.writerow(["run", "system", "avg_ns", "p50_ns", "p99_ns", "max_ns", "err", "count"])

		for i in range(int(args.runs)):
			worker_duration = float(args.duration) * 2.0 + 1.0
			worker, tid = start_mm_worker(worker_duration, int(args.alloc_kb))

			pin_dir = Path("/sys/fs/bpf/suanzi_mm_bench")
			load_tp_prog(pin_dir)
			init_tp_weights(pin_dir)
			set_target_pid(pin_dir, tid)
			set_version(pin_dir, 1)
			time.sleep(float(args.duration))
			stats = read_stats(pin_dir)
			hist = read_hist(pin_dir)
			p50 = hist_percentile(hist, 0.50)
			p99 = hist_percentile(hist, 0.99)
			w.writerow([i, "suanzi", int(stats["avg_ns"]), p50, p99, stats["max_ns"], stats["err"], stats["count"]])

			sh(["sudo", "rm", "-rf", str(pin_dir)], check=False)

			liteflow_setup_mm(tid)
			time.sleep(float(args.duration))
			lf_stats = liteflow_read_stats()
			w.writerow([i, "liteflow", lf_stats["avg_ns"], lf_stats["p50_ns"], lf_stats["p99_ns"], lf_stats["max_ns"], lf_stats["err"], lf_stats["count"]])
			liteflow_teardown_mm()

			worker.join(timeout=worker_duration + 1.0)
			time.sleep(0.2)

	print(str(out_csv))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
