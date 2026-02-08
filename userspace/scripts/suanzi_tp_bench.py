#!/usr/bin/env python3
"""Suanzi raw tracepoint benchmark for MLP 4->8->1 (pure eBPF).

Attaches to sched_switch and runs inference when next->pid matches target_pid.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
USERSPACE = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(USERSPACE))

from suanzi.maps import get_map_fd, get_map_value_size, get_map_max_entries, map_lookup, map_lookup_percpu, map_update


def sh(cmd: list[str], *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
	return subprocess.run(cmd, check=check, text=True, stdout=subprocess.PIPE if capture else None)


def build_bpf() -> None:
	sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"], check=True)


def ensure_bpffs() -> None:
	sh(["sudo", "mount", "-t", "bpf", "bpf", "/sys/fs/bpf"], check=False)


def load_autoattach(obj: Path, pin_dir: Path) -> None:
	ensure_bpffs()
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


def maybe_init_weights(pin_dir: Path) -> None:
	fd = get_map_fd(pin_dir / "weight_map")
	# Same MLP 4->8->1 weights as TC bench.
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


def read_state(pin_dir: Path) -> tuple[int, int]:
	fd = get_map_fd(pin_dir / "bench_state")
	value_size = get_map_value_size(fd)
	raw = map_lookup(fd, struct.pack("<I", 0), value_size)
	if not raw:
		return (0, 0)
	last_ts, last_ver = struct.unpack("<QI", raw[:12])
	return int(last_ts), int(last_ver)


def start_sched_worker(duration: float) -> tuple[threading.Thread, int]:
	"""Start a worker that yields for `duration` seconds."""
	ready = threading.Event()
	pid_holder = {"tid": 0}

	def worker() -> None:
		pid_holder["tid"] = threading.get_native_id()
		ready.set()
		end = time.time() + duration
		while time.time() < end:
			os.sched_yield()

	th = threading.Thread(target=worker, daemon=True)
	th.start()
	ready.wait(1.0)
	return th, int(pid_holder["tid"])


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="Suanzi tracepoint MLP bench")
	ap.add_argument("--duration", type=float, default=1.0)
	ap.add_argument("--prog", choices=["bpfonly", "kfunc"], default="kfunc")
	ap.add_argument("--pin-dir", default="/sys/fs/bpf/suanzi_tp_bench")
	ap.add_argument("--skip-build", action="store_true")
	args = ap.parse_args(argv)

	if not args.skip_build:
		build_bpf()

	obj = ROOT / "drivers" / "suanzi" / "bpf" / "trace" / f"tp_mlp4_8_1_{args.prog}.bpf.o"
	pin_dir = Path(str(args.pin_dir))
	load_autoattach(obj, pin_dir)
	maybe_init_weights(pin_dir)

	# Drive sched_switch and set target pid.
	th, tid = start_sched_worker(float(args.duration))
	set_target_pid(pin_dir, tid)
	set_version(pin_dir, 1)
	th.join(timeout=float(args.duration) + 1.0)

	stats = read_stats(pin_dir)
	hist = read_hist(pin_dir)
	p50 = hist_percentile(hist, 0.50)
	p99 = hist_percentile(hist, 0.99)
	print(
		f"prog={args.prog} count={stats['count']} avg_ns={stats['avg_ns']:.1f} "
		f"p50_ns~{p50} p99_ns~{p99} max_ns={stats['max_ns']} err={stats['err']}"
	)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
