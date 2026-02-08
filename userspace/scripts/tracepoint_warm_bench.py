#!/usr/bin/env python3
"""Warm-path update->inference latency benchmark (tracepoint).

Suanzi: no rebuild, no reload; update weights + version only.
LiteFlow: snapshots already compiled; only insmod model2 to switch.
"""

from __future__ import annotations

import argparse
import os
import struct
import time
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[4]
USERSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(USERSPACE))

from suanzi.maps import get_map_fd, get_map_value_size, map_lookup, map_update
from train_switch_overhead import ensure_tmp_writable, liteflow_generate_snapshot, liteflow_compile_snapshots, sh


def build_bpf() -> None:
	sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"], check=True)


def load_tp_prog(pin_dir: Path, prog: str) -> None:
	obj = ROOT / "drivers" / "suanzi" / "bpf" / "trace" / f"tp_mlp4_8_1_{prog}.bpf.o"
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


def init_weights(pin_dir: Path, w2_value: int) -> None:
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
		map_update(fd, struct.pack("<I", 40 + i), struct.pack("<i", int(w2_value)))
	map_update(fd, struct.pack("<I", 48), struct.pack("<i", 0))


def set_target_pid(pin_dir: Path, pid: int) -> None:
	fd = get_map_fd(pin_dir / "target_pid")
	map_update(fd, struct.pack("<I", 0), struct.pack("<I", int(pid)))


def set_version(pin_dir: Path, version: int) -> None:
	fd = get_map_fd(pin_dir / "version_map")
	map_update(fd, struct.pack("<I", 0), struct.pack("<I", int(version)))


def read_state(pin_dir: Path) -> tuple[int, int]:
	fd = get_map_fd(pin_dir / "bench_state")
	val_size = get_map_value_size(fd)
	raw = map_lookup(fd, struct.pack("<I", 0), val_size)
	if not raw:
		return (0, 0)
	last_ts, last_ver = struct.unpack("<QI", raw[:12])
	return int(last_ts), int(last_ver)


def suanzi_wait_for_version(pin_dir: Path, target_ver: int, start_ns: int, timeout_s: float = 2.0) -> int:
	deadline = time.time() + timeout_s
	while time.time() < deadline:
		last_ts, last_ver = read_state(pin_dir)
		if last_ver == target_ver and last_ts >= start_ns:
			return last_ts - start_ns
		time.sleep(0.005)
	return -1


def start_worker(duration: float) -> tuple[object, int]:
	import threading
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


def liteflow_setup_tracepoint(pid: int) -> None:
	sh(["sudo", "rmmod", "lf_model_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_1"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=False)
	sh(["sudo", "rmmod", "lf_bench_tp"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)

	sh(["sudo", "insmod", "/home/wangyuexiang/liteflow/build/datapath/lf_kernel.ko"], check=True)
	sh(["sudo", "insmod", "/home/wangyuexiang/liteflow/bench/lf_bench_tp.ko", f"target_pid={pid}"], check=True)
	sh(["sudo", "insmod", "/home/wangyuexiang/liteflow/bench/lf_model_mlp_1.ko"], check=True)


def liteflow_set_target_pid(pid: int) -> None:
	param = Path("/sys/module/lf_bench_tp/parameters/target_pid")
	if param.exists():
		param.write_text(f"{int(pid)}", encoding="ascii")


def liteflow_wait_for_uuid(target_uuid: int, start_ns: int, timeout_s: float = 2.0) -> int:
	deadline = time.time() + timeout_s
	while time.time() < deadline:
		out = sh(["cat", "/proc/lf_bench_tp"], check=True, capture=True).stdout or ""
		if "last_uuid=" in out and "last_ts_ns=" in out:
			try:
				parts = out.strip().split()
				uuid = int([p for p in parts if p.startswith("last_uuid=")][0].split("=")[1])
				ts = int([p for p in parts if p.startswith("last_ts_ns=")][0].split("=")[1])
				if uuid == target_uuid and ts >= start_ns:
					return ts - start_ns
			except Exception:
				pass
		time.sleep(0.005)
	return -1


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="Tracepoint warm-path update latency")
	ap.add_argument("--runs", type=int, default=10)
	ap.add_argument("--worker-duration", type=float, default=15.0)
	ap.add_argument("--suanzi-prog", choices=["bpfonly", "kfunc"], default="kfunc")
	ap.add_argument("--out", default=str(Path.home() / "tracepoint_warm.csv"))
	args = ap.parse_args(argv)

	ensure_tmp_writable()
	build_bpf()
	# Ensure liteflow snapshot model2 exists and compiled.
	liteflow_generate_snapshot(2)
	liteflow_compile_snapshots()

	# Start worker thread
	worker, pid = start_worker(float(args.worker_duration))

	# Suanzi setup
	pin_dir = Path("/sys/fs/bpf/suanzi_tp_bench")
	load_tp_prog(pin_dir, str(args.suanzi_prog))
	init_weights(pin_dir, 64)
	set_target_pid(pin_dir, pid)
	set_version(pin_dir, 1)

	# LiteFlow setup
	liteflow_setup_tracepoint(pid)

	out_csv = Path(str(args.out))
	out_csv.parent.mkdir(parents=True, exist_ok=True)

	with out_csv.open("w", newline="") as f:
		import csv
		w = csv.writer(f)
		w.writerow(["iter", "suanzi_update_to_infer_ns", "liteflow_update_to_infer_ns"]) 

		for i in range(int(args.runs)):
			# Suanzi warm update
			init_weights(pin_dir, 72 if (i % 2) else 64)
			commit_ns = time.perf_counter_ns()
			set_version(pin_dir, 2 + i)
			su_lat = suanzi_wait_for_version(pin_dir, 2 + i, commit_ns)

			# LiteFlow warm update
			commit_ns = time.perf_counter_ns()
			sh(["sudo", "insmod", "/home/wangyuexiang/liteflow/script/lf_model_2.ko"], check=True)
			lf_lat = liteflow_wait_for_uuid(2, commit_ns)
			# Cleanup model2 to allow re-insertion
			sh(["sudo", "rmmod", "lf_model_2"], check=False)
			liteflow_set_target_pid(pid)

			w.writerow([i, su_lat, lf_lat])
			time.sleep(0.05)

	# Cleanup
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=False)
	sh(["sudo", "rmmod", "lf_bench_tp"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)
	worker.join(timeout=float(args.worker_duration) + 1.0)

	print(str(out_csv))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
