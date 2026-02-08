#!/usr/bin/env python3
"""Cross-framework tracepoint pipeline benchmark (same hook + same model)."""

from __future__ import annotations

import argparse
import csv
import os
import re
import struct
import time
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[4]
USERSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(USERSPACE))

from suanzi.maps import get_map_fd, get_map_value_size, map_lookup, map_update
from train_switch_overhead import (
	TrainCfg,
	ensure_tmp_writable,
	liteflow_build_snapshots,
	liteflow_compile_snapshots,
	liteflow_generate_snapshot,
	sh,
	train_mlp_4_8_1,
)


def build_suanzi_bpf() -> None:
	sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"], check=True)


def load_suanzi_module() -> None:
	mods = sh(["lsmod"], check=True, capture=True).stdout or ""
	if "suanzi_nnos" in mods:
		return
	sh(["sudo", "insmod", str(ROOT / "out" / "drivers" / "suanzi" / "suanzi_nnos.ko")], check=True)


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


def update_tp_w2(pin_dir: Path, w2_value: int) -> None:
	fd = get_map_fd(pin_dir / "weight_map")
	for i in range(8):
		map_update(fd, struct.pack("<I", 40 + i), struct.pack("<i", int(w2_value)))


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


def start_sched_worker(duration: float) -> tuple[object, int]:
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


def liteflow_tracepoint_setup(target_pid: int) -> None:
	sh(["sudo", "rmmod", "lf_model_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_1"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=False)
	sh(["sudo", "rmmod", "lf_bench_tp"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)

	sh(["sudo", "insmod", str(Path("/home/wangyuexiang/liteflow") / "build" / "datapath" / "lf_kernel.ko")], check=True)
	sh(["sudo", "insmod", str(Path("/home/wangyuexiang/liteflow") / "bench" / "lf_bench_tp.ko"), f"target_pid={target_pid}"], check=True)
	sh(["sudo", "insmod", str(Path("/home/wangyuexiang/liteflow") / "bench" / "lf_model_mlp_1.ko")], check=True)


def liteflow_set_target_pid(pid: int) -> None:
	param = Path("/sys/module/lf_bench_tp/parameters/target_pid")
	if not param.exists():
		return
	param.write_text(f"{int(pid)}", encoding="ascii")


def liteflow_tracepoint_teardown() -> None:
	sh(["sudo", "rmmod", "lf_model_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_1"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=False)
	sh(["sudo", "rmmod", "lf_bench_tp"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)


def liteflow_switch_model2_inplace() -> None:
	"""Insmod snapshot model2 while lf_kernel/bench_tp/model1 are loaded."""
	sh(["sudo", "insmod", str(Path("/home/wangyuexiang/liteflow") / "script" / "lf_model_2.ko")], check=True)


def liteflow_wait_for_uuid(target_uuid: int, start_ns: int, timeout_s: float = 2.0) -> int:
	deadline = time.time() + timeout_s
	while time.time() < deadline:
		out = sh(["cat", "/proc/lf_bench_tp"], check=True, capture=True).stdout or ""
		m = re.search(r"last_uuid=(\-?\d+) last_ts_ns=(\d+)", out)
		if m:
			uuid = int(m.group(1))
			ts = int(m.group(2))
			if uuid == target_uuid and ts >= start_ns:
				return ts - start_ns
			time.sleep(0.01)
	return -1


def suanzi_wait_for_version(pin_dir: Path, target_ver: int, start_ns: int, timeout_s: float = 2.0) -> int:
	deadline = time.time() + timeout_s
	while time.time() < deadline:
		last_ts, last_ver = read_state(pin_dir)
		if last_ver == target_ver and last_ts >= start_ns:
			return last_ts - start_ns
		time.sleep(0.01)
	return -1


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="Tracepoint pipeline benchmark")
	ap.add_argument("--runs", type=int, default=3)
	ap.add_argument("--infer-duration", type=float, default=1.0)
	ap.add_argument("--train-n", type=int, default=20000)
	ap.add_argument("--train-steps", type=int, default=20)
	ap.add_argument("--train-lr", type=float, default=0.01)
	ap.add_argument("--worker-duration", type=float, default=12.0)
	ap.add_argument("--rebuild", action="store_true")
	ap.add_argument("--suanzi-prog", choices=["bpfonly", "kfunc"], default="kfunc")
	ap.add_argument("--out", default=str(Path.home() / "tracepoint_pipeline.csv"))
	args = ap.parse_args(argv)

	ensure_tmp_writable()
	build_suanzi_bpf()
	load_suanzi_module()
	# Build liteflow modules
	sh(["make", "-C", str(Path("/home/wangyuexiang/liteflow") / "build" / "datapath"), "all"], check=True)
	ksym = str(Path("/home/wangyuexiang/liteflow") / "build" / "datapath" / "Module.symvers")
	sh(["make", "-C", f"/lib/modules/{os.uname().release}/build", f"M={Path('/home/wangyuexiang/liteflow') / 'bench'}", f"KBUILD_EXTRA_SYMBOLS={ksym}", "modules"], check=True)

	# Ensure snapshot model 1 exists
	if not (Path("/home/wangyuexiang/liteflow") / "script" / "lf_model_1.c").exists():
		liteflow_generate_snapshot(1)
		liteflow_compile_snapshots()

	out_csv = Path(str(args.out))
	out_csv.parent.mkdir(parents=True, exist_ok=True)

	with out_csv.open("w", newline="") as f:
		w = csv.writer(f)
		w.writerow([
			"run",
			"suanzi_build_ns",
			"suanzi_load_ns",
			"suanzi_infer_ns",
			"suanzi_update_to_infer_ns",
			"suanzi_total_ns",
			"liteflow_build_ns",
			"liteflow_load_ns",
			"liteflow_infer_ns",
			"liteflow_update_to_infer_ns",
			"liteflow_total_ns",
		])

		for i in range(int(args.runs)):
			# Prepare a single worker thread for both frameworks (same PID).
			worker_thread, worker_pid = start_sched_worker(float(args.worker_duration))

			# Suanzi tracepoint pipeline
			pin_dir = Path("/sys/fs/bpf/suanzi_tp_bench")
			s_build = 0
			if args.rebuild:
				bs = time.perf_counter_ns()
				sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "clean"], check=True)
				sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"], check=True)
				be = time.perf_counter_ns()
				s_build = be - bs

			ls0 = time.perf_counter_ns()
			load_tp_prog(pin_dir, str(args.suanzi_prog))
			init_tp_weights(pin_dir)
			set_target_pid(pin_dir, worker_pid)
			set_version(pin_dir, 1)
			ls1 = time.perf_counter_ns()
			s_load = ls1 - ls0

			start = time.perf_counter_ns()
			# Run inference window
			inf_start = time.perf_counter_ns()
			time.sleep(float(args.infer_duration))
			inf_end = time.perf_counter_ns()
			s_infer = inf_end - inf_start
			# Training
			train_mlp_4_8_1(TrainCfg(n=int(args.train_n), steps=int(args.train_steps), lr=float(args.train_lr), seed=1000 + i))
			# Update (weights + version)
			commit_ns = time.perf_counter_ns()
			update_tp_w2(pin_dir, 72 if (i % 2) else 64)
			set_version(pin_dir, 2)
			update_to_infer = suanzi_wait_for_version(pin_dir, 2, commit_ns)
			end = time.perf_counter_ns()
			suanzi_total = end - start

			# LiteFlow tracepoint pipeline
			lf_build = 0
			if args.rebuild:
				bs = time.perf_counter_ns()
				liteflow_generate_snapshot(2)
				liteflow_compile_snapshots()
				be = time.perf_counter_ns()
				lf_build = be - bs
			else:
				# For fairness, still generate/compile model2 for this run.
				bs = time.perf_counter_ns()
				liteflow_generate_snapshot(2)
				liteflow_compile_snapshots()
				be = time.perf_counter_ns()
				lf_build = be - bs

			lf_load_start = time.perf_counter_ns()
			start = time.perf_counter_ns()
			liteflow_tracepoint_setup(worker_pid)
			lf_load_end = time.perf_counter_ns()
			lf_load = lf_load_end - lf_load_start

			# Inference window
			inf_start = time.perf_counter_ns()
			time.sleep(float(args.infer_duration))
			inf_end = time.perf_counter_ns()
			lf_infer = inf_end - inf_start
			train_mlp_4_8_1(TrainCfg(n=int(args.train_n), steps=int(args.train_steps), lr=float(args.train_lr), seed=2000 + i))
			# Snapshot generation + compile + insmod
			commit_ns = time.perf_counter_ns()
			liteflow_switch_model2_inplace()
			update_to_infer_lf = liteflow_wait_for_uuid(2, commit_ns)
			end = time.perf_counter_ns()
			liteflow_total = end - start
			liteflow_tracepoint_teardown()

			worker_thread.join(timeout=float(args.worker_duration) + 1.0)

			w.writerow([
				i,
				s_build,
				s_load,
				s_infer,
				update_to_infer,
				suanzi_total,
				lf_build,
				lf_load,
				lf_infer,
				update_to_infer_lf,
				liteflow_total,
			])
			time.sleep(0.2)

	print(str(out_csv))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
