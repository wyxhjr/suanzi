#!/usr/bin/env python3
"""Full pipeline benchmark: Suanzi eBPF vs LiteFlow (end-to-end wall time).

Measures end-to-end time from "start" to "finish" for each framework:
- load/attach datapath
- run inference workload (fixed packet count)
- run training
- perform update/switch

Outputs a CSV with wall time per run.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
USERSPACE = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(USERSPACE))

# Reuse helpers from train_switch_overhead.
from train_switch_overhead import (
	TrainCfg,
	ensure_tmp_writable,
	liteflow_build_snapshots,
	liteflow_compile_snapshots,
	liteflow_generate_snapshot,
	liteflow_infer_microbench,
	liteflow_switch_insmod_snapshot,
	sh,
	train_mlp_4_8_1,
)


def load_suanzi_module() -> None:
	ko = ROOT / "out" / "drivers" / "suanzi" / "suanzi_nnos.ko"
	mods = sh(["lsmod"], check=True, capture=True).stdout or ""
	if "suanzi_nnos" in mods:
		return
	sh(["sudo", "insmod", str(ko)], check=True)


def build_suanzi_bpf() -> None:
	sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"], check=True)


def run_suanzi_infer(count: int, duration: float, prog: str) -> None:
	sh([
		"sudo",
		"python3",
		str(ROOT / "drivers" / "suanzi" / "userspace" / "scripts" / "suanzi_tc_bench.py"),
		"--prog",
		prog,
		"--count",
		str(count),
		"--duration",
		str(duration),
		"--skip-build",
	], check=True)


def suanzi_update_switch(iters: int) -> None:
	sh([
		"sudo",
		"python3",
		str(ROOT / "drivers" / "suanzi" / "userspace" / "scripts" / "suanzi_update_switch_bench.py"),
		"--iters",
		str(int(iters)),
		"--out",
		str(Path.home() / "suanzi_update_switch.csv"),
	], check=True)


def liteflow_build_all() -> None:
	# datapath modules
	sh(["make", "-C", str(Path("/home/wangyuexiang/liteflow") / "build" / "datapath"), "all"], check=True)
	ksym = str(Path("/home/wangyuexiang/liteflow") / "build" / "datapath" / "Module.symvers")
	sh([
		"make",
		"-C",
		f"/lib/modules/{os.uname().release}/build",
		f"M={Path('/home/wangyuexiang/liteflow') / 'bench'}",
		f"KBUILD_EXTRA_SYMBOLS={ksym}",
		"modules",
	], check=True)


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="Full pipeline end-to-end benchmark")
	ap.add_argument("--runs", type=int, default=3)
	ap.add_argument("--infer-count", type=int, default=200000)
	ap.add_argument("--infer-duration", type=float, default=1.0)
	ap.add_argument("--train-n", type=int, default=50000)
	ap.add_argument("--train-steps", type=int, default=50)
	ap.add_argument("--train-lr", type=float, default=0.01)
	ap.add_argument("--out", default=str(Path.home() / "full_pipeline_overhead.csv"))
	args = ap.parse_args(argv)

	ensure_tmp_writable()
	build_suanzi_bpf()
	load_suanzi_module()
	liteflow_build_all()

	# Ensure snapshot model 1 exists (baseline for switching).
	if not (Path("/home/wangyuexiang/liteflow") / "script" / "lf_model_1.c").exists():
		liteflow_generate_snapshot(1)
		liteflow_compile_snapshots()

	out_csv = Path(str(args.out))
	out_csv.parent.mkdir(parents=True, exist_ok=True)

	with out_csv.open("w", newline="") as f:
		w = csv.writer(f)
		w.writerow([
			"run",
			"suanzi_total_ns",
			"liteflow_total_ns",
		])

		for i in range(int(args.runs)):
			# Suanzi full pipeline
			st = time.perf_counter_ns()
			run_suanzi_infer(int(args.infer_count), float(args.infer_duration), "mlp4_8_1_kfunc")
			train_mlp_4_8_1(TrainCfg(n=int(args.train_n), steps=int(args.train_steps), lr=float(args.train_lr), seed=777 + i))
			suanzi_update_switch(iters=20)
			et = time.perf_counter_ns()
			suanzi_total = et - st

			# LiteFlow full pipeline
			st = time.perf_counter_ns()
			liteflow_infer_microbench(int(args.infer_count))
			train_mlp_4_8_1(TrainCfg(n=int(args.train_n), steps=int(args.train_steps), lr=float(args.train_lr), seed=999 + i))
			liteflow_generate_snapshot(2)
			liteflow_compile_snapshots()
			liteflow_switch_insmod_snapshot()
			et = time.perf_counter_ns()
			liteflow_total = et - st

			w.writerow([i, suanzi_total, liteflow_total])
			time.sleep(0.2)

	print(str(out_csv))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
