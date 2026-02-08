#!/usr/bin/env python3
"""Measure end-to-end overhead: inference + training + switch.

This script produces a top-tier style report artifact:
- fixed shared model (MLP 4->8->1, Q8.8, ReLU)
- repeated runs
- separate phase timings

Outputs:
- CSV of per-iteration phase timings
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
LITEFLOW = Path("/home/wangyuexiang/liteflow")
USERSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(USERSPACE))


def sh(cmd: list[str], *, check: bool = True, capture: bool = False, cwd: Path | None = None) -> subprocess.CompletedProcess:
	return subprocess.run(
		cmd,
		check=check,
		cwd=str(cwd) if cwd else None,
		text=True,
		stdout=subprocess.PIPE if capture else None,
		stderr=subprocess.STDOUT if capture else None,
	)


def ensure_tmp_writable() -> None:
	"""Ensure /tmp is not accidentally mounted as bpffs."""
	try:
		probe = Path("/tmp/.suanzi_tmp_test")
		probe.write_text("ok", encoding="ascii")
		probe.unlink()
		return
	except OSError:
		pass
	# Best-effort unmount; only do this if /tmp is unwritable.
	sh(["sudo", "umount", "/tmp"], check=False)
	probe = Path("/tmp/.suanzi_tmp_test")
	probe.write_text("ok", encoding="ascii")
	probe.unlink()


@dataclass
class TrainCfg:
	n: int
	steps: int
	lr: float
	seed: int


def train_mlp_4_8_1(cfg: TrainCfg) -> int:
	"""Return training time in ns (synthetic data, fixed compute)."""
	rng = np.random.default_rng(cfg.seed)
	X = rng.integers(low=-128, high=128, size=(cfg.n, 4), dtype=np.int32).astype(np.float32) / 256.0
	y = rng.normal(0.0, 1.0, size=(cfg.n, 1)).astype(np.float32)

	W1 = rng.normal(0.0, 0.1, size=(8, 4)).astype(np.float32)
	b1 = np.zeros((8,), dtype=np.float32)
	W2 = rng.normal(0.0, 0.1, size=(1, 8)).astype(np.float32)
	b2 = np.zeros((1,), dtype=np.float32)

	t0 = time.perf_counter_ns()
	for _ in range(cfg.steps):
		H = X @ W1.T + b1
		H = np.maximum(H, 0.0)
		yhat = H @ W2.T + b2
		err = (yhat - y)
		# MSE gradients
		g_yhat = 2.0 * err / float(cfg.n)
		g_W2 = g_yhat.T @ H
		g_b2 = g_yhat.sum(axis=0)
		g_H = g_yhat @ W2
		g_H[H <= 0.0] = 0.0
		g_W1 = g_H.T @ X
		g_b1 = g_H.sum(axis=0)

		W1 -= cfg.lr * g_W1
		b1 -= cfg.lr * g_b1
		W2 -= cfg.lr * g_W2
		b2 -= cfg.lr * g_b2
	t1 = time.perf_counter_ns()
	return int(t1 - t0)


def suanzi_infer_microbench(count: int, duration: float, prog: str) -> str:
	cp = sh([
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
	], check=True, capture=True)
	return (cp.stdout or "").strip()


def liteflow_infer_microbench(count: int) -> str:
	# Load lf_kernel + bench_nf + model1, send count packets, read /proc.
	sh(["sudo", "rmmod", "lf_model_mlp_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=False)
	sh(["sudo", "rmmod", "lf_bench_nf"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)

	sh(["sudo", "insmod", str(LITEFLOW / "build" / "datapath" / "lf_kernel.ko")], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_bench_nf.ko")], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_model_mlp_1.ko")], check=True)

	sh([
		"python3",
		"-c",
		(
			"import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); payload=b'x'*200; "
			"\nfor _ in range(%d): s.sendto(payload,('127.0.0.1',9))\n"
		)
		% int(count),
	], check=True)
	sh(["python3", "-c", "import time; time.sleep(0.05)"])
	cp = sh(["cat", "/proc/lf_bench"], check=True, capture=True)
	out = (cp.stdout or "").strip()

	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=True)
	sh(["sudo", "rmmod", "lf_bench_nf"], check=True)
	sh(["sudo", "rmmod", "lf_kernel"], check=True)
	return out


def liteflow_switch_insmod() -> int:
	"""Return insmod time (ns) for switching from model1 -> model2."""
	sh(["sudo", "rmmod", "lf_model_mlp_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=False)
	sh(["sudo", "rmmod", "lf_bench_nf"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)

	sh(["sudo", "insmod", str(LITEFLOW / "build" / "datapath" / "lf_kernel.ko")], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_bench_nf.ko")], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_model_mlp_1.ko")], check=True)

	t0 = time.perf_counter_ns()
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_model_mlp_2.ko")], check=True)
	t1 = time.perf_counter_ns()

	# Cleanup.
	sh(["sudo", "rmmod", "lf_model_mlp_2"], check=True)
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=True)
	sh(["sudo", "rmmod", "lf_bench_nf"], check=True)
	sh(["sudo", "rmmod", "lf_kernel"], check=True)
	return int(t1 - t0)


def liteflow_generate_snapshot(model_id: int) -> int:
	"""Generate lf_model_<id>.c using LiteFlow snapshot generator.

	Returns generation time in ns.
	"""
	ensure_tmp_writable()
	venv = Path("/tmp/lfvenv")
	py = venv / "bin" / "python3"
	if not py.exists():
		sh(["python3", "-m", "venv", str(venv)], check=True)
		sh([str(py), "-m", "pip", "install", "-U", "pip", "wheel"], check=True)
		sh([str(py), "-m", "pip", "install", "click", "numpy", "schedule", "jinja2", "tflite==2.1.0"], check=True)

	model = LITEFLOW / "data" / "converted_simple_model.tflite"
	out_dir = LITEFLOW / "script"
	args = [
		str(py),
		str(LITEFLOW / "bin" / "lf_generate_snapshot.py"),
		str(model),
		str(int(model_id)),
		"1",
		str(out_dir),
	]

	t0 = time.perf_counter_ns()
	sh(args, check=True)
	t1 = time.perf_counter_ns()
	return int(t1 - t0)


def liteflow_compile_snapshots() -> int:
	"""Compile snapshot modules in liteflow/script (returns compile time in ns)."""
	ksym = str(LITEFLOW / "build" / "datapath" / "Module.symvers")
	cmd = [
		"make",
		"-C",
		f"/lib/modules/{os.uname().release}/build",
		f"M={LITEFLOW / 'script'}",
		f"KBUILD_EXTRA_SYMBOLS={ksym}",
		"modules",
	]
	t0 = time.perf_counter_ns()
	sh(cmd, check=True)
	t1 = time.perf_counter_ns()
	return int(t1 - t0)


def liteflow_build_snapshots() -> None:
	"""Build liteflow datapath and bench modules (one-time)."""
	sh(["make", "-C", str(LITEFLOW / "build" / "datapath"), "all"], check=True)
	ksym = str(LITEFLOW / "build" / "datapath" / "Module.symvers")
	sh(["make", "-C", f"/lib/modules/{os.uname().release}/build", f"M={LITEFLOW / 'bench'}", f"KBUILD_EXTRA_SYMBOLS={ksym}", "modules"], check=True)


def liteflow_switch_insmod_snapshot() -> int:
	"""Switch from lf_model_1 to lf_model_2 built in liteflow/script."""
	sh(["sudo", "rmmod", "lf_model_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_1"], check=False)
	sh(["sudo", "rmmod", "lf_bench_nf"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)

	sh(["sudo", "insmod", str(LITEFLOW / "build" / "datapath" / "lf_kernel.ko")], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_bench_nf.ko")], check=True)

	sh(["sudo", "insmod", str(LITEFLOW / "script" / "lf_model_1.ko")], check=True)
	t0 = time.perf_counter_ns()
	sh(["sudo", "insmod", str(LITEFLOW / "script" / "lf_model_2.ko")], check=True)
	t1 = time.perf_counter_ns()

	sh(["sudo", "rmmod", "lf_model_2"], check=True)
	sh(["sudo", "rmmod", "lf_model_1"], check=True)
	sh(["sudo", "rmmod", "lf_bench_nf"], check=True)
	sh(["sudo", "rmmod", "lf_kernel"], check=True)
	return int(t1 - t0)


def suanzi_switch_map(iters: int) -> tuple[int, int, int, int]:
	"""Run map-switch bench and return mean ns for phases."""
	out = Path.home() / "suanzi_update_switch.csv"
	sh([
		"sudo",
		"python3",
		str(ROOT / "drivers" / "suanzi" / "userspace" / "scripts" / "suanzi_update_switch_bench.py"),
		"--iters",
		str(int(iters)),
		"--out",
		str(out),
	], check=True)

	rows = []
	with out.open() as f:
		r = csv.DictReader(f)
		for row in r:
			rows.append({k: int(row[k]) for k in row})

	def mean(key: str) -> int:
		return int(sum(x[key] for x in rows) / max(1, len(rows)))

	return (mean("stage_weights_ns"), mean("stage_contract_ns"), mean("commit_ns"), mean("total_ns"))


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="End-to-end overhead measurement")
	ap.add_argument("--runs", type=int, default=5)
	ap.add_argument("--infer-count", type=int, default=200000)
	ap.add_argument("--infer-duration", type=float, default=1.0)
	ap.add_argument("--train-n", type=int, default=20000)
	ap.add_argument("--train-steps", type=int, default=50)
	ap.add_argument("--train-lr", type=float, default=0.01)
	ap.add_argument("--out", default=str(Path.home() / "train_switch_overhead.csv"))
	args = ap.parse_args(argv)

	out_csv = Path(str(args.out))
	out_csv.parent.mkdir(parents=True, exist_ok=True)

	# Ensure Suanzi module exists (kfunc program needs it).
	if "suanzi_nnos" not in (sh(["lsmod"], check=True, capture=True).stdout or ""):
		sh(["sudo", "insmod", str(ROOT / "out" / "drivers" / "suanzi" / "suanzi_nnos.ko")], check=True)

	# Build required artifacts once.
	sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"], check=True)
	sh(["make", "-C", str(LITEFLOW / "build" / "datapath"), "all"], check=True)
	ksym = str(LITEFLOW / "build" / "datapath" / "Module.symvers")
	sh(["make", "-C", f"/lib/modules/{os.uname().release}/build", f"M={LITEFLOW / 'bench'}", f"KBUILD_EXTRA_SYMBOLS={ksym}", "modules"], check=True)

	# Pre-generate/compile liteflow model 1 once so that switch cost includes only model 2.
	if not (LITEFLOW / "script" / "lf_model_1.c").exists():
		liteflow_generate_snapshot(1)
		liteflow_compile_snapshots()

	with out_csv.open("w", newline="") as f:
		w = csv.writer(f)
		w.writerow([
			"run",
			"suanzi_infer_bpfonly",
			"suanzi_infer_kfunc",
			"liteflow_infer",
			"train_ns",
			"suanzi_stage_weights_ns",
			"suanzi_stage_contract_ns",
			"suanzi_commit_ns",
			"suanzi_total_switch_ns",
			"liteflow_snapshot_gen_ns",
			"liteflow_snapshot_build_ns",
			"liteflow_insmod_switch_ns",
			"liteflow_total_switch_ns",
		])

		for i in range(int(args.runs)):
			inf1 = suanzi_infer_microbench(int(args.infer_count), float(args.infer_duration), "mlp4_8_1_bpfonly")
			inf2 = suanzi_infer_microbench(int(args.infer_count), float(args.infer_duration), "mlp4_8_1_kfunc")
			inf3 = liteflow_infer_microbench(int(args.infer_count))

			train_ns = train_mlp_4_8_1(TrainCfg(n=int(args.train_n), steps=int(args.train_steps), lr=float(args.train_lr), seed=1234 + i))
			sw_w, sw_c, sw_m, sw_t = suanzi_switch_map(iters=20)
			lf_gen = liteflow_generate_snapshot(2)
			lf_build = liteflow_compile_snapshots()
			lf_sw = liteflow_switch_insmod_snapshot()
			lf_total = lf_gen + lf_build + lf_sw

			w.writerow([
				i,
				inf1,
				inf2,
				inf3,
				train_ns,
				sw_w,
				sw_c,
				sw_m,
				sw_t,
				lf_gen,
				lf_build,
				lf_sw,
				lf_total,
			])
			time.sleep(0.2)

	print(str(out_csv))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
