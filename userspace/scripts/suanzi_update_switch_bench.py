#!/usr/bin/env python3
"""Benchmark Suanzi transactional parameter switch overhead.

Uses the prebuilt policy evaluator BPF program:
- drivers/suanzi/build/bench_update/bench_update_mlp.bpf.bpf.o

Measures the cost of one update transaction:
- stage weights into inactive slot (49 int32 updates for MLP 4->8->1)
- stage contract into inactive slot (1 value update)
- commit by switching meta.active_slot + meta.active_version (1 value update)

Outputs a CSV row per iteration.
"""

from __future__ import annotations

import argparse
import csv
import os
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[4]
USERSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(USERSPACE))


def sh(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
	return subprocess.run(cmd, check=check)


def ensure_bpffs() -> None:
	sh(["sudo", "mount", "-t", "bpf", "bpf", "/sys/fs/bpf"], check=False)


def load_maps(obj: Path, pin_dir: Path) -> None:
	ensure_bpffs()
	pin_dir.mkdir(parents=True, exist_ok=True)
	sh([
		"sudo",
		"bpftool",
		"prog",
		"load",
		str(obj),
		str(pin_dir / "prog"),
		"pinmaps",
		str(pin_dir),
	])


def unload(pin_dir: Path) -> None:
	# Unpin everything.
	for p in sorted(pin_dir.glob("*"), reverse=True):
		try:
			sh(["sudo", "rm", "-rf", str(p)], check=False)
		except Exception:
			pass


@dataclass
class Contract:
	model_id: int
	model_version: int
	feature_schema_id: int
	opset_id: int
	quant_id: int
	checksum: int
	dim_in: int
	dim_out: int
	dim_hidden: int
	shift: int
	input_min_q: int
	input_max_q: int
	hidden_min_q: int
	hidden_max_q: int
	output_min_q: int
	output_max_q: int
	weight_min_q: int
	weight_max_q: int
	max_linf_q: int
	min_update_ms: int


CONTRACT_FMT = "<IIIIIIHHHHiiiiiiiiII"
CONTRACT_SIZE = struct.calcsize(CONTRACT_FMT)


def pack_contract(c: Contract) -> bytes:
	return struct.pack(
		CONTRACT_FMT,
		c.model_id,
		c.model_version,
		c.feature_schema_id,
		c.opset_id,
		c.quant_id,
		c.checksum,
		c.dim_in,
		c.dim_out,
		c.dim_hidden,
		c.shift,
		c.input_min_q,
		c.input_max_q,
		c.hidden_min_q,
		c.hidden_max_q,
		c.output_min_q,
		c.output_max_q,
		c.weight_min_q,
		c.weight_max_q,
		c.max_linf_q,
		c.min_update_ms,
	)


META_FMT = "<IIIIIIQ"
META_SIZE = struct.calcsize(META_FMT)


def pack_meta(active_slot: int, active_version: int, feature_schema_id: int, opset_id: int, quant_id: int) -> bytes:
	reserved = 0
	last_commit_ns = int(time.time_ns())
	return struct.pack(
		META_FMT,
		int(active_slot),
		int(active_version),
		int(feature_schema_id),
		int(opset_id),
		int(quant_id),
		int(reserved),
		int(last_commit_ns),
	)


def mlp_weights_v1() -> list[int]:
	# Flattened: W1(8x4), b1(8), W2(1x8), b2(1)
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
	b1 = [0] * 8
	w2 = [64] * 8
	b2 = [0]
	flat: list[int] = []
	for i in range(8):
		flat.extend(w1[i])
	flat.extend(b1)
	flat.extend(w2)
	flat.extend(b2)
	return flat


def mlp_weights_v2() -> list[int]:
	# Slightly changed W2 to simulate parameter update.
	flat = mlp_weights_v1()
	# W2 starts at offset 40, length 8
	for i in range(8):
		flat[40 + i] = 72
	return flat


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="Suanzi update switch overhead bench")
	ap.add_argument("--iters", type=int, default=50)
	ap.add_argument("--pin-dir", default="/sys/fs/bpf/suanzi_update_bench")
	ap.add_argument("--out", default=str(Path.home() / "suanzi_update_switch.csv"))
	args = ap.parse_args(argv)

	obj = ROOT / "drivers" / "suanzi" / "build" / "bench_update" / "bench_update_mlp.bpf.bpf.o"
	pin_dir = Path(str(args.pin_dir))
	out_csv = Path(str(args.out))
	out_csv.parent.mkdir(parents=True, exist_ok=True)

	# Load policy evaluator and pin maps.
	load_maps(obj, pin_dir)

	from suanzi.maps import get_map_fd, map_lookup, map_update, get_map_value_size

	w_fd = get_map_fd(pin_dir / "suanzi_w")
	contract_fd = get_map_fd(pin_dir / "suanzi_contract")
	meta_fd = get_map_fd(pin_dir / "suanzi_meta")

	# Initialize slot 0 contract + weights, and meta.
	weights1 = mlp_weights_v1()
	weights2 = mlp_weights_v2()
	feature_schema_id = 1
	opset_id = 1
	quant_id = 1

	base_contract = Contract(
		model_id=1,
		model_version=1,
		feature_schema_id=feature_schema_id,
		opset_id=opset_id,
		quant_id=quant_id,
		checksum=0,
		dim_in=4,
		dim_out=1,
		dim_hidden=8,
		shift=8,
		input_min_q=-32768,
		input_max_q=32767,
		hidden_min_q=-32768,
		hidden_max_q=32767,
		output_min_q=-32768,
		output_max_q=32767,
		weight_min_q=-32768,
		weight_max_q=32767,
		max_linf_q=1 << 30,
		min_update_ms=0,
	)

	map_update(contract_fd, struct.pack("<I", 0), pack_contract(base_contract))
	map_update(meta_fd, struct.pack("<I", 0), pack_meta(0, 1, feature_schema_id, opset_id, quant_id))

	# Stage weights into slot 0 base (MAX_WEIGHT=544).
	for i, v in enumerate(weights1):
		map_update(w_fd, struct.pack("<I", i), struct.pack("<i", int(v)))

	# Run iterations: alternate v1/v2.
	with out_csv.open("w", newline="") as f:
		w = csv.writer(f)
		w.writerow(["iter", "stage_weights_ns", "stage_contract_ns", "commit_ns", "total_ns"]) 

		for it in range(int(args.iters)):
			meta_raw = map_lookup(meta_fd, struct.pack("<I", 0), get_map_value_size(meta_fd))
			if meta_raw is None or len(meta_raw) < META_SIZE:
				raise RuntimeError("meta lookup failed")
			active_slot, active_version, *_ = struct.unpack(META_FMT, meta_raw[:META_SIZE])
			inactive = 1 - int(active_slot)
			new_version = int(active_version) + 1

			weights = weights2 if (new_version % 2 == 0) else weights1
			contract = base_contract
			contract = Contract(**{**contract.__dict__, "model_version": new_version})

			t0 = time.perf_counter_ns()
			base = inactive * 544
			for i, v in enumerate(weights):
				map_update(w_fd, struct.pack("<I", base + i), struct.pack("<i", int(v)))
			t1 = time.perf_counter_ns()
			map_update(contract_fd, struct.pack("<I", inactive), pack_contract(contract))
			t2 = time.perf_counter_ns()
			map_update(meta_fd, struct.pack("<I", 0), pack_meta(inactive, new_version, feature_schema_id, opset_id, quant_id))
			t3 = time.perf_counter_ns()

			w.writerow([it, t1 - t0, t2 - t1, t3 - t2, t3 - t0])

	# Best-effort cleanup.
	unload(pin_dir)
	print(str(out_csv))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
