"""End-to-end eBPF closed-loop demo.

This is a runnable, minimal loop:
  - build + load a tracing BPF program that runs a small MLP via NNOS kfuncs
  - collect samples via ringbuf
  - train/update weights in userspace
  - push weights back (value-only update)
  - report a simple business metric (classification accuracy)
"""

from __future__ import annotations

import argparse
import os
import socket
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .contract import (
	CONTRACT_SIZE,
	build_contract,
	checksum_weights,
	hash_u32,
	pack_contract,
	unpack_contract,
)
from .layout import ACT_CLAMP, ACT_RELU, build_mlp_layout, pack_layout, total_elems
from .maps import get_map_fd, get_map_max_entries, get_map_value_size, map_lookup, map_update
from .train import (
	accuracy_from_csv,
	fit_w2_b2_least_squares,
	load_csv_samples,
	shadow_metrics_from_csv,
	train_w2_b2,
)


ROOT = Path(__file__).resolve().parents[4]


DEFAULT_DIM_IN = 4
DEFAULT_DIM_HIDDEN = 8
DEFAULT_DIM_OUT = 1

META_FMT = "<IIIIIIIIQQQQ"
META_SIZE = struct.calcsize(META_FMT)


@dataclass
class MlpOffsets:
	w1_off: int
	w1_cnt: int
	b1_off: int
	b1_cnt: int
	w2_off: int
	w2_cnt: int
	b2_off: int
	b2_cnt: int


def build_mlp_offsets(dim_in: int, dim_hidden: int, dim_out: int) -> MlpOffsets:
	w1_off = 0
	w1_cnt = dim_hidden * dim_in
	b1_off = w1_off + w1_cnt
	b1_cnt = dim_hidden
	w2_off = b1_off + b1_cnt
	w2_cnt = dim_out * dim_hidden
	b2_off = w2_off + w2_cnt
	b2_cnt = dim_out
	return MlpOffsets(
		w1_off=w1_off,
		w1_cnt=w1_cnt,
		b1_off=b1_off,
		b1_cnt=b1_cnt,
		w2_off=w2_off,
		w2_cnt=w2_cnt,
		b2_off=b2_off,
		b2_cnt=b2_cnt,
	)


@dataclass
class LoopConfig:
	pin_dir: Path
	bpf_obj: Path
	dim_in: int
	dim_hidden: int
	dim_out: int
	offsets: MlpOffsets
	weight_count: int
	layout_bytes: bytes
	map_prefix: str = "suanzi"
	model_id: int = 1
	feature_schema: str = "demo_f4_v1"
	opset_id: str = "mlp_v1"
	quant_id: str = "q8_8_sat_round_v1"

	output_min_q: int = -32768
	output_max_q: int = 32767
	weight_min_q: int = -32768
	weight_max_q: int = 32767

	max_linf_q: int = 1 << 30
	min_update_ms: int = 0

	seed: int = 1
	shadow_rate: int = 10
	shadow_min_samples: int = 200
	shadow_min_delta: float = 0.02
	shadow_risk_max: float = 0.1
	guard_window_samples: int = 200
	guard_windows: int = 3
	guard_window_s: int = 10
	guard_delta: float = 0.03
	guard_k: int = 2
	guard_shadow_rate: int = 0
	cooldown_s: int = 10


@dataclass
class MetaState:
	active_slot: int = 0
	active_version: int = 0
	expected_feature_schema_id: int = 0
	expected_opset_id: int = 0
	expected_quant_id: int = 0
	shadow_rate: int = 0
	shadow_slot: int = 0
	prev_slot: int = 0
	shadow_counter: int = 0
	last_commit_ns: int = 0
	guard_until_ns: int = 0
	cooldown_until_ns: int = 0

	def pack(self) -> bytes:
		return struct.pack(
			META_FMT,
			int(self.active_slot),
			int(self.active_version),
			int(self.expected_feature_schema_id),
			int(self.expected_opset_id),
			int(self.expected_quant_id),
			int(self.shadow_rate),
			int(self.shadow_slot),
			int(self.prev_slot),
			int(self.shadow_counter),
			int(self.last_commit_ns),
			int(self.guard_until_ns),
			int(self.cooldown_until_ns),
		)


def _run(cmd: List[str], check: bool = True) -> subprocess.CompletedProcess:
	return subprocess.run(cmd, check=check)


def compile_bpf(src: Path, out_obj: Path) -> None:
	cmd = [
		"clang", "-O2", "-g", "-target", "bpf", "-D__TARGET_ARCH_x86",
		"-I", str(ROOT / "drivers" / "suanzi" / "bpf"),
		"-I", str(ROOT / "drivers" / "suanzi" / "bpf" / "common"),
		"-c", str(src), "-o", str(out_obj),
	]
	_run(cmd)


def ensure_bpffs() -> None:
	# best-effort; ignore failure if already mounted
	_run(["mount", "-t", "bpf", "bpf", "/sys/fs/bpf"], check=False)


def load_and_pin(obj: Path, pin_dir: Path) -> None:
	ensure_bpffs()
	pin_dir.mkdir(parents=True, exist_ok=True)
	# clear old pins
	for p in pin_dir.iterdir():
		try:
			p.unlink()
		except OSError:
			pass
	cmd = [
		"bpftool", "prog", "load", str(obj), str(pin_dir / "prog"),
		"type", "classifier", "pinmaps", str(pin_dir),
	]
	_run(cmd)


def attach_tc(pin_dir: Path, ifname: str) -> None:
	prog = pin_dir / "prog"
	_run(["tc", "qdisc", "replace", "dev", ifname, "clsact"], check=False)
	_run([
		"tc", "filter", "replace", "dev", ifname, "ingress",
		"bpf", "da", "pinned", str(prog),
	])


def _write_weights_bank(weight_fd: int, bank: int, values_q8_8: np.ndarray) -> None:
	max_entries = get_map_max_entries(weight_fd)
	if max_entries % 2 != 0:
		raise ValueError("weight map max_entries must be divisible by 2")
	bank_stride = max_entries // 2
	if values_q8_8.shape[0] > bank_stride:
		raise ValueError("weights exceed bank stride")
	base = bank * bank_stride
	for i, v in enumerate(values_q8_8.tolist()):
		map_update(weight_fd, struct.pack("<I", base + i), struct.pack("<i", int(v)))


def _read_meta(meta_fd: int) -> MetaState:
	raw = map_lookup(meta_fd, struct.pack("<I", 0), META_SIZE)
	if raw is None:
		return MetaState()
	fields = struct.unpack(META_FMT, raw[:META_SIZE])
	return MetaState(
		active_slot=int(fields[0]),
		active_version=int(fields[1]),
		expected_feature_schema_id=int(fields[2]),
		expected_opset_id=int(fields[3]),
		expected_quant_id=int(fields[4]),
		shadow_rate=int(fields[5]),
		shadow_slot=int(fields[6]),
		prev_slot=int(fields[7]),
		shadow_counter=int(fields[8]),
		last_commit_ns=int(fields[9]),
		guard_until_ns=int(fields[10]),
		cooldown_until_ns=int(fields[11]),
	)


def _write_meta(meta_fd: int, meta: MetaState) -> None:
	map_update(meta_fd, struct.pack("<I", 0), meta.pack())


def _read_contract_version(contract_fd: int, slot: int) -> int:
	raw = map_lookup(contract_fd, struct.pack("<I", int(slot)), CONTRACT_SIZE)
	if raw is None:
		return 0
	contract = unpack_contract(raw)
	return int(contract.get("model_version", 0))


def _write_layout(layout_fd: int, slot: int, layout_bytes: bytes) -> None:
	if not layout_bytes:
		raise ValueError("layout bytes missing")
	value_size = get_map_value_size(layout_fd)
	if len(layout_bytes) != value_size:
		raise ValueError(f"layout size mismatch: {len(layout_bytes)} != {value_size}")
	map_update(layout_fd, struct.pack("<I", int(slot) & 1), layout_bytes)


def _stage_candidate(cfg: LoopConfig, weights_q8_8: np.ndarray, slot: int, version: int) -> None:
	weight_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_w")
	contract_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_contract")
	layout_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_layout")
	if weights_q8_8.shape[0] != cfg.weight_count:
		raise ValueError("weights size mismatch with layout")

	checksum = checksum_weights(weights_q8_8.tobytes())
	contract = build_contract(
		model_id=cfg.model_id,
		model_version=int(version),
		feature_schema_id=cfg.feature_schema,
		opset_id=cfg.opset_id,
		quant_id=cfg.quant_id,
		checksum=checksum,
		dim_in=cfg.dim_in,
		dim_out=cfg.dim_out,
		dim_hidden=cfg.dim_hidden,
		shift=8,
		input_bounds=(-32768, 32767),
		hidden_bounds=(-32768, 32767),
		output_bounds=(cfg.output_min_q, cfg.output_max_q),
		weight_bounds=(cfg.weight_min_q, cfg.weight_max_q),
		max_linf_q=cfg.max_linf_q,
		min_update_ms=cfg.min_update_ms,
	)

	_write_weights_bank(weight_fd, int(slot) & 1, weights_q8_8)
	_write_layout(layout_fd, int(slot) & 1, cfg.layout_bytes)
	map_update(contract_fd, struct.pack("<I", int(slot) & 1), pack_contract(contract))


def _set_shadow(meta_fd: int, meta: MetaState, rate: int, slot: int) -> None:
	meta.shadow_rate = int(rate)
	meta.shadow_slot = int(slot) & 1
	meta.shadow_counter = 0
	_write_meta(meta_fd, meta)


def _disable_shadow(meta_fd: int, meta: MetaState) -> None:
	meta.shadow_rate = 0
	meta.shadow_slot = int(meta.active_slot) & 1
	meta.shadow_counter = 0
	_write_meta(meta_fd, meta)


def _commit_with_guard(cfg: LoopConfig,
			   weights_q8_8: np.ndarray,
			   new_version: int,
			   prev_slot: int,
			   guard_window_s: int,
					   cooldown_s: int,
					   shadow_rate_after: int,
					   shadow_slot_after: int) -> int:
	weight_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_w")
	contract_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_contract")
	meta_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_meta")
	layout_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_layout")
	if weights_q8_8.shape[0] != cfg.weight_count:
		raise ValueError("weights size mismatch with layout")

	meta = _read_meta(meta_fd)
	current_slot = meta.active_slot & 1
	active_version = meta.active_version

	inactive = (current_slot + 1) & 1
	checksum = checksum_weights(weights_q8_8.tobytes())
	contract = build_contract(
		model_id=cfg.model_id,
		model_version=int(new_version),
		feature_schema_id=cfg.feature_schema,
		opset_id=cfg.opset_id,
		quant_id=cfg.quant_id,
		checksum=checksum,
		dim_in=cfg.dim_in,
		dim_out=cfg.dim_out,
		dim_hidden=cfg.dim_hidden,
		shift=8,
		input_bounds=(-32768, 32767),
		hidden_bounds=(-32768, 32767),
		output_bounds=(cfg.output_min_q, cfg.output_max_q),
		weight_bounds=(cfg.weight_min_q, cfg.weight_max_q),
		max_linf_q=cfg.max_linf_q,
		min_update_ms=cfg.min_update_ms,
	)

	_write_weights_bank(weight_fd, inactive, weights_q8_8)
	_write_layout(layout_fd, inactive, cfg.layout_bytes)
	map_update(contract_fd, struct.pack("<I", inactive), pack_contract(contract))

	now_ns = int(time.time_ns())
	meta.active_slot = int(inactive)
	meta.active_version = int(contract.model_version)
	meta.expected_feature_schema_id = int(hash_u32(cfg.feature_schema))
	meta.expected_opset_id = int(hash_u32(cfg.opset_id))
	meta.expected_quant_id = int(hash_u32(cfg.quant_id))
	meta.shadow_rate = int(shadow_rate_after)
	meta.shadow_slot = int(shadow_slot_after) & 1
	meta.prev_slot = int(prev_slot) & 1
	meta.shadow_counter = 0
	meta.last_commit_ns = now_ns
	meta.guard_until_ns = now_ns + int(guard_window_s) * 1_000_000_000
	meta.cooldown_until_ns = now_ns + int(cooldown_s) * 1_000_000_000
	_write_meta(meta_fd, meta)

	print(f"commit: slot {current_slot} -> {inactive} version {active_version} -> {contract.model_version}")
	return inactive


def _rollback_to_prev(cfg: LoopConfig, cooldown_s: int) -> bool:
	meta_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_meta")
	contract_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_contract")

	meta = _read_meta(meta_fd)
	prev_slot = meta.prev_slot & 1
	if prev_slot == (meta.active_slot & 1):
		return False

	prev_version = _read_contract_version(contract_fd, prev_slot)
	now_ns = int(time.time_ns())
	meta.active_slot = int(prev_slot)
	meta.active_version = int(prev_version)
	meta.shadow_rate = 0
	meta.shadow_slot = int(prev_slot)
	meta.shadow_counter = 0
	meta.guard_until_ns = 0
	meta.cooldown_until_ns = now_ns + int(cooldown_s) * 1_000_000_000
	meta.last_commit_ns = now_ns
	_write_meta(meta_fd, meta)
	print(f"rollback: slot -> {prev_slot} version {prev_version}")
	return True


def init_policy(cfg: LoopConfig) -> Tuple[np.ndarray, int]:
	"""Initialize contract/meta/weights in pinned maps.

	Returns (weights_flat_q8_8, active_bank).
	"""
	weight_pin = cfg.pin_dir / f"{cfg.map_prefix}_w"
	contract_pin = cfg.pin_dir / f"{cfg.map_prefix}_contract"
	meta_pin = cfg.pin_dir / f"{cfg.map_prefix}_meta"
	layout_pin = cfg.pin_dir / f"{cfg.map_prefix}_layout"

	weight_fd = get_map_fd(weight_pin)
	contract_fd = get_map_fd(contract_pin)
	meta_fd = get_map_fd(meta_pin)
	layout_fd = get_map_fd(layout_pin)

	rng = np.random.default_rng(int(cfg.seed))
	# Small random init in Q8.8
	w1 = rng.normal(0.0, 0.1, size=(cfg.dim_hidden, cfg.dim_in)).astype(np.float32)
	b1 = np.zeros((cfg.dim_hidden,), dtype=np.float32)
	w2 = rng.normal(0.0, 0.1, size=(cfg.dim_out, cfg.dim_hidden)).astype(np.float32)
	b2 = np.zeros((cfg.dim_out,), dtype=np.float32)

	flat = np.concatenate([
		np.round(w1 * 256.0).astype(np.int32).reshape(-1),
		np.round(b1 * 256.0).astype(np.int32).reshape(-1),
		np.round(w2 * 256.0).astype(np.int32).reshape(-1),
		np.round(b2 * 256.0).astype(np.int32).reshape(-1),
	])
	flat = np.clip(flat, cfg.weight_min_q, cfg.weight_max_q).astype(np.int32)
	if flat.shape[0] != cfg.weight_count:
		raise ValueError("weights size mismatch with layout")

	checksum = checksum_weights(flat.tobytes())
	contract = build_contract(
		model_id=cfg.model_id,
		model_version=1,
		feature_schema_id=cfg.feature_schema,
		opset_id=cfg.opset_id,
		quant_id=cfg.quant_id,
		checksum=checksum,
		dim_in=cfg.dim_in,
		dim_out=cfg.dim_out,
		dim_hidden=cfg.dim_hidden,
		shift=8,
		input_bounds=(-32768, 32767),
		hidden_bounds=(-32768, 32767),
		output_bounds=(cfg.output_min_q, cfg.output_max_q),
		weight_bounds=(cfg.weight_min_q, cfg.weight_max_q),
		max_linf_q=cfg.max_linf_q,
		min_update_ms=cfg.min_update_ms,
	)

	# Use slot 0 as active.
	_write_weights_bank(weight_fd, 0, flat)
	_write_layout(layout_fd, 0, cfg.layout_bytes)
	_write_layout(layout_fd, 1, cfg.layout_bytes)
	map_update(contract_fd, struct.pack("<I", 0), pack_contract(contract))

	meta = MetaState(
		active_slot=0,
		active_version=int(contract.model_version),
		expected_feature_schema_id=int(hash_u32(cfg.feature_schema)),
		expected_opset_id=int(hash_u32(cfg.opset_id)),
		expected_quant_id=int(hash_u32(cfg.quant_id)),
		shadow_rate=0,
		shadow_slot=0,
		prev_slot=0,
		shadow_counter=0,
		last_commit_ns=int(time.time_ns()),
		guard_until_ns=0,
		cooldown_until_ns=0,
	)
	_write_meta(meta_fd, meta)
	return flat, 0


def build_ringbuf_reader(out_bin: Path) -> None:
	if out_bin.exists():
		return
	src = ROOT / "drivers" / "suanzi" / "userspace" / "tools" / "ringbuf_reader.c"
	cmd = [
		"cc", "-O2", "-g", str(src), "-o", str(out_bin),
		"-lbpf", "-lelf", "-lz",
	]
	_run(cmd)


def _send_udp(count: int, duration_s: float) -> None:
	deadline = time.time() + max(duration_s, 0.1)
	sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
	try:
		payload = b"suanzi"
		while time.time() < deadline:
			for _ in range(max(1, count // 10)):
				sock.sendto(payload, ("127.0.0.1", 9))
				time.sleep(0.001)
	finally:
		sock.close()


def collect_samples(cfg: LoopConfig, out_csv: Path, count: int) -> None:
	reader = ROOT / "out" / "suanzi_demo" / "ringbuf_reader"
	build_ringbuf_reader(reader)
	map_path = cfg.pin_dir / "suanzi_samples"
	cmd = [str(reader), "--map", str(map_path), "--count", str(int(count)), "--out", str(out_csv)]
	# send UDP traffic while collecting to trigger tc hooks
	sender = threading.Thread(target=_send_udp, args=(int(count), 0.01 * count), daemon=True)
	sender.start()
	_run(cmd)
	sender.join(timeout=1.0)


def _unpack_weights(cfg: LoopConfig, weights_q8_8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
	off = cfg.offsets
	w1 = (
		weights_q8_8[off.w1_off:off.w1_off + off.w1_cnt]
		.astype(np.float32)
		.reshape(cfg.dim_hidden, cfg.dim_in)
		/ 256.0
	)
	b1 = weights_q8_8[off.b1_off:off.b1_off + off.b1_cnt].astype(np.float32) / 256.0
	w2 = (
		weights_q8_8[off.w2_off:off.w2_off + off.w2_cnt]
		.astype(np.float32)
		.reshape(-1)
		/ 256.0
	)
	b2 = float(weights_q8_8[off.b2_off:off.b2_off + off.b2_cnt].astype(np.float32)[0] / 256.0)
	return w1, b1, w2, b2


def _pack_w2_b2(cfg: LoopConfig, weights_q8_8: np.ndarray, w2: np.ndarray, b2: float) -> np.ndarray:
	off = cfg.offsets
	new = weights_q8_8.copy().astype(np.int32)
	new[off.w2_off:off.w2_off + off.w2_cnt] = np.clip(
		np.round(w2.reshape(-1) * 256.0), -32768, 32767
	).astype(np.int32)
	new[off.b2_off:off.b2_off + off.b2_cnt] = np.clip(
		np.round(b2 * 256.0), -32768, 32767
	).astype(np.int32)
	return new


def apply_update(cfg: LoopConfig, weights_q8_8: np.ndarray, new_version: int) -> int:
	weight_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_w")
	contract_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_contract")
	meta_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_meta")
	layout_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_layout")
	if weights_q8_8.shape[0] != cfg.weight_count:
		raise ValueError("weights size mismatch with layout")

	meta = _read_meta(meta_fd)
	current_slot = meta.active_slot & 1
	active_version = meta.active_version

	inactive = (current_slot + 1) & 1
	checksum = checksum_weights(weights_q8_8.tobytes())
	contract = build_contract(
		model_id=cfg.model_id,
		model_version=int(new_version),
		feature_schema_id=cfg.feature_schema,
		opset_id=cfg.opset_id,
		quant_id=cfg.quant_id,
		checksum=checksum,
		dim_in=cfg.dim_in,
		dim_out=cfg.dim_out,
		dim_hidden=cfg.dim_hidden,
		shift=8,
		input_bounds=(-32768, 32767),
		hidden_bounds=(-32768, 32767),
		output_bounds=(cfg.output_min_q, cfg.output_max_q),
		weight_bounds=(cfg.weight_min_q, cfg.weight_max_q),
		max_linf_q=cfg.max_linf_q,
		min_update_ms=cfg.min_update_ms,
	)

	_write_weights_bank(weight_fd, inactive, weights_q8_8)
	_write_layout(layout_fd, inactive, cfg.layout_bytes)
	map_update(contract_fd, struct.pack("<I", inactive), pack_contract(contract))
	meta.active_slot = int(inactive)
	meta.active_version = int(contract.model_version)
	meta.expected_feature_schema_id = int(hash_u32(cfg.feature_schema))
	meta.expected_opset_id = int(hash_u32(cfg.opset_id))
	meta.expected_quant_id = int(hash_u32(cfg.quant_id))
	meta.shadow_rate = 0
	meta.shadow_slot = int(inactive)
	meta.prev_slot = int(current_slot)
	meta.shadow_counter = 0
	meta.last_commit_ns = int(time.time_ns())
	meta.guard_until_ns = 0
	meta.cooldown_until_ns = 0
	_write_meta(meta_fd, meta)
	print(f"commit: slot {current_slot} -> {inactive} version {active_version} -> {contract.model_version}")
	return inactive


def run_loop(cfg: LoopConfig, ifname: str, iters: int, samples_per_iter: int, lr: float, steps: int) -> None:
	# Build + load BPF
	compile_bpf(ROOT / "drivers" / "suanzi" / "bpf" / "policy" / "closed_loop.bpf.c", cfg.bpf_obj)
	load_and_pin(cfg.bpf_obj, cfg.pin_dir)
	attach_tc(cfg.pin_dir, ifname)

	weights, _ = init_policy(cfg)

	acc_hist: List[float] = []
	meta_fd = get_map_fd(cfg.pin_dir / f"{cfg.map_prefix}_meta")
	for i in range(int(iters)):
		meta = _read_meta(meta_fd)
		now_ns = int(time.time_ns())
		cooldown_active = meta.cooldown_until_ns > now_ns

		# Ensure shadow disabled during training sample collection
		_disable_shadow(meta_fd, meta)

		train_csv = ROOT / "out" / "suanzi_demo" / f"train_iter{i}.csv"
		train_csv.parent.mkdir(parents=True, exist_ok=True)
		collect_samples(cfg, train_csv, samples_per_iter)

		batch = load_csv_samples(train_csv)
		w1, b1, w2, b2 = _unpack_weights(cfg, weights)

		best_w2, best_b2, acc_before, acc_after = train_w2_b2(batch, w1, b1, w2, b2, lr=lr, steps=steps)
		if acc_after < acc_before:
			cand_w2, cand_b2, acc_b2, acc_a2 = train_w2_b2(batch, w1, b1, w2, b2, lr=lr * 0.5, steps=steps * 2)
			if acc_a2 >= acc_after:
				best_w2, best_b2, acc_before, acc_after = cand_w2, cand_b2, acc_b2, acc_a2
		if acc_after < acc_before:
			ls_w2, ls_b2, ls_acc = fit_w2_b2_least_squares(batch, w1, b1)
			if ls_acc >= acc_after:
				best_w2, best_b2, acc_after = ls_w2, ls_b2, ls_acc

		candidate_weights = _pack_w2_b2(cfg, weights, best_w2, best_b2)

		meta = _read_meta(meta_fd)
		inactive = (meta.active_slot + 1) & 1
		candidate_version = max(meta.active_version + 1, i + 2)
		_stage_candidate(cfg, candidate_weights, inactive, candidate_version)

		shadow_csv = ROOT / "out" / "suanzi_demo" / f"shadow_iter{i}.csv"
		shadow_csv.parent.mkdir(parents=True, exist_ok=True)
		if cfg.shadow_rate > 0:
			_set_shadow(meta_fd, meta, cfg.shadow_rate, inactive)
			shadow_samples = max(cfg.shadow_min_samples, samples_per_iter)
			collect_samples(cfg, shadow_csv, shadow_samples)
			acc_old, acc_new, risk, n_shadow = shadow_metrics_from_csv(shadow_csv)
			print(f"shadow iter {i}: old={acc_old:.3f} new={acc_new:.3f} risk={risk:.3f} n={n_shadow}")
			meta = _read_meta(meta_fd)
			_disable_shadow(meta_fd, meta)
		else:
			acc_old, acc_new, risk, n_shadow = 0.0, 0.0, 0.0, 0

		commit_allowed = (
			cfg.shadow_rate > 0 and
			n_shadow >= cfg.shadow_min_samples and
			(acc_new - acc_old) >= cfg.shadow_min_delta and
			risk <= cfg.shadow_risk_max and
			not cooldown_active
		)

		if not commit_allowed:
			reason = "cooldown" if cooldown_active else "shadow criteria"
			print(f"iter {i}: skip commit ({reason})")
			acc_hist.append(acc_old if n_shadow else acc_before)
			continue

		prev_weights = weights
		_commit_with_guard(
			cfg,
			candidate_weights,
			candidate_version,
			prev_slot=int(meta.active_slot),
			guard_window_s=cfg.guard_window_s,
			cooldown_s=cfg.cooldown_s,
			shadow_rate_after=cfg.guard_shadow_rate,
			shadow_slot_after=int(meta.active_slot),
		)
		weights = candidate_weights

		baseline_acc = acc_old if n_shadow else acc_before
		degrade = 0
		rolled_back = False
		for w in range(int(cfg.guard_windows)):
			meta = _read_meta(meta_fd)
			if cfg.guard_shadow_rate > 0:
				_set_shadow(meta_fd, meta, cfg.guard_shadow_rate, int(meta.prev_slot))
			else:
				_disable_shadow(meta_fd, meta)

			guard_csv = ROOT / "out" / "suanzi_demo" / f"guard_iter{i}_w{w}.csv"
			collect_samples(cfg, guard_csv, cfg.guard_window_samples)
			acc_active, n_guard = accuracy_from_csv(guard_csv, column="o0")
			print(f"guard {i}.{w}: acc={acc_active:.3f} n={n_guard}")

			if n_guard > 0 and acc_active < (baseline_acc - cfg.guard_delta):
				degrade += 1
			else:
				degrade = 0

			if degrade >= cfg.guard_k:
				rolled_back = _rollback_to_prev(cfg, cfg.cooldown_s)
				if rolled_back:
					weights = prev_weights
					break

		if not rolled_back:
			meta = _read_meta(meta_fd)
			meta.guard_until_ns = 0
			meta.prev_slot = int(meta.active_slot)
			_disable_shadow(meta_fd, meta)

		acc_hist.append(baseline_acc if rolled_back else acc_new)

	print("accuracy history:", ",".join(f"{a:.3f}" for a in acc_hist))


def main(argv: List[str] | None = None) -> int:
	parser = argparse.ArgumentParser(description="Suanzi eBPF closed-loop demo")
	parser.add_argument("--pin-dir", default="/sys/fs/bpf/suanzi_closed_loop")
	parser.add_argument("--ifname", default="lo")
	parser.add_argument("--iters", type=int, default=5)
	parser.add_argument("--samples", type=int, default=500)
	parser.add_argument("--lr", type=float, default=0.05)
	parser.add_argument("--steps", type=int, default=200)
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--shadow-rate", type=int, default=10)
	parser.add_argument("--shadow-min-samples", type=int, default=200)
	parser.add_argument("--shadow-min-delta", type=float, default=0.02)
	parser.add_argument("--shadow-risk-max", type=float, default=0.1)
	parser.add_argument("--guard-window-samples", type=int, default=200)
	parser.add_argument("--guard-windows", type=int, default=3)
	parser.add_argument("--guard-window-s", type=int, default=10)
	parser.add_argument("--guard-delta", type=float, default=0.03)
	parser.add_argument("--guard-k", type=int, default=2)
	parser.add_argument("--guard-shadow-rate", type=int, default=0)
	parser.add_argument("--cooldown-s", type=int, default=10)
	parser.add_argument("--dim-hidden", type=int, default=DEFAULT_DIM_HIDDEN)
	args = parser.parse_args(argv)

	dim_in = DEFAULT_DIM_IN
	dim_hidden = int(args.dim_hidden)
	dim_out = DEFAULT_DIM_OUT
	if dim_out != 1:
		raise ValueError("demo expects dim_out=1")
	layers = build_mlp_layout(dim_in, dim_hidden, dim_out, act_hidden=ACT_RELU, act_out=ACT_CLAMP)
	layout_bytes = pack_layout(layers)
	offsets = build_mlp_offsets(dim_in, dim_hidden, dim_out)
	weight_count = offsets.b2_off + offsets.b2_cnt
	if total_elems(layers) != weight_count:
		raise ValueError("layout total_elems mismatch")

	cfg = LoopConfig(
		pin_dir=Path(args.pin_dir),
		bpf_obj=ROOT / "out" / "suanzi_demo" / "closed_loop.bpf.o",
		dim_in=dim_in,
		dim_hidden=dim_hidden,
		dim_out=dim_out,
		offsets=offsets,
		weight_count=weight_count,
		layout_bytes=layout_bytes,
		seed=int(args.seed),
		shadow_rate=int(args.shadow_rate),
		shadow_min_samples=int(args.shadow_min_samples),
		shadow_min_delta=float(args.shadow_min_delta),
		shadow_risk_max=float(args.shadow_risk_max),
		guard_window_samples=int(args.guard_window_samples),
		guard_windows=int(args.guard_windows),
		guard_window_s=int(args.guard_window_s),
		guard_delta=float(args.guard_delta),
		guard_k=int(args.guard_k),
		guard_shadow_rate=int(args.guard_shadow_rate),
		cooldown_s=int(args.cooldown_s),
	)
	if os.geteuid() != 0:
		print("root required (bpftool + ringbuf reader)")
		return 1

	run_loop(cfg, ifname=str(args.ifname), iters=args.iters, samples_per_iter=args.samples, lr=args.lr, steps=args.steps)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
