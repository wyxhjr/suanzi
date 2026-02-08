#!/usr/bin/env python3
"""Minimal TC benchmark runner for Suanzi BPF programs.

Loads a BPF classifier, pins its maps, attaches to TC ingress, generates UDP
traffic, and reads the per-CPU `bench_stats` map.
"""

from __future__ import annotations

import argparse
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


USERSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(USERSPACE))

ROOT = Path(__file__).resolve().parents[4]


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
	return subprocess.run(cmd, check=check)


def ensure_bpffs() -> None:
	_run(["mount", "-t", "bpf", "bpf", "/sys/fs/bpf"], check=False)


def load_and_pin(obj: Path, pin_dir: Path) -> None:
	ensure_bpffs()
	pin_dir.mkdir(parents=True, exist_ok=True)
	for p in pin_dir.iterdir():
		try:
			if p.is_dir():
				shutil.rmtree(p)
			else:
				p.unlink()
		except OSError:
			pass
	_run([
		"bpftool", "prog", "load", str(obj), str(pin_dir / "prog"),
		"type", "classifier", "pinmaps", str(pin_dir),
	])


def attach_tc(pin_dir: Path, ifname: str) -> None:
	_run(["tc", "qdisc", "replace", "dev", ifname, "clsact"], check=False)
	_run([
		"tc", "filter", "replace", "dev", ifname, "ingress",
		"bpf", "da", "pinned", str(pin_dir / "prog"),
	])


def detach_tc(ifname: str) -> None:
	_run(["tc", "filter", "del", "dev", ifname, "ingress"], check=False)
	_run(["tc", "qdisc", "del", "dev", ifname, "clsact"], check=False)


def build_bpf() -> None:
	_run(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"])


def _send_udp(count: int, duration_s: float) -> None:
	sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
	end = time.time() + duration_s
	try:
		payload = b"suanzi"
		sent = 0
		while sent < count and time.time() < end:
			sock.sendto(payload, ("127.0.0.1", 9))
			sent += 1
	finally:
		sock.close()


def read_bench_stats(pin_dir: Path) -> dict[str, int | float]:
	from suanzi.maps import get_map_fd, get_map_value_size, map_lookup_percpu

	fd = get_map_fd(pin_dir / "bench_stats")
	value_size = get_map_value_size(fd)
	raw_list = map_lookup_percpu(fd, struct.pack("<I", 0), value_size)
	if raw_list is None:
		raise RuntimeError("bench_stats lookup failed")

	total_cnt = 0
	total_ns = 0
	max_ns = 0
	err = 0
	for raw in raw_list:
		cnt, sum_ns, m_ns, e = struct.unpack("<QQQQ", raw[:32])
		total_cnt += int(cnt)
		total_ns += int(sum_ns)
		max_ns = max(max_ns, int(m_ns))
		err += int(e)

	avg_ns = (float(total_ns) / float(total_cnt)) if total_cnt else 0.0
	return {
		"count": total_cnt,
		"total_ns": total_ns,
		"avg_ns": avg_ns,
		"max_ns": max_ns,
		"error": err,
	}


def read_bench_hist(pin_dir: Path) -> list[int] | None:
	from suanzi.maps import get_map_fd, get_map_max_entries, get_map_value_size, map_lookup_percpu

	path = pin_dir / "bench_hist"
	if not path.exists():
		return None
	fd = get_map_fd(path)
	max_entries = get_map_max_entries(fd)
	value_size = get_map_value_size(fd)
	if value_size != 8:
		raise ValueError(f"unexpected bench_hist value_size: {value_size}")

	buckets = [0] * int(max_entries)
	for b in range(int(max_entries)):
		raw_list = map_lookup_percpu(fd, struct.pack("<I", int(b)), value_size)
		if raw_list is None:
			continue
		sum_b = 0
		for raw in raw_list:
			(sum_one,) = struct.unpack("<Q", raw[:8])
			sum_b += int(sum_one)
		buckets[b] = sum_b
	return buckets


def hist_percentile(buckets: list[int], q: float) -> int:
	"""Return approximate percentile in ns.

	For `bench_hist`, bucket index is (dt_ns >> 4), i.e. 16ns granularity.
	"""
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
	return 1 << (len(buckets) - 1)


def resolve_obj(name: str) -> Path:
	base = ROOT / "drivers" / "suanzi" / "bpf" / "tc"
	if name == "minimal":
		return base / "tc_qos_minimal.bpf.o"
	if name == "with_kfunc":
		return base / "tc_qos_with_kfunc.bpf.o"
	if name == "mlp_kfunc":
		return base / "tc_qos_mlp_kfunc.bpf.o"
	if name == "mlp_bpfonly":
		return base / "tc_qos_mlp_bpfonly.bpf.o"
	if name == "mlp4_8_1_bpfonly":
		return base / "tc_qos_mlp4_8_1_bpfonly.bpf.o"
	if name == "mlp4_8_1_kfunc":
		return base / "tc_qos_mlp4_8_1_kfunc.bpf.o"
	raise ValueError(f"unknown program: {name}")


def maybe_init_weights(pin_dir: Path, prog: str) -> None:
	"""Initialize weight_map for known benchmark programs.

	This makes Suanzi and LiteFlow run the same model parameters.
	"""
	from suanzi.maps import get_map_fd, map_update

	path = pin_dir / "weight_map"
	if not path.exists():
		return

	if prog not in ("mlp4_8_1_bpfonly", "mlp4_8_1_kfunc"):
		return

	fd = get_map_fd(path)

	# MLP 4->8->1 weights (Q8.8):
	# W1: 8x4 at [0..31], b1: [32..39], W2: [40..47], b2: [48]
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


def main(argv: list[str] | None = None) -> int:
	parser = argparse.ArgumentParser(description="Suanzi TC benchmark runner")
	parser.add_argument(
		"--prog",
		choices=[
			"minimal",
			"with_kfunc",
			"mlp_kfunc",
			"mlp_bpfonly",
			"mlp4_8_1_bpfonly",
			"mlp4_8_1_kfunc",
		],
		default="mlp4_8_1_bpfonly",
	)
	parser.add_argument("--ifname", default="lo")
	parser.add_argument("--pin-dir", default="/sys/fs/bpf/suanzi_tc_bench")
	parser.add_argument("--count", type=int, default=200000)
	parser.add_argument("--duration", type=float, default=2.0)
	parser.add_argument("--skip-build", action="store_true")
	args = parser.parse_args(argv)

	if not args.skip_build:
		build_bpf()
	obj = resolve_obj(str(args.prog))
	pin_dir = Path(str(args.pin_dir))

	load_and_pin(obj, pin_dir)
	maybe_init_weights(pin_dir, str(args.prog))
	attach_tc(pin_dir, str(args.ifname))

	sender = threading.Thread(target=_send_udp, args=(int(args.count), float(args.duration)), daemon=True)
	sender.start()
	sender.join(timeout=float(args.duration) + 1.0)

	# give datapath a moment to flush
	time.sleep(0.1)
	stats = read_bench_stats(pin_dir)
	hist = read_bench_hist(pin_dir)
	if hist is not None:
		p50 = hist_percentile(hist, 0.50)
		p99 = hist_percentile(hist, 0.99)
		print(
			f"prog={args.prog} count={stats['count']} avg_ns={stats['avg_ns']:.1f} "
			f"p50_ns~{p50} p99_ns~{p99} max_ns={stats['max_ns']} err={stats['error']}"
		)
	else:
		print(f"prog={args.prog} count={stats['count']} avg_ns={stats['avg_ns']:.1f} max_ns={stats['max_ns']} err={stats['error']}")

	detach_tc(str(args.ifname))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
