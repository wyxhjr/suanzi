#!/usr/bin/env python3
"""Suanzi TC policy bench: kfunc inference controls drop/allow."""

from __future__ import annotations

import argparse
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import sys

USERSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(USERSPACE))

ROOT = Path(__file__).resolve().parents[4]

from suanzi.maps import (
	get_map_fd,
	get_map_max_entries,
	get_map_value_size,
	map_lookup_percpu,
	map_update,
)


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
	return subprocess.run(cmd, check=check)


def ensure_bpffs() -> None:
	_run(["sudo", "mount", "-t", "bpf", "bpf", "/sys/fs/bpf"], check=False)


def load_and_pin(obj: Path, pin_dir: Path) -> None:
	ensure_bpffs()
	_run(["sudo", "rm", "-rf", str(pin_dir)], check=False)
	_run(["sudo", "mkdir", "-p", str(pin_dir)], check=True)
	_run([
		"sudo",
		"bpftool",
		"prog",
		"load",
		str(obj),
		str(pin_dir / "prog"),
		"type",
		"classifier",
		"pinmaps",
		str(pin_dir),
	])


def attach_tc(pin_dir: Path, ifname: str) -> None:
	_run(["sudo", "tc", "qdisc", "replace", "dev", ifname, "clsact"], check=False)
	_run([
		"sudo",
		"tc",
		"filter",
		"replace",
		"dev",
		ifname,
		"ingress",
		"bpf",
		"da",
		"pinned",
		str(pin_dir / "prog"),
	])


def detach_tc(ifname: str) -> None:
	_run(["sudo", "tc", "filter", "del", "dev", ifname, "ingress"], check=False)
	_run(["sudo", "tc", "qdisc", "del", "dev", ifname, "clsact"], check=False)


def build_bpf() -> None:
	_run(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"])


def init_weights(pin_dir: Path) -> None:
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


def set_policy_cfg(pin_dir: Path, threshold_q8_8: int, drop_on_ge: int) -> None:
	fd = get_map_fd(pin_dir / "policy_cfg_map")
	val = struct.pack("<iI", int(threshold_q8_8), int(drop_on_ge))
	map_update(fd, struct.pack("<I", 0), val)


def set_version(pin_dir: Path, version: int) -> None:
	fd = get_map_fd(pin_dir / "version_map")
	map_update(fd, struct.pack("<I", 0), struct.pack("<I", int(version)))


def read_bench_stats(pin_dir: Path) -> dict[str, int | float]:
	fd = get_map_fd(pin_dir / "bench_stats")
	value_size = get_map_value_size(fd)
	raw_list = map_lookup_percpu(fd, struct.pack("<I", 0), value_size)
	if raw_list is None:
		raise RuntimeError("bench_stats lookup failed")

	count = total = max_ns = err = 0
	for raw in raw_list:
		cnt, sum_ns, m_ns, e = struct.unpack("<QQQQ", raw[:32])
		count += int(cnt)
		total += int(sum_ns)
		max_ns = max(max_ns, int(m_ns))
		err += int(e)
	avg_ns = (float(total) / float(count)) if count else 0.0
	return {"count": count, "avg_ns": avg_ns, "max_ns": max_ns, "err": err}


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
	return 1 << (len(buckets) - 1)


def read_policy_stats(pin_dir: Path) -> dict[str, int]:
	fd = get_map_fd(pin_dir / "policy_stats_map")
	value_size = get_map_value_size(fd)
	raw_list = map_lookup_percpu(fd, struct.pack("<I", 0), value_size)
	if raw_list is None:
		raise RuntimeError("policy_stats lookup failed")
	allow = drop = 0
	for raw in raw_list:
		al, dr = struct.unpack("<QQ", raw[:16])
		allow += int(al)
		drop += int(dr)
	return {"allow": allow, "drop": drop}


def send_udp(count: int, duration_s: float) -> None:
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


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="Suanzi TC policy bench")
	ap.add_argument("--ifname", default="lo")
	ap.add_argument("--count", type=int, default=200000)
	ap.add_argument("--duration", type=float, default=2.0)
	ap.add_argument("--threshold", type=int, default=0)
	ap.add_argument("--drop-on-ge", type=int, default=1)
	args = ap.parse_args(argv)

	build_bpf()
	obj = ROOT / "drivers" / "suanzi" / "bpf" / "tc" / "tc_qos_mlp4_8_1_kfunc_policy.bpf.o"
	pin_dir = Path("/sys/fs/bpf/suanzi_tc_policy")

	load_and_pin(obj, pin_dir)
	init_weights(pin_dir)
	set_policy_cfg(pin_dir, int(args.threshold), int(args.drop_on_ge))
	set_version(pin_dir, 1)
	attach_tc(pin_dir, str(args.ifname))

	sender = threading.Thread(target=send_udp, args=(int(args.count), float(args.duration)), daemon=True)
	sender.start()
	sender.join(timeout=float(args.duration) + 1.0)

	# give datapath a moment to flush
	time.sleep(0.1)
	stats = read_bench_stats(pin_dir)
	hist = read_hist(pin_dir)
	p50 = hist_percentile(hist, 0.50)
	p99 = hist_percentile(hist, 0.99)
	policy = read_policy_stats(pin_dir)

	print(
		"count_sent=%d allow=%d drop=%d avg_ns=%.1f p50_ns~%d p99_ns~%d max_ns=%d err=%d"
		% (
			int(args.count),
			policy["allow"],
			policy["drop"],
			stats["avg_ns"],
			p50,
			p99,
			stats["max_ns"],
			stats["err"],
		)
	)

	detach_tc(str(args.ifname))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
