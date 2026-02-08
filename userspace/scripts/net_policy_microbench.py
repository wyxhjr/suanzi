#!/usr/bin/env python3
"""Network datapath microbench: Suanzi kfunc policy vs LiteFlow netfilter datapath."""

from __future__ import annotations

import argparse
import csv
import os
import re
import socket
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

LF_RE = re.compile(
	r"count=(?P<count>\d+)\s+avg_ns=(?P<avg>\d+)\s+p50_ns=(?P<p50>\d+)\s+"
	r"p99_ns=(?P<p99>\d+)\s+max_ns=(?P<max>\d+)\s+err=(?P<err>\d+)\s+"
	r"allow=(?P<allow>\d+)\s+drop=(?P<drop>\d+)"
)


def build_suanzi_bpf() -> None:
	sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"], check=True)


def load_suanzi_module() -> None:
	mods = sh(["lsmod"], check=True, capture=True).stdout or ""
	if "suanzi_nnos" in mods:
		return
	sh(["sudo", "insmod", str(ROOT / "out" / "drivers" / "suanzi" / "suanzi_nnos.ko")], check=True)


def load_and_pin(obj: Path, pin_dir: Path) -> None:
	sh(["sudo", "mount", "-t", "bpf", "bpf", "/sys/fs/bpf"], check=False)
	sh(["sudo", "rm", "-rf", str(pin_dir)], check=False)
	sh(["sudo", "mkdir", "-p", str(pin_dir)], check=True)
	sh([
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
	], check=True)


def attach_tc(pin_dir: Path, ifname: str) -> None:
	sh(["sudo", "tc", "qdisc", "replace", "dev", ifname, "clsact"], check=False)
	sh([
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
	], check=True)


def detach_tc(ifname: str) -> None:
	sh(["sudo", "tc", "filter", "del", "dev", ifname, "ingress"], check=False)
	sh(["sudo", "tc", "qdisc", "del", "dev", ifname, "clsact"], check=False)


def init_tc_weights(pin_dir: Path) -> None:
	fd = get_map_fd(pin_dir / "weight_map")
	# Linear 6->2 weights, Q8.8
	w1 = [
		[256, 256, 256, 256, 256, 256],
		[-256, -256, -256, -256, -256, -256],
	]
	idx = 0
	for i in range(2):
		for j in range(6):
			map_update(fd, struct.pack("<I", idx), struct.pack("<i", int(w1[i][j])))
			idx += 1
	for i in range(2):
		map_update(fd, struct.pack("<I", 12 + i), struct.pack("<i", 0))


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


def start_tcp_server(duration_s: float, port: int = 0) -> tuple[threading.Thread, int]:
	srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
	srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
	srv.bind(("127.0.0.1", port))
	actual_port = srv.getsockname()[1]
	srv.listen(1)
	srv.settimeout(1.0)

	def run() -> None:
		end = time.time() + duration_s
		try:
			while time.time() < end:
				try:
					conn, _ = srv.accept()
				except socket.timeout:
					continue

				conn.settimeout(1.0)
				while time.time() < end:
					try:
						data = conn.recv(4096)
						if not data:
							break
					except socket.timeout:
						continue
				conn.close()
		finally:
			srv.close()

	th = threading.Thread(target=run, daemon=True)
	th.start()
	return th, actual_port


def send_tcp(count: int, duration_s: float, port: int) -> None:
	sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
	sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
	end = time.time() + duration_s
	try:
		sock.connect(("127.0.0.1", port))
		payload = b"x"
		sent = 0
		while sent < count and time.time() < end:
			sock.send(payload)
			sent += 1
	finally:
		sock.close()


def liteflow_build_all() -> None:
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


def liteflow_nf_setup() -> None:
	sh(["sudo", "rmmod", "lf_model_nf_orig_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_nf_orig_1"], check=False)
	sh(["sudo", "rmmod", "lf_netfilter_kernel"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)

	sh(["sudo", "insmod", str(LITEFLOW / "build" / "datapath" / "lf_kernel.ko")], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "build" / "datapath" / "lf_netfilter_kernel.ko")], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_model_nf_orig_1.ko")], check=True)


def liteflow_nf_teardown() -> None:
	sh(["sudo", "rmmod", "lf_model_nf_orig_2"], check=False)
	sh(["sudo", "rmmod", "lf_model_nf_orig_1"], check=False)
	sh(["sudo", "rmmod", "lf_netfilter_kernel"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)


def liteflow_read_stats() -> dict[str, int]:
	out = sh(["cat", "/proc/lf_netfilter"], check=True, capture=True).stdout or ""
	m = LF_RE.search(out)
	if not m:
		raise RuntimeError(f"failed to parse liteflow stats: {out!r}")
	return {
		"count": int(m.group("count")),
		"avg_ns": int(m.group("avg")),
		"p50_ns": int(m.group("p50")),
		"p99_ns": int(m.group("p99")),
		"max_ns": int(m.group("max")),
		"err": int(m.group("err")),
		"allow": int(m.group("allow")),
		"drop": int(m.group("drop")),
	}


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="Network datapath microbench")
	ap.add_argument("--runs", type=int, default=5)
	ap.add_argument("--count", type=int, default=200000)
	ap.add_argument("--duration", type=float, default=2.0)
	ap.add_argument("--ifname", default="lo")
	ap.add_argument("--port", type=int, default=0)
	ap.add_argument("--out", default=str(Path.home() / "net_policy_infer.csv"))
	args = ap.parse_args(argv)

	ensure_tmp_writable()
	build_suanzi_bpf()
	load_suanzi_module()
	liteflow_build_all()

	out_csv = Path(str(args.out))
	out_csv.parent.mkdir(parents=True, exist_ok=True)

	with out_csv.open("w", newline="") as f:
		w = csv.writer(f)
		w.writerow(["run", "system", "avg_ns", "p50_ns", "p99_ns", "max_ns", "err", "count", "allow", "drop"])

		for i in range(int(args.runs)):
			pin_dir = Path("/sys/fs/bpf/suanzi_tc_policy")
			obj = ROOT / "drivers" / "suanzi" / "bpf" / "tc" / "tc_qos_nf6_2_kfunc_policy.bpf.o"
			load_and_pin(obj, pin_dir)
			init_tc_weights(pin_dir)
			set_version(pin_dir, 1)
			attach_tc(pin_dir, str(args.ifname))

			server, port = start_tcp_server(float(args.duration) + 0.5, int(args.port))
			time.sleep(0.05)
			send_tcp(int(args.count), float(args.duration), port)
			server.join(timeout=float(args.duration) + 1.0)
			time.sleep(0.1)
			stats = read_bench_stats(pin_dir)
			hist = read_hist(pin_dir)
			p50 = hist_percentile(hist, 0.50)
			p99 = hist_percentile(hist, 0.99)
			policy = read_policy_stats(pin_dir)
			w.writerow([i, "suanzi", int(stats["avg_ns"]), p50, p99, stats["max_ns"], stats["err"], stats["count"], policy["allow"], policy["drop"]])
			detach_tc(str(args.ifname))
			sh(["sudo", "rm", "-rf", str(pin_dir)], check=False)

			liteflow_nf_setup()
			server, port = start_tcp_server(float(args.duration) + 0.5, int(args.port))
			time.sleep(0.05)
			send_tcp(int(args.count), float(args.duration), port)
			server.join(timeout=float(args.duration) + 1.0)
			time.sleep(0.1)
			lf_stats = liteflow_read_stats()
			w.writerow([i, "liteflow", lf_stats["avg_ns"], lf_stats["p50_ns"], lf_stats["p99_ns"], lf_stats["max_ns"], lf_stats["err"], lf_stats["count"], lf_stats["allow"], lf_stats["drop"]])
			liteflow_nf_teardown()
			time.sleep(0.2)

	print(str(out_csv))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
