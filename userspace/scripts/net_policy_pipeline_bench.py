#!/usr/bin/env python3
"""Network datapath pipeline: Suanzi TC policy vs LiteFlow netfilter datapath."""

from __future__ import annotations

import argparse
import csv
import os
import re
import socket
import threading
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
	sh,
	train_mlp_4_8_1,
)


LITEFLOW = Path("/home/wangyuexiang/liteflow")

LF_RE = re.compile(r"last_uuid=(?P<uuid>-?\d+)\s+last_ts_ns=(?P<ts>\d+)")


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


def update_tc_w2(pin_dir: Path, w2_value: int) -> None:
	fd = get_map_fd(pin_dir / "weight_map")
	for i in range(2):
		for j in range(6):
			idx = i * 6 + j
			map_update(fd, struct.pack("<I", idx), struct.pack("<i", int(w2_value if i == 0 else -w2_value)))


def set_tc_version(pin_dir: Path, version: int) -> None:
	fd = get_map_fd(pin_dir / "version_map")
	map_update(fd, struct.pack("<I", 0), struct.pack("<I", int(version)))


def read_tc_state(pin_dir: Path) -> tuple[int, int]:
	fd = get_map_fd(pin_dir / "bench_state")
	val_size = get_map_value_size(fd)
	raw = map_lookup(fd, struct.pack("<I", 0), val_size)
	if not raw:
		return (0, 0)
	last_ts, last_ver = struct.unpack("<QI", raw[:12])
	return int(last_ts), int(last_ver)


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


def suanzi_wait_for_version(pin_dir: Path, target_ver: int, start_ns: int, port: int, timeout_s: float = 2.0) -> int:
	deadline = time.time() + timeout_s
	while time.time() < deadline:
		send_tcp(200, 0.05, port)
		last_ts, last_ver = read_tc_state(pin_dir)
		if last_ver == target_ver and last_ts >= start_ns:
			return last_ts - start_ns
		time.sleep(0.005)
	return -1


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


def liteflow_switch_model2_inplace() -> None:
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_model_nf_orig_2.ko")], check=True)


def liteflow_wait_for_uuid(target_uuid: int, start_ns: int, port: int, timeout_s: float = 2.0) -> int:
	deadline = time.time() + timeout_s
	while time.time() < deadline:
		send_tcp(200, 0.05, port)
		out = sh(["cat", "/proc/lf_netfilter"], check=True, capture=True).stdout or ""
		m = LF_RE.search(out)
		if m:
			uuid = int(m.group("uuid"))
			ts = int(m.group("ts"))
			if uuid == target_uuid and ts >= start_ns:
				return ts - start_ns
		time.sleep(0.005)
	return -1


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="Network datapath pipeline benchmark")
	ap.add_argument("--runs", type=int, default=3)
	ap.add_argument("--infer-count", type=int, default=100000)
	ap.add_argument("--train-n", type=int, default=20000)
	ap.add_argument("--train-steps", type=int, default=20)
	ap.add_argument("--train-lr", type=float, default=0.01)
	ap.add_argument("--ifname", default="lo")
	ap.add_argument("--port", type=int, default=0)
	ap.add_argument("--rebuild", action="store_true")
	ap.add_argument("--out", default=str(Path.home() / "net_policy_pipeline.csv"))
	args = ap.parse_args(argv)

	ensure_tmp_writable()
	build_suanzi_bpf()
	load_suanzi_module()
	liteflow_build_all()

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
			pin_dir = Path("/sys/fs/bpf/suanzi_tc_policy")
			s_build = 0
			if args.rebuild:
				bs = time.perf_counter_ns()
				sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "clean"], check=True)
				sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"], check=True)
				be = time.perf_counter_ns()
				s_build = be - bs

			ls0 = time.perf_counter_ns()
			obj = ROOT / "drivers" / "suanzi" / "bpf" / "tc" / "tc_qos_nf6_2_kfunc_policy.bpf.o"
			load_and_pin(obj, pin_dir)
			init_tc_weights(pin_dir)
			set_tc_version(pin_dir, 1)
			attach_tc(pin_dir, str(args.ifname))
			ls1 = time.perf_counter_ns()
			s_load = ls1 - ls0

			start = time.perf_counter_ns()
			inf_start = time.perf_counter_ns()
			server, port = start_tcp_server(3.0, int(args.port))
			time.sleep(0.05)
			send_tcp(int(args.infer_count), 1.5, port)
			inf_end = time.perf_counter_ns()
			s_infer = inf_end - inf_start
			train_mlp_4_8_1(TrainCfg(n=int(args.train_n), steps=int(args.train_steps), lr=float(args.train_lr), seed=1000 + i))
			commit_ns = time.perf_counter_ns()
			update_tc_w2(pin_dir, 288 if (i % 2) else 256)
			set_tc_version(pin_dir, 2)
			update_to_infer = suanzi_wait_for_version(pin_dir, 2, commit_ns, port)
			server.join(timeout=3.5)
			end = time.perf_counter_ns()
			suanzi_total = end - start
			detach_tc(str(args.ifname))
			sh(["sudo", "rm", "-rf", str(pin_dir)], check=False)

			lf_build = 0
			if args.rebuild:
				bs = time.perf_counter_ns()
				ksym = str(LITEFLOW / "build" / "datapath" / "Module.symvers")
				sh([
					"make",
					"-C",
					f"/lib/modules/{os.uname().release}/build",
					f"M={str(LITEFLOW / 'bench')}",
					f"KBUILD_EXTRA_SYMBOLS={ksym}",
					"modules",
				], check=True)
				be = time.perf_counter_ns()
				lf_build = be - bs

			lf_load_start = time.perf_counter_ns()
			start = time.perf_counter_ns()
			liteflow_nf_setup()
			lf_load_end = time.perf_counter_ns()
			lf_load = lf_load_end - lf_load_start

			inf_start = time.perf_counter_ns()
			server, port = start_tcp_server(3.0, int(args.port))
			time.sleep(0.05)
			send_tcp(int(args.infer_count), 1.5, port)
			inf_end = time.perf_counter_ns()
			lf_infer = inf_end - inf_start
			train_mlp_4_8_1(TrainCfg(n=int(args.train_n), steps=int(args.train_steps), lr=float(args.train_lr), seed=2000 + i))
			commit_ns = time.perf_counter_ns()
			liteflow_switch_model2_inplace()
			update_to_infer_lf = liteflow_wait_for_uuid(2, commit_ns, port)
			server.join(timeout=3.5)
			end = time.perf_counter_ns()
			liteflow_total = end - start
			liteflow_nf_teardown()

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
