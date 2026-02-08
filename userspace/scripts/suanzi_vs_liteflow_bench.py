#!/usr/bin/env python3
"""Run a reproducible Suanzi vs LiteFlow inference benchmark.

Benchmarks a single shared model: MLP 4->8->1 (Q8.8, ReLU).

- Suanzi: TC classifier on lo ingress; measures inference-only latency inside BPF.
	- kfunc: tc_qos_mlp4_8_1_kfunc
- LiteFlow: netfilter LOCAL_IN hook; measures lf_query_model() latency.

Outputs a CSV and a short markdown summary.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
LITEFLOW = Path("/home/wangyuexiang/liteflow")


def sh(cmd: list[str], *, check: bool = True, capture: bool = False, cwd: Path | None = None) -> subprocess.CompletedProcess:
	return subprocess.run(
		cmd,
		check=check,
		cwd=str(cwd) if cwd else None,
		text=True,
		stdout=subprocess.PIPE if capture else None,
		stderr=subprocess.STDOUT if capture else None,
	)


@dataclass
class BenchRes:
	system: str
	variant: str
	count: int
	avg_ns: int
	p50_ns: int
	p99_ns: int
	max_ns: int
	err: int


SUANZI_RE = re.compile(
	r"prog=(?P<prog>\S+)\s+count=(?P<count>\d+)\s+avg_ns=(?P<avg>[0-9.]+)\s+"
	r"p50_ns~(?P<p50>\d+)\s+p99_ns~(?P<p99>\d+)\s+max_ns=(?P<max>\d+)\s+err=(?P<err>\d+)"
)

LITEFLOW_RE = re.compile(
	r"count=(?P<count>\d+)\s+avg_ns=(?P<avg>\d+)\s+p50_ns=(?P<p50>\d+)\s+p99_ns=(?P<p99>\d+)\s+max_ns=(?P<max>\d+)\s+err=(?P<err>\d+)"
)


def parse_suanzi(out: str) -> BenchRes:
	m = SUANZI_RE.search(out)
	if not m:
		raise ValueError(f"failed to parse suanzi output: {out!r}")
	prog = m.group("prog")
	return BenchRes(
		system="suanzi",
		variant=str(prog),
		count=int(m.group("count")),
		avg_ns=int(float(m.group("avg"))),
		p50_ns=int(m.group("p50")),
		p99_ns=int(m.group("p99")),
		max_ns=int(m.group("max")),
		err=int(m.group("err")),
	)


def parse_liteflow(out: str) -> BenchRes:
	m = LITEFLOW_RE.search(out)
	if not m:
		raise ValueError(f"failed to parse liteflow output: {out!r}")
	return BenchRes(
		system="liteflow",
		variant="lf_query_model_nf",
		count=int(m.group("count")),
		avg_ns=int(m.group("avg")),
		p50_ns=int(m.group("p50")),
		p99_ns=int(m.group("p99")),
		max_ns=int(m.group("max")),
		err=int(m.group("err")),
	)


def build_suanzi() -> None:
	sh(["make", "-C", str(ROOT / "drivers" / "suanzi" / "bpf"), "all"], check=True)
	sh(["make", "-C", str(ROOT), "O=out", "M=drivers/suanzi", "modules"], check=True)


def load_suanzi_module() -> None:
	ko = ROOT / "out" / "drivers" / "suanzi" / "suanzi_nnos.ko"
	cp = sh(["lsmod"], check=True, capture=True)
	if cp.stdout and "suanzi_nnos" in cp.stdout:
		return
	sh(["sudo", "insmod", str(ko)], check=True)


def run_suanzi_variant(prog: str, count: int, duration: float) -> BenchRes:
	cmd = [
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
	]
	cp = sh(cmd, check=True, capture=True)
	return parse_suanzi(cp.stdout or "")


def build_liteflow() -> None:
	# Rebuild datapath modules (LF_BENCH is enabled in datapath/Makefile).
	sh(["make", "-C", str(LITEFLOW / "build" / "datapath"), "clean"], check=False)
	sh(["make", "-C", str(LITEFLOW / "build" / "datapath"), "all"], check=True)
	# Bench modules depend on lf_kernel symbol versions.
	ksym = str(LITEFLOW / "build" / "datapath" / "Module.symvers")
	sh(["make", "-C", "/lib/modules/%s/build" % os.uname().release, "M=%s" % str(LITEFLOW / "bench"), f"KBUILD_EXTRA_SYMBOLS={ksym}", "clean"], check=False)
	sh(["make", "-C", "/lib/modules/%s/build" % os.uname().release, "M=%s" % str(LITEFLOW / "bench"), f"KBUILD_EXTRA_SYMBOLS={ksym}", "modules"], check=True)


def run_liteflow(count: int) -> BenchRes:
	# Load order: core -> bench hook -> model
	sh(["sudo", "rmmod", "lf_bench_nf"], check=False)
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=False)
	sh(["sudo", "rmmod", "lf_kernel"], check=False)

	sh(["sudo", "insmod", str(LITEFLOW / "build" / "datapath" / "lf_kernel.ko")], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_bench_nf.ko")], check=True)
	sh(["sudo", "insmod", str(LITEFLOW / "bench" / "lf_model_mlp_1.ko")], check=True)

	# Drive a fixed number of UDP packets to 127.0.0.1:9.
	sh([
		"python3",
		"-c",
		(
			"import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); "
			"payload=b'x'*200; "
			"\nfor _ in range(%d): s.sendto(payload,('127.0.0.1',9))\n"
		)
		% int(count),
	], check=True)

	# Allow softirq processing to catch up.
	time.sleep(0.05)

	cp = sh(["cat", "/proc/lf_bench"], check=True, capture=True)
	res = parse_liteflow(cp.stdout or "")

	sh(["sudo", "rmmod", "lf_bench_nf"], check=True)
	sh(["sudo", "rmmod", "lf_model_mlp_1"], check=True)
	sh(["sudo", "rmmod", "lf_kernel"], check=True)
	return res


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description="Suanzi vs LiteFlow benchmark")
	ap.add_argument("--runs", type=int, default=5)
	ap.add_argument("--count", type=int, default=200000)
	ap.add_argument("--duration", type=float, default=1.0)
	ap.add_argument("--out", default=str(Path.home() / "suanzi_vs_liteflow.csv"))
	args = ap.parse_args(argv)

	build_suanzi()
	load_suanzi_module()
	build_liteflow()

	out_csv = Path(str(args.out))
	out_csv.parent.mkdir(parents=True, exist_ok=True)

	rows: list[BenchRes] = []
	for i in range(int(args.runs)):
		rows.append(run_suanzi_variant("mlp4_8_1_kfunc", int(args.count), float(args.duration)))
		rows.append(run_liteflow(int(args.count)))
		time.sleep(0.2)

	with out_csv.open("w", newline="") as f:
		w = csv.writer(f)
		w.writerow(["system", "variant", "count", "avg_ns", "p50_ns", "p99_ns", "max_ns", "err"])
		for r in rows:
			w.writerow([r.system, r.variant, r.count, r.avg_ns, r.p50_ns, r.p99_ns, r.max_ns, r.err])

	print(str(out_csv))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
