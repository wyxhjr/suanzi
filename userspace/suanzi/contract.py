"""Contract format used by the fixed eBPF policy evaluator."""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Union


CONTRACT_FMT = "<IIIIIIHHHHiiiiiiiiII"
CONTRACT_SIZE = struct.calcsize(CONTRACT_FMT)


def hash_u32(value: Union[str, int]) -> int:
	if isinstance(value, int):
		return value & 0xFFFFFFFF
	return zlib.crc32(value.encode("utf-8")) & 0xFFFFFFFF


def checksum_weights(weights_flat: bytes) -> int:
	return zlib.crc32(weights_flat) & 0xFFFFFFFF


@dataclass
class PolicyContract:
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

	def to_json(self) -> Dict[str, object]:
		return {
			"model_id": self.model_id,
			"model_version": self.model_version,
			"feature_schema_id": self.feature_schema_id,
			"opset_id": self.opset_id,
			"quant_id": self.quant_id,
			"checksum": self.checksum,
			"dim_in": self.dim_in,
			"dim_out": self.dim_out,
			"dim_hidden": self.dim_hidden,
			"shift": self.shift,
			"bounds": {
				"input_min_q": self.input_min_q,
				"input_max_q": self.input_max_q,
				"hidden_min_q": self.hidden_min_q,
				"hidden_max_q": self.hidden_max_q,
				"output_min_q": self.output_min_q,
				"output_max_q": self.output_max_q,
				"weight_min_q": self.weight_min_q,
				"weight_max_q": self.weight_max_q,
			},
			"max_linf_q": self.max_linf_q,
			"min_update_ms": self.min_update_ms,
		}


def build_contract(*,
			 model_id: int,
			 model_version: int,
			 feature_schema_id: Union[str, int],
			 opset_id: Union[str, int],
			 quant_id: Union[str, int],
			 checksum: int,
			 dim_in: int,
			 dim_out: int,
			 dim_hidden: int,
			 shift: int,
			 input_bounds: tuple[int, int],
			 hidden_bounds: tuple[int, int],
			 output_bounds: tuple[int, int],
			 weight_bounds: tuple[int, int],
			 max_linf_q: int,
			 min_update_ms: int) -> PolicyContract:
	return PolicyContract(
		model_id=int(model_id),
		model_version=int(model_version),
		feature_schema_id=hash_u32(feature_schema_id),
		opset_id=hash_u32(opset_id),
		quant_id=hash_u32(quant_id),
		checksum=int(checksum),
		dim_in=int(dim_in),
		dim_out=int(dim_out),
		dim_hidden=int(dim_hidden),
		shift=int(shift),
		input_min_q=int(input_bounds[0]),
		input_max_q=int(input_bounds[1]),
		hidden_min_q=int(hidden_bounds[0]),
		hidden_max_q=int(hidden_bounds[1]),
		output_min_q=int(output_bounds[0]),
		output_max_q=int(output_bounds[1]),
		weight_min_q=int(weight_bounds[0]),
		weight_max_q=int(weight_bounds[1]),
		max_linf_q=int(max_linf_q),
		min_update_ms=int(min_update_ms),
	)


def pack_contract(contract: PolicyContract) -> bytes:
	return struct.pack(
		CONTRACT_FMT,
		int(contract.model_id),
		int(contract.model_version),
		int(contract.feature_schema_id),
		int(contract.opset_id),
		int(contract.quant_id),
		int(contract.checksum),
		int(contract.dim_in),
		int(contract.dim_out),
		int(contract.dim_hidden),
		int(contract.shift),
		int(contract.input_min_q),
		int(contract.input_max_q),
		int(contract.hidden_min_q),
		int(contract.hidden_max_q),
		int(contract.output_min_q),
		int(contract.output_max_q),
		int(contract.weight_min_q),
		int(contract.weight_max_q),
		int(contract.max_linf_q),
		int(contract.min_update_ms),
	)


def unpack_contract(payload: bytes) -> Dict[str, int]:
	fields = struct.unpack(CONTRACT_FMT, payload[:CONTRACT_SIZE])
	return {
		"model_id": fields[0],
		"model_version": fields[1],
		"feature_schema_id": fields[2],
		"opset_id": fields[3],
		"quant_id": fields[4],
		"checksum": fields[5],
		"dim_in": fields[6],
		"dim_out": fields[7],
		"dim_hidden": fields[8],
		"shift": fields[9],
		"input_min_q": fields[10],
		"input_max_q": fields[11],
		"hidden_min_q": fields[12],
		"hidden_max_q": fields[13],
		"output_min_q": fields[14],
		"output_max_q": fields[15],
		"weight_min_q": fields[16],
		"weight_max_q": fields[17],
		"max_linf_q": fields[18],
		"min_update_ms": fields[19],
	}


def load_contract_json(path: str | Path) -> PolicyContract:
	data = json.loads(Path(path).read_text(encoding="utf-8"))
	bounds = data.get("bounds", {})
	return PolicyContract(
		model_id=int(data.get("model_id", 0)),
		model_version=int(data.get("model_version", 0)),
		feature_schema_id=int(data.get("feature_schema_id", 0)),
		opset_id=int(data.get("opset_id", 0)),
		quant_id=int(data.get("quant_id", 0)),
		checksum=int(data.get("checksum", 0)),
		dim_in=int(data.get("dim_in", 0)),
		dim_out=int(data.get("dim_out", 0)),
		dim_hidden=int(data.get("dim_hidden", 0)),
		shift=int(data.get("shift", 8)),
		input_min_q=int(bounds.get("input_min_q", -32768)),
		input_max_q=int(bounds.get("input_max_q", 32767)),
		hidden_min_q=int(bounds.get("hidden_min_q", -32768)),
		hidden_max_q=int(bounds.get("hidden_max_q", 32767)),
		output_min_q=int(bounds.get("output_min_q", -32768)),
		output_max_q=int(bounds.get("output_max_q", 32767)),
		weight_min_q=int(bounds.get("weight_min_q", -32768)),
		weight_max_q=int(bounds.get("weight_max_q", 32767)),
		max_linf_q=int(data.get("max_linf_q", 0)),
		min_update_ms=int(data.get("min_update_ms", 0)),
	)


def verify_contract(contract: PolicyContract, active: Optional[Dict[str, int]]) -> None:
	if contract.shift != 8:
		raise ValueError("shift must be 8")
	if active is None or active.get("model_id", 0) == 0:
		return
	if contract.feature_schema_id != active.get("feature_schema_id"):
		raise ValueError("feature_schema_id mismatch")
	if contract.opset_id != active.get("opset_id"):
		raise ValueError("opset_id mismatch")
	if contract.quant_id != active.get("quant_id"):
		raise ValueError("quant_id mismatch")
	if contract.dim_in != active.get("dim_in"):
		raise ValueError("dim_in mismatch")
	if contract.dim_out != active.get("dim_out"):
		raise ValueError("dim_out mismatch")
	if contract.dim_hidden != active.get("dim_hidden"):
		raise ValueError("dim_hidden mismatch")
	if contract.model_version <= active.get("model_version", 0):
		raise ValueError("model_version must be monotonic")
