"""Layout metadata helpers for Suanzi eBPF models."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List


LAYOUT_MAGIC = 0x53555A4C  # 'SUZL'
LAYOUT_VERSION = 1

MAX_LAYERS = 4
MAX_DIM = 64

ACT_NONE = 0
ACT_RELU = 1
ACT_CLAMP = 2


LAYER_FMT = "<IIHHHH"
LAYER_SIZE = struct.calcsize(LAYER_FMT)
HEADER_FMT = "<IHHI"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
LAYOUT_BASE_SIZE = HEADER_SIZE + MAX_LAYERS * LAYER_SIZE
LAYOUT_PAD = (8 - (LAYOUT_BASE_SIZE % 8)) % 8
LAYOUT_SIZE = LAYOUT_BASE_SIZE + LAYOUT_PAD


@dataclass
class LayerDesc:
    w_off: int
    b_off: int
    dim_in: int
    dim_out: int
    act: int


@dataclass
class LayoutDesc:
    magic: int
    version: int
    num_layers: int
    total_elems: int
    layers: List[LayerDesc]


def build_mlp_layout(dim_in: int, dim_hidden: int, dim_out: int,
                     act_hidden: int = ACT_RELU,
                     act_out: int = ACT_CLAMP) -> List[LayerDesc]:
    if dim_in <= 0 or dim_hidden <= 0 or dim_out <= 0:
        raise ValueError("invalid dims")
    if dim_in > MAX_DIM or dim_hidden > MAX_DIM or dim_out > MAX_DIM:
        raise ValueError("dims exceed MAX_DIM")

    w0 = 0
    b0 = w0 + dim_in * dim_hidden
    w1 = b0 + dim_hidden
    b1 = w1 + dim_hidden * dim_out

    return [
        LayerDesc(w_off=w0, b_off=b0, dim_in=dim_in, dim_out=dim_hidden, act=act_hidden),
        LayerDesc(w_off=w1, b_off=b1, dim_in=dim_hidden, dim_out=dim_out, act=act_out),
    ]


def total_elems(layers: List[LayerDesc]) -> int:
    if not layers:
        return 0
    last = layers[-1]
    return int(last.b_off + last.dim_out)


def pack_layout(layers: List[LayerDesc], version: int = LAYOUT_VERSION) -> bytes:
    if not layers:
        raise ValueError("no layers")
    if len(layers) > MAX_LAYERS:
        raise ValueError("too many layers")
    total = total_elems(layers)
    if total <= 0:
        raise ValueError("total elems invalid")

    payload = struct.pack(HEADER_FMT, LAYOUT_MAGIC, version, len(layers), total)
    for layer in layers:
        payload += struct.pack(
            LAYER_FMT,
            int(layer.w_off),
            int(layer.b_off),
            int(layer.dim_in),
            int(layer.dim_out),
            int(layer.act),
            0,
        )
    # pad
    for _ in range(MAX_LAYERS - len(layers)):
        payload += struct.pack(LAYER_FMT, 0, 0, 0, 0, 0, 0)
    if LAYOUT_PAD:
        payload += b"\x00" * LAYOUT_PAD
    return payload


def unpack_layout(payload: bytes) -> LayoutDesc:
    if len(payload) < LAYOUT_BASE_SIZE:
        raise ValueError("layout payload too small")
    magic, version, num_layers, total = struct.unpack(HEADER_FMT, payload[:HEADER_SIZE])
    layers: List[LayerDesc] = []
    offset = HEADER_SIZE
    for _ in range(MAX_LAYERS):
        chunk = payload[offset:offset + LAYER_SIZE]
        w_off, b_off, dim_in, dim_out, act, _reserved = struct.unpack(LAYER_FMT, chunk)
        layers.append(
            LayerDesc(
                w_off=int(w_off),
                b_off=int(b_off),
                dim_in=int(dim_in),
                dim_out=int(dim_out),
                act=int(act),
            )
        )
        offset += LAYER_SIZE
    return LayoutDesc(
        magic=int(magic),
        version=int(version),
        num_layers=int(num_layers),
        total_elems=int(total),
        layers=layers[: int(num_layers)],
    )
