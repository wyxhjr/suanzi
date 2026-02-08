"""Pinned BPF map access helpers (libbpf + bpf() syscall).

Keep this small and dependency-light: ctypes + libbpf.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional


BPF_MAP_LOOKUP_ELEM = 1
BPF_MAP_UPDATE_ELEM = 2
BPF_MAP_LOOKUP_AND_DELETE_ELEM = 21

SYS_BPF = getattr(os, "SYS_bpf", 321)

libc = ctypes.CDLL("libc.so.6", use_errno=True)

try:
	libbpf = ctypes.CDLL("libbpf.so.1", use_errno=True)
except OSError:
	libbpf = ctypes.CDLL("libbpf.so", use_errno=True)


class _BpfAttr(ctypes.Structure):
	_fields_ = [
		("map_fd", ctypes.c_uint32),
		("key", ctypes.c_uint64),
		("value", ctypes.c_uint64),
		("flags", ctypes.c_uint64),
	]


class _BpfMapInfo(ctypes.Structure):
	_fields_ = [
		("type", ctypes.c_uint32),
		("id", ctypes.c_uint32),
		("key_size", ctypes.c_uint32),
		("value_size", ctypes.c_uint32),
		("max_entries", ctypes.c_uint32),
		("map_flags", ctypes.c_uint32),
	]


bpf_obj_get = libbpf.bpf_obj_get
bpf_obj_get.argtypes = [ctypes.c_char_p]
bpf_obj_get.restype = ctypes.c_int

bpf_obj_get_info_by_fd = libbpf.bpf_obj_get_info_by_fd
bpf_obj_get_info_by_fd.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
bpf_obj_get_info_by_fd.restype = ctypes.c_int


libbpf_num_possible_cpus = libbpf.libbpf_num_possible_cpus
libbpf_num_possible_cpus.argtypes = []
libbpf_num_possible_cpus.restype = ctypes.c_int


def num_possible_cpus() -> int:
	n = int(libbpf_num_possible_cpus())
	if n <= 0:
		# Extremely defensive; libbpf should never return <= 0.
		return 1
	return n


def get_map_fd(path: str | Path) -> int:
	fd = bpf_obj_get(str(path).encode())
	if fd < 0:
		raise OSError(ctypes.get_errno(), f"bpf_obj_get failed: {path}")
	return int(fd)


def _get_map_info(fd: int) -> _BpfMapInfo:
	info = _BpfMapInfo()
	info_len = ctypes.c_uint32(ctypes.sizeof(info))
	ret = bpf_obj_get_info_by_fd(fd, ctypes.byref(info), ctypes.byref(info_len))
	if ret != 0:
		raise OSError(ctypes.get_errno(), "bpf_obj_get_info_by_fd failed")
	return info


def get_map_value_size(fd: int) -> int:
	return int(_get_map_info(fd).value_size)


def get_map_max_entries(fd: int) -> int:
	return int(_get_map_info(fd).max_entries)


def map_lookup(fd: int, key: bytes, value_size: int) -> Optional[bytes]:
	key_buf = ctypes.create_string_buffer(key)
	val_buf = ctypes.create_string_buffer(value_size)
	attr = _BpfAttr(map_fd=fd, key=ctypes.addressof(key_buf), value=ctypes.addressof(val_buf), flags=0)
	ret = libc.syscall(SYS_BPF, BPF_MAP_LOOKUP_ELEM, ctypes.byref(attr), ctypes.sizeof(attr))
	if ret != 0:
		return None
	return bytes(val_buf.raw)


def map_lookup_percpu(fd: int, key: bytes, value_size: int) -> Optional[list[bytes]]:
	"""Lookup element from PERCPU maps.

	The kernel returns one value blob per possible CPU, concatenated.
	"""
	ncpu = num_possible_cpus()
	key_buf = ctypes.create_string_buffer(key)
	val_buf = ctypes.create_string_buffer(value_size * ncpu)
	attr = _BpfAttr(map_fd=fd, key=ctypes.addressof(key_buf), value=ctypes.addressof(val_buf), flags=0)
	ret = libc.syscall(SYS_BPF, BPF_MAP_LOOKUP_ELEM, ctypes.byref(attr), ctypes.sizeof(attr))
	if ret != 0:
		return None
	raw = bytes(val_buf.raw)
	return [raw[i * value_size:(i + 1) * value_size] for i in range(ncpu)]


def map_update(fd: int, key: bytes, value: bytes, flags: int = 0) -> None:
	key_buf = ctypes.create_string_buffer(key)
	val_buf = ctypes.create_string_buffer(value)
	attr = _BpfAttr(map_fd=fd, key=ctypes.addressof(key_buf), value=ctypes.addressof(val_buf), flags=flags)
	ret = libc.syscall(SYS_BPF, BPF_MAP_UPDATE_ELEM, ctypes.byref(attr), ctypes.sizeof(attr))
	if ret != 0:
		raise OSError(ctypes.get_errno(), "bpf_map_update_elem failed")


def map_lookup_and_delete(fd: int, value_size: int) -> Optional[bytes]:
	"""Pop one element from QUEUE/STACK maps.

	Queue/stack maps ignore key; userspace uses LOOKUP_AND_DELETE.
	"""
	val_buf = ctypes.create_string_buffer(value_size)
	attr = _BpfAttr(map_fd=fd, key=0, value=ctypes.addressof(val_buf), flags=0)
	ret = libc.syscall(SYS_BPF, BPF_MAP_LOOKUP_AND_DELETE_ELEM, ctypes.byref(attr), ctypes.sizeof(attr))
	if ret != 0:
		return None
	return bytes(val_buf.raw)
