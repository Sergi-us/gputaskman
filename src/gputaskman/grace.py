# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Linux NUMA placement on C2C systems. A resident mapping is not evidence of GPU access."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import psutil


@dataclass(frozen=True)
class C2CTopology:
    cpu_total_bytes: dict[int, int]
    hbm_node: int | None
    hbm_status: str  # online | not_exposed | unknown
    reason: str = ""


@dataclass(frozen=True)
class NumaResidency:
    cpu_bytes: dict[int, int] | None
    hbm_bytes: int | None
    sampled_at: float | None
    reason: str = ""


def topology(gpu_node: int | None, root: Path = Path("/sys/devices/system/node")) -> C2CTopology:
    """Only NVML can identify this GPU's HBM. Memory-only nodes can also belong to peers."""
    cpu = {}
    memory_only = set()
    try:
        for path in root.glob("node[0-9]*"):
            node = int(path.name[4:])
            info = (path / "meminfo").read_text()
            match = re.search(rf"^Node\s+{node}\s+MemTotal:\s+(\d+) kB$", info, re.M)
            if not match:
                raise ValueError
            size = int(match[1]) * 1024
            if not size:  # Zero-capacity placeholders can exist even with HBM hidden.
                continue
            if (path / "cpulist").read_text().strip():
                cpu[node] = size
            else:
                memory_only.add(node)
    except (OSError, ValueError):
        return C2CTopology({}, None, "unknown", "Cannot read NUMA node capacities from sysfs")
    if not cpu:
        return C2CTopology({}, None, "unknown", "No CPU memory nodes visible in sysfs")
    if gpu_node in memory_only:
        return C2CTopology(cpu, gpu_node, "online")
    if not memory_only and gpu_node is None:
        return C2CTopology(cpu, None, "not_exposed")
    return C2CTopology(cpu, None, "unknown", "NVML could not be paired with a memory-only NUMA node")


def _node_bytes(lines: BinaryIO, deadline: float | None) -> dict[int, int]:
    totals = {}
    for line in lines:
        # A page-table walk can block inside the kernel. Stop between lines and discard partial totals.
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError
        if not line.endswith(b"\n"):
            raise ValueError  # Incomplete record, even if the last page count looks valid.
        if b" N" not in line:
            continue
        pages = {}
        unit = None
        for token in line.split():
            if token.startswith(b"N"):
                match = re.fullmatch(rb"N(\d+)=(\d+)", token)
                if not match or int(match[1]) in pages:
                    raise ValueError
                pages[int(match[1])] = int(match[2])
            elif token.startswith(b"kernelpagesize_kB="):
                size = token.partition(b"=")[2]
                if unit is not None or not size.isdigit():
                    raise ValueError
                unit = int(size) * 1024
        if not unit:
            raise ValueError
        for node, count in pages.items():
            totals[node] = totals.get(node, 0) + count * unit
    if not totals:
        raise ValueError
    return totals


def read_residency(pid: int, create_time: float, topology: C2CTopology,
                   deadline: float | None = None) -> NumaResidency:
    """Read one local PID. Never substitute a host PID or add mapped pages to NVML."""
    now = time.time()
    if not topology.cpu_total_bytes:
        return NumaResidency(None, None, now, topology.reason)
    if not create_time:
        return NumaResidency(None, None, now, "Process start time unavailable")
    try:
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError
        with open(f"/proc/{pid}/numa_maps", "rb") as stream:
            counts = _node_bytes(stream, deadline)
        # ProcInspector checked the start time before the scan. Check it again after the walk.
        if psutil.Process(pid).create_time() != create_time:
            return NumaResidency(None, None, now, "Process changed during NUMA scan")
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError
    except TimeoutError:
        return NumaResidency(None, None, now, "NUMA scan exceeded the refresh budget")
    except (OSError, psutil.Error):
        return NumaResidency(None, None, now, "Cannot read numa_maps or verify the process")
    except ValueError:
        return NumaResidency(None, None, now, "Missing or invalid NUMA page counts or page sizes")
    cpu = {node: counts.get(node, 0) for node in topology.cpu_total_bytes}
    hbm = counts.get(topology.hbm_node, 0) if topology.hbm_node is not None else None
    return NumaResidency(cpu, hbm, now)
