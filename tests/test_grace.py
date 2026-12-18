# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Linux C2C discovery and placement, without GPU or procfs requirements."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from gputaskman import collector, grace, linux
from gputaskman.dxgi import Adapter, VENDOR_NVIDIA
from gputaskman.pdh import ProcGpu
from gputaskman.procinfo import ProcDetail, ProcInspector

MiB = 1 << 20
BUS = "00000009:01:00.0"
KEY = linux.pci_key(BUS)
ONLINE = grace.C2CTopology({0: 480 << 30}, 1, "online")


class TopologyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def node(self, number, cpus="", kb=1024):
        path = self.root / f"node{number}"
        path.mkdir()
        (path / "meminfo").write_text(f"Node {number} MemTotal:       {kb} kB\n")
        (path / "cpulist").write_text(cpus + "\n")

    def test_two_cpu_nodes_and_empty_placeholders(self):
        self.node(0, "0-71")
        self.node(1, "72-143")
        self.node(4, kb=0)
        self.assertEqual(grace.topology(None, self.root),
                         grace.C2CTopology({0: MiB, 1: MiB}, None, "not_exposed"))

    def test_only_the_paired_memory_node_is_hbm(self):
        self.node(0, "0-71")
        self.node(1)
        self.node(2)
        self.assertEqual(grace.topology(2, self.root), grace.C2CTopology({0: MiB}, 2, "online"))
        for gpu_node in (None, 0, 9):
            t = grace.topology(gpu_node, self.root)
            self.assertEqual(t.hbm_status, "unknown")
            self.assertIsNone(t.hbm_node)
            self.assertEqual(t.cpu_total_bytes, {0: MiB})
            self.assertTrue(t.reason)

    def test_incomplete_sysfs_is_unavailable(self):
        self.node(0, "0-71")
        self.node(1)
        (self.root / "node1" / "cpulist").unlink()
        t = grace.topology(1, self.root)
        self.assertTrue(t.reason)
        self.assertIsNone(grace.read_residency(42, 1, t).cpu_bytes)

    def test_c2c_requires_a_unique_matching_device_and_native_linux(self):
        counters = linux.LinuxCounters.__new__(linux.LinuxCounters)
        counters.wsl = False
        counters._devices = [(linux.pci_key("0000:01:00.0"), "other"), (KEY, "selected")]
        with patch.object(linux, "N") as nv, patch.object(linux, "topology", return_value=ONLINE) as probe:
            nv.nvmlDeviceGetPciInfo.return_value.busId = BUS.encode()
            mode = nv.nvmlDeviceGetC2cModeInfoV
            mode.return_value.isC2cEnabled = 1
            nv.nvmlDeviceGetNumaNodeId.return_value = 1
            self.assertEqual(counters.c2c_topology(KEY), ONLINE)
            mode.assert_called_once_with("selected")
            probe.assert_called_once_with(1)
            nv.nvmlDeviceGetNumaNodeId.side_effect = RuntimeError
            counters.c2c_topology(KEY)
            probe.assert_called_with(None)
            probe.reset_mock()
            mode.return_value.isC2cEnabled = 0
            self.assertIsNone(counters.c2c_topology(KEY))
            mode.side_effect = AttributeError
            self.assertIsNone(counters.c2c_topology(KEY))
            mode.reset_mock(side_effect=True)
            mode.return_value.isC2cEnabled = 1
            self.assertIsNone(counters.c2c_topology(linux.pci_key("0000:01:00.0")))
            counters.wsl = True
            self.assertIsNone(counters.c2c_topology(KEY))
            counters.wsl = False
            counters._devices.append((KEY, "duplicate"))
            self.assertIsNone(counters.c2c_topology(KEY))
            mode.assert_not_called()
            probe.assert_not_called()


class ResidencyTests(unittest.TestCase):
    def read(self, data, start=12, deadline=None):
        with patch("builtins.open", return_value=io.BytesIO(data)), patch.object(grace.psutil, "Process") as ps:
            ps.return_value.create_time.return_value = start
            return grace.read_residency(42, 12, ONLINE, deadline)

    def test_page_size_per_mapping_and_peer_exclusion(self):
        r = self.read(b"1000 default\n"
                      b"2000 default file=/tmp/N1=3 N0=1 N1=2 kernelpagesize_kB=64\n"
                      b"3000 bind:0 anon=3 N0=3 kernelpagesize_kB=4\n"
                      b"4000 default huge N1=1 N2=5 kernelpagesize_kB=2048\n")
        self.assertEqual(r.cpu_bytes, {0: (64 + 3 * 4) * 1024})
        self.assertEqual(r.hbm_bytes, 2 * 65536 + 2 * MiB)
        self.assertEqual(self.read(b"1000 default N0=1 kernelpagesize_kB=64\n").hbm_bytes, 0)

    def test_missing_or_invalid_counts_do_not_return_partial_totals(self):
        self.assertIsNone(self.read(b"").cpu_bytes)
        self.assertIsNone(self.read(b"1000 default\n").cpu_bytes)
        prefix = b"1000 default N0=4 kernelpagesize_kB=64\n2000 default "
        for line in (b"N0=4\n", b"N0=x kernelpagesize_kB=4\n", b"N0=1 N0=2 kernelpagesize_kB=4\n",
                     b"N1=3 kernelpagesize_kB=0\n", b"N1=3 kernelpagesize_kB=6"):
            with self.subTest(line=line):
                r = self.read(prefix + line)
                self.assertIsNone(r.cpu_bytes)
                self.assertIsNone(r.hbm_bytes)
                self.assertTrue(r.reason)

    def test_budget_expired_during_walk(self):
        with patch.object(grace.time, "perf_counter", side_effect=[1, 2, 3]):
            r = self.read(b"1000 default N0=1 kernelpagesize_kB=64\n" * 2, deadline=3)
        self.assertIsNone(r.cpu_bytes)
        self.assertIn("budget", r.reason)

    def test_protected_or_replaced_process(self):
        with patch("builtins.open", side_effect=PermissionError) as read:
            self.assertIsNone(grace.read_residency(42, 0, ONLINE).cpu_bytes)
            read.assert_not_called()
            self.assertIsNone(grace.read_residency(42, 12, ONLINE).cpu_bytes)
            read.assert_called_once_with("/proc/42/numa_maps", "rb")
        r = self.read(b"1000 default N0=1 kernelpagesize_kB=64\n", start=13)
        self.assertIsNone(r.cpu_bytes)
        self.assertIn("changed", r.reason)


class PlacementCollectorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(collector, "BACKEND", "nvml"))
        self.enterContext(patch.object(collector, "Nvml", return_value=Mock(ok=False)))
        self.enterContext(patch.object(collector, "AmdSmi"))
        self.enterContext(patch.object(collector, "Adl"))
        counters = self.enterContext(patch.object(collector, "GpuCounters")).return_value
        counters.drm = None
        counters.c2c_topology.return_value = ONLINE
        # Identical numeric PID in two namespaces. Only the local row has a /proc entry.
        local = ProcGpu(attributed=False, inferred=700 * MiB, inferred_by="order", available=set())
        counters.sample.return_value = ({KEY: {42: local}}, {})
        counters.host_procs = {KEY: {42: ProcGpu(dedicated=700 * MiB)}}
        adapter = Adapter(KEY, "GPU", VENDOR_NVIDIA, 96 << 30, 0, False)
        self.c = collector.Collector(adapters=[adapter], host=False)
        counters.c2c_topology.assert_called_once_with(KEY)
        self.c.inspector._refresh_ports = Mock()
        self.c.inspector.needs_scan = Mock(return_value=False)
        self.start = self.enterContext(patch("gputaskman.procinfo._create_time", return_value=12))
        self.c.inspector._new = lambda pid: ProcDetail(pid, "client", create_time=self.start.return_value)
        self.reader = self.enterContext(patch.object(collector, "read_residency"))

    def test_refresh_with_flat_vram_and_pid_reuse(self):
        first = grace.NumaResidency({0: MiB}, 0, 100)
        second = grace.NumaResidency({0: 0}, MiB, 106)
        self.reader.side_effect = [first, second, first]
        with patch.object(collector.time, "time", return_value=100) as clock:
            s = self.c.sample()
            self.assertEqual(s.attributed, 700 * MiB)
            self.assertIsNone(next(r for r in s.procs if r.host).numa)
            self.assertEqual(next(r for r in s.procs if not r.host).numa, first)
            clock.return_value += 1
            self.c.sample()
            self.reader.assert_called_once()
            clock.return_value += ProcInspector.SCAN_MIN_GAP
            s = self.c.sample()
            self.assertEqual(next(r for r in s.procs if not r.host).numa, second)
            self.assertEqual(s.attributed, 700 * MiB)
            self.start.return_value = 18
            self.c.sample()
            self.assertEqual(self.reader.call_args.args[:3], (42, 18, ONLINE))

    def test_deferred_with_no_time_left_and_complete_in_one_shot(self):
        self.c.scan_budget = 0
        local = next(r for r in self.c.sample().procs if not r.host)
        self.assertIsNone(local.numa.cpu_bytes)
        self.assertIsNone(local.numa.sampled_at)
        self.reader.assert_not_called()
        self.c.scan_budget = None
        self.c.sample()
        self.reader.assert_called_once_with(42, 12, ONLINE, None)
