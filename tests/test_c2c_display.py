# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep Linux NUMA placement separate from per-process GPU counters."""

import json
import unittest
from unittest.mock import patch

from textual.widgets import Static

from gputaskman.app import GpuTaskManager
from gputaskman.collector import ProcRow, Snapshot
from gputaskman.grace import C2CTopology, NumaResidency
from gputaskman.pdh import ProcGpu
from gputaskman.procinfo import ProcDetail
from gputaskman.report import dump, to_text

MiB = 1 << 20
GiB = 1 << 30


def snapshot():
    row = ProcRow(42, "python", "compute", ProcGpu(dedicated=700 * MiB), ProcDetail(42))
    return Snapshot(100.0, None, [], None, "", "", 96 * GiB, 90 * GiB, None, [row], backend="nvml")


class C2CReportTests(unittest.TestCase):
    def test_mappings_do_not_increase_vram_or_shared_memory(self):
        s = snapshot()
        s.c2c = C2CTopology({0: 480 * GiB}, 1, "online")
        s.procs[0].numa = NumaResidency({0: 3 * GiB}, 100 * MiB, 97.0)
        data = json.loads(dump(s, True))
        self.assertEqual(data["c2c"]["cpu_total_bytes"], {"0": 480 * GiB})
        self.assertEqual(data["c2c"]["hbm_node"], 1)
        p = data["processes"][0]
        self.assertEqual(p["numa"], {"cpu_bytes": {"0": 3 * GiB}, "hbm_bytes": 100 * MiB,
                                     "sampled_at": 97.0, "reason": ""})
        self.assertEqual(p["vram_bytes"], 700 * MiB)
        self.assertIsNone(p["shared_bytes"])
        self.assertEqual(data["attributed"], 700 * MiB)
        text = to_text(s)
        self.assertIn("HBM on NUMA node N1", text)
        self.assertIn("CPU RAM N0 3.00 GB   mapped HBM 100 MB (cached 3.0s ago)", text)
        self.assertIn("ordinary process memory", text)
        self.assertIn("overlap NVML VRAM", text)
        self.assertNotIn("spill", text)

    def test_cpu_only_nodes_and_host_pid(self):
        s = snapshot()
        s.c2c = C2CTopology({1: 480 * GiB, 0: 480 * GiB}, None, "not_exposed")
        s.procs[0].numa = NumaResidency({0: 0, 1: 65536}, None, 100.0)
        s.procs.append(ProcRow(42, "host", "compute", ProcGpu(), ProcDetail(42), host=True, origin="nvml"))
        local, host = json.loads(dump(s, True))["processes"]
        self.assertEqual(local["numa"]["cpu_bytes"], {"0": 0, "1": 65536})
        self.assertIsNone(local["numa"]["hbm_bytes"])
        self.assertNotIn("numa", host)
        text = to_text(s)
        self.assertIn("CPU capacity N0 480.00 GB, N1 480.00 GB", text)
        self.assertIn("HBM not visible as a NUMA node", text)
        self.assertIn("CPU RAM N0 0 MB, N1 <1 MB", text)
        self.assertNotIn("mapped hbm", text.lower())
        self.assertNotIn("cached", text)

    def test_unavailable_placement_and_unidentified_hbm(self):
        s = snapshot()
        s.c2c = C2CTopology({0: 480 * GiB}, None, "unknown", "No matching node")
        s.procs[0].numa = NumaResidency(None, None, None, "Permission denied")
        self.assertIsNone(json.loads(dump(s, True))["processes"][0]["numa"]["cpu_bytes"])
        text = to_text(s)
        self.assertIn("HBM NUMA node unknown (No matching node)", text)
        self.assertIn("CPU RAM n/a (Permission denied)", text)

    def test_ordinary_nvml_output_omits_placement(self):
        s = snapshot()
        data = json.loads(dump(s, True))
        self.assertNotIn("c2c", data)
        self.assertNotIn("numa", data["processes"][0])
        self.assertNotIn("C2C", to_text(s))
        self.assertNotIn("NUMA", to_text(s))


class C2CAppTests(unittest.IsolatedAsyncioTestCase):
    async def test_device_and_selected_process(self):
        s = snapshot()
        s.c2c = C2CTopology({0: 480 * GiB}, 1, "online")
        s.procs[0].numa = NumaResidency({0: GiB}, 0, 100.0)
        with patch("gputaskman.app.BACKEND", "nvml"), patch.object(GpuTaskManager, "poll"):
            app = GpuTaskManager(system=False)
            app.selected_key = s.procs[0].key
            async with app.run_test(size=(140, 42)) as pilot:
                app.apply(s)
                await pilot.pause()
                device = app.query_one("#device", Static).content
                inspector = app.query_one("#inspector", Static).content
                self.assertIn("HBM on NUMA node N1", "\n".join(line.plain for line in device.renderables))
                text = "\n".join(getattr(line, "plain", "") for line in inspector.renderables)
                self.assertIn("VRAM 700 MB", text)
                self.assertIn("CPU RAM N0 1.00 GB   mapped HBM 0 MB", text)
                self.assertIn("cannot show GPU access", text)
