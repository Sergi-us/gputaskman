---
name: verify
description: Verify gputaskman changes with hardware-independent WSL2 replay and report what still needs a physical GPU.
---

From the repository root, run `pwsh -NoProfile -File .\scripts\verify.ps1`. Without PowerShell,
run `uv run --locked python -m unittest -v tests.test_wslhost`. Require both cases below to
run and pass. A nonzero exit, missing case or skip is not a pass.

- **Replay:** `tests/test_wslhost.py` reuses rounded context sizes and ordering measured on
  WSL2. PIDs, times and the Windows counter envelope are synthetic. The new job shows `512 MB*`;
  the older jobs stay `3.05 GB?` and `2.12 GB?`. JSON keeps all three inferred and counts
  the `5.67 GB` VM total only once.
- **Synthetic regression:** An invalid VM memory reading must show `n/a` with a reason and
  `null` for the total and guest inference, not a partial 3 GiB. The next complete sample recovers.

Run the focused tests for the actual change too. For a failure, report the failing case and
expected versus observed behavior; fix the cause and rerun rather than weakening the check.
Use only sanitized fixtures, never raw process lists, command lines, paths or uploads.
Report `git rev-parse HEAD`, any uncommitted changes, commands, results and limits. Replay
checks reporting, not live collection or drivers. Follow [AGENTS.md](../../../AGENTS.md#verify)
for the full suite and separate hardware evidence.
