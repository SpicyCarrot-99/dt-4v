"""Hardware-independent coverage for the exit status of every latency gate."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest

from bench.bench_latency import report_targets


@pytest.mark.parametrize(("values", "failed"), [
    ((45.0, 45.0, 4.999, 4.999), set()),
    ((45.001, 45.0, 4.999, 4.999), {0}),
    ((45.0, 45.001, 4.999, 4.999), {1}),
    ((45.0, 45.0, 5.0, 4.999), {2}),
    ((45.0, 45.0, 4.999, 5.0), {3}),
    ((math.nan, 46.0, 5.0, 6.0), {0, 1, 2, 3}),
])
def test_all_reported_gates_affect_exit(values, failed, capsys):
    status = report_targets(*values)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4
    assert {i for i, line in enumerate(lines) if line.endswith(": FAIL")} == failed
    assert status == int(bool(failed))


def test_single_nonfinal_failure_is_a_process_failure_even_under_optimization():
    # Exercise main() with controlled timings; no real device, model or long workload.
    root = Path(__file__).resolve().parents[1]
    probe = """
from bench import bench_latency as b
b.av = None
b._bench = lambda name, fn, iters=200: (0.0, 46.0 if name == "Track A Policy Engine evaluate" else 1.0, 0.0)
b.bench_v30_hot_path_500_nodes = lambda: 1.0
raise SystemExit(b.main())
"""
    outcome = subprocess.run([sys.executable, "-O", "-c", probe], cwd=root,
                             text=True, capture_output=True, timeout=30)
    assert outcome.returncode == 1, outcome.stderr
    assert "Track A Policy P95 = 46.000ms (target <= 45.0ms): FAIL" in outcome.stdout
    assert "v3.0 500-Node Hot Path P95 = 1.000ms (target < 5.0ms): PASS" in outcome.stdout
