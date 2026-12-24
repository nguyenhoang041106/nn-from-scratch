import subprocess
import sys
from pathlib import Path

from grad_cases import CASES

ROOT = Path(__file__).resolve().parents[1]


def test_the_gradient_report_lists_every_case_and_a_total():
    done = subprocess.run([sys.executable, "tools/gradcheck_report.py"], cwd=ROOT,
                          capture_output=True, text=True, check=True)
    lines = done.stdout.strip().splitlines()
    for name, _, _ in CASES:
        assert any(line.startswith(name.ljust(32)) for line in lines), name
    elements = sum(a.size for _, _, inputs in CASES for a in inputs if a.dtype.kind == "f")
    assert lines[-1].startswith(f"{len(CASES)} cases, {elements} gradient elements, worst error ")
