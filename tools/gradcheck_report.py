"""Print every operation's numeric gradient check and its worst error.

Run from the repository root: ``python3 tools/gradcheck_report.py``
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from grad_cases import CASES  # noqa: E402
from scratchnn.gradcheck import gradcheck  # noqa: E402


def main():
    print(f"{'operation':32}{'elements':>9}  worst error, relative to max(1, |gradient|)")
    total, worst = 0, 0.0
    for name, fn, inputs in CASES:
        report = gradcheck(fn, inputs)
        total += report.checked
        worst = max(worst, report.max_error)
        print(f"{name:32}{report.checked:>9}  {report.max_error:.1e}")
    print(f"{len(CASES)} cases, {total} gradient elements, worst error {worst:.1e} (limit 1.0e-07)")


if __name__ == "__main__":
    main()
