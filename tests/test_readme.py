import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def test_the_first_network_example_runs_and_learns(capsys):
    code = re.search(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S).group(1)
    scope = {}
    exec(code, scope)
    accuracy = scope["train"].evaluate(scope["model"], scope["x"], scope["y"])[1]
    assert accuracy > 0.95
