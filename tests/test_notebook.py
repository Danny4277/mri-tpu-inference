"""The generated Colab notebook must be valid Python once IPython magics are removed."""

import ast
import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab_pilot.ipynb"


def _code_cells():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    return [
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in cells
        if c["cell_type"] == "code"
    ]


def _strip_magics(source):
    # `!cmd` and `%magic` lines are IPython syntax. Swap each for an indented `pass`, so a
    # magic inside a loop body still parses and error line numbers stay the same.
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            line = line[: len(line) - len(stripped)] + "pass"
        lines.append(line)
    return "\n".join(lines)


@pytest.mark.parametrize("index", range(len(_code_cells())))
def test_code_cell_parses(index):
    ast.parse(_strip_magics(_code_cells()[index]), filename=f"cell {index}")
