import ast
import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted(Path(__file__).parent.parent.glob("notebooks/*.ipynb"))
# Notebook cells run in Colab's own Python, which is older than the project's.
COLAB_PYTHON = (3, 13)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_cells_run_on_colab_python(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for number, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        # Shell (!) and magic (%) lines are run by Colab, not Python.
        lines = "".join(cell["source"]).splitlines()
        code = "\n".join(line for line in lines if not line.lstrip().startswith(("!", "%")))
        ast.parse(code, filename=f"{path.name} cell {number}", feature_version=COLAB_PYTHON)
