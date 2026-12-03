"""Run time needs neither torch nor fairchem: only `uma-mlx setup` (convert.py) imports them.
They are made unimportable rather than checked in sys.modules, because Sella imports torch
whenever it is installed (for CUDA, optional)."""

import subprocess
import sys

CODE = """
import sys
sys.modules.update(torch=None, fairchem=None)  # importing either raises ImportError
from ase.build import molecule
from ase.calculators.emt import EMT
import uma_mlx, uma_mlx.calculator, uma_mlx.cli, uma_mlx.convert
try:
    uma_mlx.cli.main(["--version"])
except SystemExit:
    pass
assert uma_mlx.cli.main(["relax", "missing.xyz"]) == 1
a = molecule("H2")
a.calc = EMT()
uma_mlx.relax(a, steps=2)
print("ok")
"""


def test_runs_without_torch_and_fairchem():
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.splitlines()[-1] == "ok", r.stderr
