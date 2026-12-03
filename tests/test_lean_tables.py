import json
import shutil
import subprocess
from pathlib import Path

import pytest

from uma_mlx import kernels

LEAN = Path(__file__).parents[1] / "verify" / "lean" / "WignerTables.lean"


@pytest.mark.skipif(
    shutil.which("lean") is None, reason="lean is not on PATH (nix shell .)"
)
def test_kernel_tables_match_lean():
    out = subprocess.run(
        ["lean", "--run", str(LEAN)], capture_output=True, text=True, check=True
    )
    t = json.loads(out.stdout)
    assert (
        t["TO_M"] == kernels.TO_M
        and t["L_M"] == kernels.L_M
        and t["KROW"] == kernels.KROW
    )
    assert t["PAIRS"] == [list(p) for p in kernels.PAIRS] and t["P0"] == kernels.P0
