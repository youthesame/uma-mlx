"""Warm process, molecules in turn (new composition each time): wall time incl. merge + compile.

Usage: uv run -- python seq_opt.py
"""

import time

from mols import SMILES, from_smiles
from sella import Sella

from uma_mlx import UMACalculator

calc = UMACalculator(task_name="omol")
run = lambda a: Sella(
    a,
    internal=True,
    order=0,
    logfile=None,  # ty: ignore[invalid-argument-type]
    exact_geodesic=False,
).run(fmax=0.01, steps=1000)
w = from_smiles("CCO")
w.calc = calc
run(w)
res = {}
for _ in range(3):
    for n in ("aspirin", "ibuprofen", "atorvastatin"):
        a = from_smiles(SMILES[n])
        a.calc = calc
        t = time.perf_counter()
        run(a)
        res.setdefault(n, []).append(time.perf_counter() - t)
print(" ".join(f"{n} {min(v):.3f}" for n, v in res.items()))
