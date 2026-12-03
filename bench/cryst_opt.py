"""Molecular crystals (task omc): optimizer comparison with cell relaxation, official fairchem (CPU)
vs MLX (GPU). Structures: COD 7238223 (benzene, Pbca, 150 K) and COD 2012158 (pentacene, P-1, 90 K).

Usage: uv run -- python cryst_opt.py [mlx|official|both] [crystal ...]
Each optimizer relaxes positions + cell (FrechetCellFilter) to fmax = 0.01 eV/A. The filter's cell
forces are virial / exp_cell_factor; ASE's default factor (number of atoms) lets ~150 MPa of stress
count as converged here and the final volume then depends on the optimizer, so the factor is 1
(residual stress ~2 MPa). "BFGS+sym" adds FixSymmetry. ASE's PreconLBFGS (Exp) is left out: with
this filter its preconditioner set-up ran past 50 GB of memory before the second force call.
"""

import sys
import time
import warnings

import numpy as np
from ase import Atoms
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.optimize import BFGS, FIRE, LBFGS
from official import official

from uma_mlx import UMACalculator

warnings.filterwarnings("ignore", message="crystal system")
warnings.filterwarnings(
    "ignore", message="logm result"
)  # scipy, inside FrechetCellFilter
FMAX, STEPS = 0.01, 1500
CRYST = {
    "benzene": "structures/benzene_cod7238223.cif",
    "pentacene": "structures/pentacene_cod2012158.cif",
}
OPTS = {
    "BFGS": lambda f: BFGS(f, logfile=None),
    "LBFGS": lambda f: LBFGS(f, logfile=None),  # ty: ignore[invalid-argument-type]
    "FIRE": lambda f: FIRE(f, logfile=None),
    "BFGS+sym": lambda f: BFGS(f, logfile=None),
}
which = sys.argv[1] if len(sys.argv) > 1 else "both"
calcs = {}
if which in ("official", "both"):
    calcs["official"] = official("omc")
if which in ("mlx", "both"):
    calcs["mlx"] = UMACalculator(task_name="omc")
ncalls = dict.fromkeys(calcs, 0)
for k, c in calcs.items():

    def counted(*a, _f=c.calculate, _k=k, **kw):
        ncalls[_k] += 1
        return _f(*a, **kw)

    c.calculate = counted

for name in sys.argv[2:] or list(CRYST):
    a0 = read(CRYST[name])
    assert isinstance(a0, Atoms)
    nm = len(a0) // {"benzene": 12, "pentacene": 36}[name]  # molecules per cell
    for o, mk in OPTS.items():
        for k, c in calcs.items():
            a = a0.copy()
            a.calc = c
            if o.endswith("+sym"):
                a.set_constraint(FixSymmetry(a))
            E0 = a.get_potential_energy()
            V0 = a.get_volume()
            ncalls[k] = 0
            t0 = time.perf_counter()
            opt = mk(FrechetCellFilter(a, exp_cell_factor=1.0))
            ok = opt.run(fmax=FMAX, steps=STEPS)
            t = time.perf_counter() - t0
            E, V = a.get_potential_energy(), a.get_volume()
            print(
                f"{name:10s} {o:12s} {k:8s} {'conv' if ok else 'NOT conv':8s} {t:8.2f} s {ncalls[k]:5d} calls "
                f"({t / max(ncalls[k], 1) * 1e3:7.1f} ms) | dE/mol={(E - E0) / nm * 1e3:+8.2f} meV "
                f"E/mol={E / nm:.5f} eV | max|s|={np.abs(a.get_stress()).max() * 160217.66:5.1f} MPa | V {V0:.2f} -> {V:.2f} A3 ({(V / V0 - 1) * 100:+.2f}%) "
                f"cell {np.round(a.cell.cellpar(), 3).tolist()}",
                flush=True,
            )
            np.save(
                f"/tmp/cryst_{name}_{o}_{k}.npy",
                np.concatenate([a.cell[:], a.positions]),
            )
