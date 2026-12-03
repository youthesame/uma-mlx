"""Same optimizer, two calculators: official fairchem (CPU) vs MLX (GPU) for organic molecules.

Usage: uv run -- python opt_versus.py [molecule ...]
Prints wall time (energy evaluation before the run excluded: MOLE merge / warm-up), force calls,
ms per call, speedup and the final-structure agreement between the two calculators.
"""

import sys
import time

from ase.optimize import BFGS, FIRE, LBFGS
from mols import SMILES, from_smiles, kabsch_rmsd
from official import official
from sella import Sella

from uma_mlx import UMACalculator

FMAX = 0.01
OPTS = {
    "BFGS": lambda a: BFGS(a, logfile=None),
    "LBFGS": lambda a: LBFGS(a, logfile=None),  # ty: ignore[invalid-argument-type]
    "FIRE": lambda a: FIRE(a, logfile=None),
    "Sella": lambda a: Sella(
        a,
        internal=True,
        order=0,
        logfile=None,  # ty: ignore[invalid-argument-type]
        exact_geodesic=False,
    ),
}
calcs = {"official": official("omol"), "mlx": UMACalculator(task_name="omol")}
ncalls = dict.fromkeys(calcs, 0)
for k, c in calcs.items():  # count force evaluations per calculator

    def counted(*a, _f=c.calculate, _k=k, **kw):
        ncalls[_k] += 1
        return _f(*a, **kw)

    c.calculate = counted
w = from_smiles("CCO")
for c in calcs.values():  # import / JIT warm-up (Sella's JAX, MLX kernels)
    for mk in OPTS.values():
        a = w.copy()
        a.calc = c
        mk(a).run(fmax=FMAX, steps=3)

for n in sys.argv[1:] or ["aspirin", "ibuprofen", "atorvastatin"]:
    for o, mk in OPTS.items():
        r = {}
        for k, c in calcs.items():
            a = from_smiles(SMILES[n])
            a.calc = c
            a.get_potential_energy()
            ncalls[k] = 0
            t0 = time.perf_counter()
            mk(a).run(fmax=FMAX, steps=2000)
            t = time.perf_counter() - t0
            r[k] = (t, ncalls[k], a.get_potential_energy(), a.positions.copy())
        (to, no, Eo, Po), (tm, nm, Em, Pm) = r["official"], r["mlx"]
        print(
            f"{n:13s} {o:6s} official {to:7.2f} s {no:4d} calls ({to / no * 1e3:6.1f} ms) | "
            f"mlx {tm:6.3f} s {nm:4d} calls ({tm / nm * 1e3:5.1f} ms) | x{to / tm:5.1f} | "
            f"dE={(Em - Eo) * 1e3:+.3f} meV RMSD={kabsch_rmsd(Pm, Po):.4f} A",
            flush=True,
        )
