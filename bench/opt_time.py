"""Wall time of MLX + optimizer on the test molecules, split into calculator time and the rest.

Usage: uv run -- python opt_time.py [optimizer]   (optimizer: sella | ...; see OPTS)
"""

import sys
import time

from mols import SMILES, from_smiles
from sella import Sella

from uma_mlx import UMACalculator

calc = UMACalculator(task_name="omol")
tc, nc = [0.0], [0]
_calc = calc.calculate


def timed(*a, **k):
    t0 = time.perf_counter()
    _calc(*a, **k)
    tc[0] += time.perf_counter() - t0
    nc[0] += 1


calc.calculate = timed
sella = lambda **kw: (
    lambda a: Sella(
        a,
        internal=True,
        order=0,
        logfile=None,  # ty: ignore[invalid-argument-type]
        **kw,
    )
)
OPTS = {
    "sella": sella(),
    "sella-iter": sella(iterative_stepper=1),
    "sella-approx": sella(exact_geodesic=False),
    "sella-iter-1thr": sella(iterative_stepper=1, max_cpu_threads=1),
    "sella-iter-4thr": sella(iterative_stepper=1, max_cpu_threads=4),
    "approx-d0.2": sella(exact_geodesic=False, delta0=0.2),
    "approx-d0.3": sella(exact_geodesic=False, delta0=0.3),
    "approx-d0.05": sella(exact_geodesic=False, delta0=0.05),
}
name_opt = sys.argv[1] if len(sys.argv) > 1 else "sella"
mk = OPTS[name_opt]
w = from_smiles("CCO")
w.calc = calc
mk(w).run(fmax=0.01, steps=3)  # import / JIT warm-up
for name in ("aspirin", "ibuprofen", "atorvastatin"):
    runs = []
    for _ in range(3):
        a = from_smiles(SMILES[name])
        a.calc = calc
        a.get_potential_energy()
        tc[0], nc[0] = 0.0, 0
        t0 = time.perf_counter()
        mk(a).run(fmax=0.01, steps=1000)
        t = time.perf_counter() - t0
        runs.append((t, tc[0], nc[0], a.get_potential_energy()))
    t, c, n, E = min(runs)
    print(
        f"{name_opt:16s} {name:13s} n={len(a):3d} total {t:.3f} s | calc {c:.3f} s ({n} calls, {c / n * 1e3:.1f} ms/call)"
        f" | other {t - c:.3f} s | E={E:.6f}",
        flush=True,
    )
