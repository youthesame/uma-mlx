"""Structure relaxation with the settings that worked best in the benchmarks (docs/adr/0005):
molecules with Sella in internal coordinates, crystals with LBFGS + FrechetCellFilter."""

import warnings

from ase.filters import FrechetCellFilter
from ase.optimize import LBFGS


def relax(
    atoms,
    fmax=0.01,
    steps=1000,
    cell=True,
    symmetry=False,
    logfile=None,
    trajectory=None,
):
    """Relax atoms in place (atoms.calc must be set); returns the optimizer (.nsteps, .converged()).
    Fully periodic: LBFGS, with the cell too unless cell=False (exp_cell_factor=1, otherwise ~0.1 GPa
    of stress is left at fmax=0.01), keeping the space group if symmetry=True (needs spglib).
    maxstep=0.05 also caps the log-strain step: with 0.2 a benzene crystal sometimes collapsed into
    a denser, higher minimum (409 vs 461 A^3, 1 of 4 runs; 0 of 16 with 0.05).
    Non-periodic: Sella (internal coordinates). Partly periodic (slabs): LBFGS on the positions."""
    if not atoms.pbc.any():
        from sella import Sella

        opt = Sella(
            atoms,
            internal=True,
            order=0,
            exact_geodesic=False,
            logfile=logfile,  # ty: ignore[invalid-argument-type] (None = no log)
            trajectory=trajectory,
        )
    else:
        if symmetry:
            from ase.constraints import FixSymmetry

            # symmetrizing would move e.g. FixAtoms atoms; an earlier FixSymmetry is replaced
            if any(not isinstance(c, FixSymmetry) for c in atoms.constraints):
                raise ValueError(
                    "symmetry=True cannot be combined with other constraints"
                )
            atoms.set_constraint(FixSymmetry(atoms))
        target = (
            FrechetCellFilter(atoms, exp_cell_factor=1.0)
            if cell and atoms.pbc.all()
            else atoms
        )
        opt = LBFGS(target, maxstep=0.05, logfile=logfile, trajectory=trajectory)  # ty: ignore[invalid-argument-type]
    with warnings.catch_warnings():  # FrechetCellFilter's scipy logm accuracy warnings
        warnings.filterwarnings("ignore", message="logm result may be inaccurate")
        opt.run(fmax=fmax, steps=steps)
    return opt
