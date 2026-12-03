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
