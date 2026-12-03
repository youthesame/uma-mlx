"""MLX calculator vs the official fairchem implementation (needs fairchem and a converted model):
energies, forces and stress across tasks, charge/spin and periodicity."""

import functools

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule
from ase.spacegroup import crystal
from mols import SMILES, from_smiles, waters

from uma_mlx import UMACalculator

pytestmark = pytest.mark.official

TOL_E, TOL_F, TOL_S = (
    2e-5,
    1e-4,
    1e-6,
)  # eV, eV/A, eV/A^3 (measured: <= 2e-6, 1e-5, 6e-8)


@functools.cache
def mlx(task):
    return UMACalculator(task_name=task)


def compare(atoms, task, stress=False):
    from official import official  # fairchem + torch: imported only when run

    r = []
    for calc in (official(task), mlx(task)):
        a = atoms.copy()
        a.calc = calc
        r.append(
            (a.get_potential_energy(), a.get_forces(), a.get_stress() if stress else 0)
        )
    (Eo, Fo, So), (Em, Fm, Sm) = r
    assert abs(Em - Eo) < TOL_E * max(1, len(atoms) / 30)
    assert np.abs(Fm - Fo).max() < TOL_F
    assert np.abs(np.asarray(Sm) - So).max() < TOL_S


def molecules():
    w = molecule("H2O")
    w.rattle(0.05, seed=1)
    yield "H2O", w, 0, 1
    yield "OH-", molecule("OH"), -1, 1
    yield "CH3 doublet", molecule("CH3"), 0, 2
    yield "O2 triplet", molecule("O2"), 0, 3
    yield "Na+ isolated", Atoms("Na", [[0, 0, 0]]), 1, 1
    yield "H2O + far Ne", molecule("H2O") + Atoms("Ne", [[20, 0, 0]]), 0, 1
    yield "aspirin", from_smiles(SMILES["aspirin"]), 0, 1
    yield "(H2O)30", waters(30), 0, 1


@pytest.mark.parametrize(
    "name,atoms,q,s", list(molecules()), ids=lambda x: x if isinstance(x, str) else ""
)
def test_molecule(name, atoms, q, s):
    atoms.info.update(charge=q, spin=s)
    compare(atoms, "omol")


def co2():
    a = crystal(
        ["C", "O"], [(0, 0, 0), (0.1185, 0.1185, 0.1185)], spacegroup=205, cellpar=5.62
    )
    a.rattle(0.03, seed=0)
    return a


def test_molecular_crystal_stress():
    a = co2()
    compare(a, "omc", stress=True)
    a.set_cell(a.cell @ [[1, 0.03, 0], [0, 0.98, 0], [0.02, 0, 1.01]], scale_atoms=True)
    compare(a, "omc", stress=True)


def test_slab_partial_pbc():
    slab = fcc111("Cu", (3, 3, 4), vacuum=8.0, a=3.61)
    slab.rattle(0.05, seed=0)
    compare(slab, "omat")


def test_charge_change_recomputes():
    a = from_smiles(SMILES["ethanol"])
    a.calc = mlx("omol")
    E0 = a.get_potential_energy()
    a.info.update(charge=1, spin=2)
    E1 = a.get_potential_energy()
    b = a.copy()
    b.calc = UMACalculator(task_name="omol")
    # not bitwise equal: the kernels' atomic adds run in a different order each time
    assert E1 != E0 and abs(E1 - b.get_potential_energy()) < TOL_E
