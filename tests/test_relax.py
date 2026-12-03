"""relax(): optimizer choice and settings by periodicity, without running a model."""

import importlib

import pytest
import sella
from ase.build import bulk, fcc111, molecule
from ase.constraints import FixAtoms, FixSymmetry
from ase.filters import FrechetCellFilter

from uma_mlx import relax

R = importlib.import_module("uma_mlx.relax")


class Optimizer:
    def __init__(self, target, **kw):
        self.target, self.kw = target, kw

    def run(self, fmax, steps):
        self.ran = fmax, steps


@pytest.fixture(autouse=True)
def fake_optimizers(monkeypatch):
    monkeypatch.setattr(R, "LBFGS", type("LBFGS", (Optimizer,), {}))
    monkeypatch.setattr(sella, "Sella", type("Sella", (Optimizer,), {}))


def test_molecule_sella():
    a = molecule("H2O")
    opt = relax(a, fmax=0.02, steps=7)
    assert type(opt).__name__ == "Sella" and opt.target is a
    assert {k: opt.kw[k] for k in ("internal", "order", "exact_geodesic")} == {
        "internal": True,
        "order": 0,
        "exact_geodesic": False,
    }
    assert opt.ran == (0.02, 7)


def test_crystal_lbfgs_with_cell():
    a = bulk("Cu", cubic=True)
    opt = relax(a, fmax=0.03, steps=9)
    assert type(opt).__name__ == "LBFGS" and opt.kw["maxstep"] == 0.05
    assert isinstance(opt.target, FrechetCellFilter) and opt.target.atoms is a
    assert opt.target.exp_cell_factor == 1.0
    assert opt.ran == (0.03, 9)


@pytest.mark.parametrize(
    "atoms,cell",
    [(bulk("Cu", cubic=True), False), (fcc111("Cu", (2, 2, 3), vacuum=5.0), True)],
    ids=["fixed cell", "slab"],
)
def test_lbfgs_on_positions(atoms, cell):
    opt = relax(atoms, cell=cell)
    assert type(opt).__name__ == "LBFGS" and opt.target is atoms
    assert opt.kw["maxstep"] == 0.05 and opt.ran == (0.01, 1000)


def test_symmetry_twice_and_with_constraints():
    a = bulk("Si", cubic=True)
    relax(a, symmetry=True)
    relax(a, symmetry=True)  # the first call's FixSymmetry is replaced
    assert len(a.constraints) == 1 and isinstance(a.constraints[0], FixSymmetry)
    a.set_constraint(FixAtoms([0]))
    with pytest.raises(ValueError, match="other constraints"):
        relax(a, symmetry=True)
