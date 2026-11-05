"""relax(): settings that are easy to break."""

import pytest
from ase.build import bulk
from ase.constraints import FixAtoms

from uma_mlx import UMACalculator, relax


def test_symmetry_twice_and_with_constraints():
    a = bulk("Si", cubic=True)
    a.calc = UMACalculator(task_name="omat")
    relax(a, symmetry=True, steps=2)
    relax(a, symmetry=True, steps=2)  # the first call's FixSymmetry is replaced
    a.set_constraint(FixAtoms([0]))
    with pytest.raises(ValueError, match="other constraints"):
        relax(a, symmetry=True)
