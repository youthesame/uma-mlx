"""The calculator's cached cutoff + SKIN neighbour list, filtered to the cutoff, equals a fresh
list along any sequence of geometries (strain, displacements, periodicity changes)."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.neighborlist import neighbor_list
from conftest import CUTOFF
from hypothesis import event, given, settings
from hypothesis import strategies as st

from uma_mlx import UMACalculator
from uma_mlx.calculator import SKIN


def pairs(a, i, j, S):
    """Sorted (i, j, S), leaving out pairs within rounding of the cutoff."""
    d = np.linalg.norm(a.positions[j] - a.positions[i] + S @ a.cell.array, axis=1)
    keep = np.abs(d - CUTOFF) > 1e-9
    return sorted(
        zip(
            i[keep].tolist(),
            j[keep].tolist(),
            map(tuple, S[keep].tolist()),
            strict=True,
        )
    )


def check(calc, a):
    """Compare with a fresh list; True if the cached list was rebuilt."""
    nl = calc.nl
    assert pairs(a, *calc._neighbors(a)) == pairs(a, *neighbor_list("ijS", a, CUTOFF))
    return calc.nl is not nl


@pytest.fixture
def calc(fake_model):
    return UMACalculator(fake_model(), task_name="omat")


def test_reuse_and_rebuild(calc):
    a = bulk("Si", cubic=True)
    assert check(calc, a)
    a.positions[0, 0] += 0.9 * SKIN / 2
    assert not check(calc, a)  # within SKIN / 2: reused
    a.positions[0, 0] += 0.2 * SKIN / 2
    assert check(calc, a)
    a.set_cell(a.cell @ [[1, 0.03, 0], [0, 0.98, 0], [0.02, 0, 1.01]], scale_atoms=True)
    assert not check(calc, a)  # affine strain of the reference: reused
    a.pbc = [True, True, False]
    assert check(calc, a)
    a.positions[1, 0] += 0.1
    assert not check(calc, a)
    a.cell[2] = 0  # partly periodic, singular cell: rebuilt
    assert check(calc, a)


def test_pair_entering_from_beyond_the_skin(calc):
    d = CUTOFF + SKIN + 0.1
    a = Atoms("H2", [[0, 0, 0], [d, 0, 0]])
    assert check(calc, a) and len(calc._neighbors(a)[0]) == 0
    a.positions[:, 0] += [0.6, -0.6]  # each atom moves past SKIN / 2: must rebuild
    assert check(calc, a) and len(calc._neighbors(a)[0]) == 2


small = st.floats(-1, 1)


@settings(max_examples=60, deadline=None)
@given(st.data())
def test_cached_list_is_exact(fake_model, data):
    calc = UMACalculator(fake_model(), task_name="omat")
    n = data.draw(st.integers(2, 6))
    cell = np.diag(data.draw(st.lists(st.floats(3.5, 6), min_size=3, max_size=3)))
    cell += 0.3 * np.array(data.draw(st.lists(small, min_size=9, max_size=9))).reshape(
        3, 3
    )
    frac = np.array(
        data.draw(st.lists(st.floats(0, 1), min_size=3 * n, max_size=3 * n))
    )
    a = Atoms(
        f"H{n}",
        scaled_positions=frac.reshape(n, 3),
        cell=cell,
        pbc=data.draw(st.lists(st.booleans(), min_size=3, max_size=3)),
    )
    for _ in range(data.draw(st.integers(1, 8))):
        op = data.draw(
            st.sampled_from(
                [
                    "move one",
                    "move all",
                    "strain",
                    "strain cell only",
                    "pbc",
                    "singular",
                ]
            )
        )
        if op == "move one":
            k = data.draw(st.integers(0, n - 1))
            a.positions[k] += 0.7 * np.array(
                data.draw(st.lists(small, min_size=3, max_size=3))
            )
        elif op == "move all":
            a.positions += 0.3 * np.array(
                data.draw(st.lists(small, min_size=3 * n, max_size=3 * n))
            ).reshape(n, 3)
        elif op.startswith("strain"):
            eps = 0.08 * np.array(
                data.draw(st.lists(small, min_size=9, max_size=9))
            ).reshape(3, 3)
            a.set_cell(a.cell @ (np.eye(3) + eps), scale_atoms=op == "strain")
        elif op == "pbc":
            k = data.draw(st.integers(0, 2))
            a.pbc[k] = not a.pbc[k]
            if a.pbc[k] and not a.cell[k].any():
                a.cell[k] = [4.0 * (k == 0), 4.0 * (k == 1), 4.0 * (k == 2)]
        elif not a.pbc.all():  # a zero cell vector along a non-periodic direction
            a.cell[data.draw(st.sampled_from(np.flatnonzero(~a.pbc).tolist()))] = 0
        event("rebuild" if check(calc, a) else "reuse")
