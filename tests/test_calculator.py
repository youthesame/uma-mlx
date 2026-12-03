"""UMACalculator without weights: load-time checks and the per-call caches (expert mix, padded
edge count)."""

from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from ase.build import bulk
from ase.neighborlist import neighbor_list
from conftest import CUTOFF
from hypothesis import given, settings
from hypothesis import strategies as st

from uma_mlx import UMACalculator
from uma_mlx.padding import padded_edge_size


@pytest.mark.parametrize("cfg", [{"lmax": 4}, {"C": 32}, {"C": 48}, {"C": 1024}])
def test_unsupported_models_are_rejected(fake_model, cfg):
    with pytest.raises(ValueError, match="the kernels need"):
        UMACalculator(fake_model(**cfg), task_name="omat")


@settings(max_examples=40, deadline=None)
@given(st.data())
def test_cache_transitions(fake_model, data):
    """Experts are re-mixed exactly when composition, charge or spin change (not on reordering),
    and the cache is cleared exactly when the padded edge count changes."""
    calc = UMACalculator(fake_model(), task_name="omat")
    merges = []

    def merge(Z, q, s):
        merges.append((tuple(np.bincount(Z)), q, s))
        calc.fn = lambda pos, cell, Z, src, dst, off: (
            mx.array(0.0),
            mx.zeros(pos.shape),
            mx.zeros((3, 3)),
        )

    calc._merge = merge
    a = bulk("Si", cubic=True)
    key, size, n_merges, n_sizes = None, 0, 0, 0
    with mock.patch.object(mx, "clear_cache") as clear:
        for _ in range(data.draw(st.integers(1, 6))):
            op = data.draw(
                st.sampled_from(
                    ["element", "charge", "spin", "permute", "rattle", "scale"]
                )
            )
            if op == "element":
                k = data.draw(st.integers(0, len(a) - 1))
                a.numbers[k] = data.draw(st.sampled_from([1, 6, 8, 14]))
            elif op in ("charge", "spin"):
                a.info[op] = data.draw(st.integers(0, 2))
            elif op == "permute":
                a = a[data.draw(st.permutations(range(len(a))))]
            elif op == "rattle":
                a.rattle(0.01, seed=data.draw(st.integers(0, 9)))
            else:
                a.set_cell(a.cell * data.draw(st.floats(0.7, 1.3)), scale_atoms=True)
            a.calc = calc
            a.get_forces()
            k = (
                tuple(np.bincount(a.numbers)),
                a.info.get("charge", 0),
                a.info.get("spin", 0),
            )
            n_merges += k != key
            key = k
            new = padded_edge_size(len(neighbor_list("i", a, CUTOFF)), size)
            n_sizes += new != size
            size = new
            assert len(merges) == n_merges and merges[-1] == key
            assert calc.esize == size and clear.call_count == n_sizes
