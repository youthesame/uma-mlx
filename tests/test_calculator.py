"""UMACalculator: settings that are easy to break."""

import mlx.core as mx
from ase.build import bulk

from uma_mlx import UMACalculator


def test_cache_cleared_only_when_edge_size_changes(monkeypatch):
    calls = []
    monkeypatch.setattr(mx, "clear_cache", lambda: calls.append(1))
    a = bulk("Si", cubic=True)
    a.calc = UMACalculator(task_name="omat")
    a.get_forces()
    a.rattle(1e-3)
    a.get_forces()  # same edge count: the padded size is kept
    assert len(calls) == 1
    a.set_cell(a.cell * 1.2, scale_atoms=True)
    a.get_forces()  # fewer edges: a new size, and buffers of the old one are dropped
    assert len(calls) == 2
