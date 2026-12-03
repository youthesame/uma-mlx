"""Contracts of padded_edge_size, checked symbolically by CrossHair (leading asserts are
preconditions) and by tests/test_padding.py:
uv run crosshair check --analysis_kind=asserts --per_condition_timeout=20 verify/crosshair_padding.py
"""

from uma_mlx.padding import PAD, padded_edge_size


def padded_edge_size_contract(E: int, previous: int) -> None:
    assert E >= 0 and previous >= 0
    res = padded_edge_size(E, previous)
    assert res % PAD == 0 and res > E
    assert 100 * res <= 105 * E + 100 * PAD  # at most ~5 % waste
    if previous % PAD == 0 and previous > E and 100 * previous <= 105 * E + 100 * PAD:
        assert res == previous  # a size that still fits is kept: no retrace
    else:
        assert 100 * (res - PAD) <= 101 * E < 100 * res  # first PAD multiple > 1.01 E
