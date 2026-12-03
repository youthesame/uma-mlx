from crosshair_padding import padded_edge_size_contract
from hypothesis import given
from hypothesis import strategies as st

from uma_mlx.padding import PAD


@given(st.integers(0, 10**7), st.integers(-3, 3), st.integers(0, 10**7))
def test_contract(E, k, other):
    """Previous sizes around the ~5 % bound, and arbitrary ones."""
    bound = (105 * E + 100 * PAD) // (100 * PAD) * PAD
    padded_edge_size_contract(E, max(bound + k * PAD, 0))
    padded_edge_size_contract(E, other)
