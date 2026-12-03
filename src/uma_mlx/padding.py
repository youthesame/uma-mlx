"""Padded edge counts (MLX-free). mx.compile retraces for every new edge count, so the calculator
pads the edge list to a multiple of PAD with edges the model ignores (src == dst, zero offset)."""

PAD = 32


def padded_edge_size(E: int, previous: int) -> int:
    """Keep the previous size while it holds E edges with at most ~5 % waste; otherwise take ~1 %
    headroom. Integer arithmetic: 100 * previous <= 105 * E + 100 * PAD is previous <= 1.05 E + PAD."""
    if previous > E and previous % PAD == 0 and 100 * previous <= 105 * E + 100 * PAD:
        return previous
    return ((101 * E) // (100 * PAD) + 1) * PAD
