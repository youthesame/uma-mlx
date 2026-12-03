PAD = 32


def padded_edge_size(E: int, previous: int) -> int:
    if previous > E and previous % PAD == 0 and 100 * previous <= 105 * E + 100 * PAD:
        return previous
    return ((101 * E) // (100 * PAD) + 1) * PAD
