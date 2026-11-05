"""Fused Metal kernels (with custom VJPs) for the two non-GEMM ends of the edge message pass.

gather_rotate:  m[e, i, c] = sum_j wig[e, i, j] * xcat[e, j, c] * rad[e, k(i), c]
                xcat[e] = concat(x[src[e]], x[dst[e]]) along channels (2C), k(i) = radial row of
                coefficient i (m0: 0..2, m+-1: 3,4,3,4, m+-2: 5,5). Written as the three m-blocks
                m0 [E, 3*2C], m1 [E, 4*2C], m2 [E, 2*2C] that the SO(2) GEMMs consume directly.
rotate_scatter: out[dst[e], i, c] += sum_j wie[e, i, j] * o[e, j, c], o given as the GEMM outputs
                o0 [E, 3C], o1 [E, 4C], o2 [E, 2C].
wig [E, 9, 9] maps l-ordered coefficients (columns) to m-ordered ones (rows); wie maps back. Both
are block diagonal in l up to that permutation, so only the 35 entries with l(row) == l(col) are
read, and only those get a gradient (the rest are structural zeros). The loops are generated
fully unrolled. Index arrays are int32 and closed over (no gradient). Channels map to threads, one
threadgroup per edge, so the Wigner-gradient reduction over channels stays in threadgroup memory.
"""

import mlx.core as mx

L_M = [
    0,
    1,
    2,
    1,
    2,
    1,
    2,
    2,
    2,
]  # l of each m-ordered coefficient (mappingReduced.to_m)
L_L = [0, 1, 1, 1, 2, 2, 2, 2, 2]  # l of each l-ordered coefficient
PAIRS = [
    (i, j) for i in range(9) for j in range(9) if L_M[i] == L_L[j]
]  # wig[i, j] != 0 (35)
KROW = [0, 1, 2, 3, 4, 3, 4, 5, 5]
NP = len(PAIRS)

_LOAD9 = """
    float {v}[9];
    for (int j = 0; j < 3; j++) {v}[j] = {a}0[(e * 3 + j) * W + c];
    for (int j = 0; j < 4; j++) {v}[3 + j] = {a}1[(e * 4 + j) * W + c];
    for (int j = 0; j < 2; j++) {v}[7 + j] = {a}2[(e * 2 + j) * W + c];
"""
_STORE9 = """
    for (int j = 0; j < 3; j++) {a}0[(e * 3 + j) * W + c] = {v}[j];
    for (int j = 0; j < 4; j++) {a}1[(e * 4 + j) * W + c] = {v}[3 + j];
    for (int j = 0; j < 2; j++) {a}2[(e * 2 + j) * W + c] = {v}[7 + j];
"""
_HEAD = """
    const int c = thread_position_in_grid.x, e = thread_position_in_grid.y;
    const int side = c >= C, n = side ? dst[e] : src[e], cc = c - side * C;
"""


def _sum(terms):
    return " + ".join(terms) or "0.0f"


def _rows(out, w, v, by_row, T=False):
    """out[r] = sum of w[...] * v[...] over the nonzero pairs (i, j), as straight-line code.
    by_row: r = i, v[j] (w @ v) or r = j, v[i] (w^T @ v); T: w stored transposed (w[j, i])."""
    lines = []
    for r in range(9):
        t = [
            f"{w}[{j * 9 + i if T else i * 9 + j}] * {v}[{j if by_row else i}]"
            for i, j in PAIRS
            if (i if by_row else j) == r
        ]
        lines.append(f"    {out}[{r}] = {_sum(t)};")
    return "\n".join(lines) + "\n"


def _reduce(g, h, store):
    """grad[i, j] = sum_c g[i] h[j] over the nonzero pairs: simd_sum, then across simdgroups."""
    lines = [
        f"    threadgroup float red[(W / 32) * {NP}];",
        "    const uint sg = simdgroup_index_in_threadgroup, ln = thread_index_in_simdgroup;",
        "    float r_;",
    ]
    for k, (i, j) in enumerate(PAIRS):
        lines.append(
            f"    r_ = simd_sum({g}[{i}] * {h}[{j}]); if (ln == 0) red[sg * {NP} + {k}] = r_;"
        )
    lines.append(f"""    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c < {NP}) {{
        float s = 0.0f;
        for (int k = 0; k < W / 32; k++) s += red[k * {NP} + c];
        {store}
    }}
""")
    return "\n".join(lines)


def _ints(xs):
    return ", ".join(map(str, xs))


HEADER = (
    f"constant int krow[9] = {{{_ints(KROW)}}};\n"
    f"constant int pidx[{NP}] = {{{_ints(i * 9 + j for i, j in PAIRS)}}};\n"
    f"constant int pidxT[{NP}] = {{{_ints(j * 9 + i for i, j in PAIRS)}}};"
)

_gr_fwd = mx.fast.metal_kernel(
    name="gather_rotate",
    input_names=["x", "wig", "rad", "src", "dst"],
    output_names=["m0", "m1", "m2"],
    header=HEADER,
    source="    const int W = 2 * C;\n"
    + _HEAD
    + """
    float h[9], s[9], m[9];
    for (int j = 0; j < 9; j++) h[j] = x[(n * 9 + j) * C + cc];
    const device float* w = wig + e * 81;
    const device float* r = rad + e * 6 * W + c;
"""
    + _rows("s", "w", "h", True)
    + """
    for (int i = 0; i < 9; i++) m[i] = s[i] * r[krow[i] * W];
"""
    + _STORE9.format(a="m", v="m"),
)

_gr_bwd = mx.fast.metal_kernel(
    name="gather_rotate_vjp",
    input_names=["d0", "d1", "d2", "x", "wig", "rad", "src", "dst"],
    output_names=["dx", "dwig", "drad"],
    header=HEADER,
    atomic_outputs=True,
    source="    const int W = 2 * C;\n"
    + _HEAD
    + _LOAD9.format(a="d", v="d")
    + """
    float h[9], s[9], g[9], t[9], dr[6] = {0, 0, 0, 0, 0, 0};
    for (int j = 0; j < 9; j++) h[j] = x[(n * 9 + j) * C + cc];
    const device float* w = wig + e * 81;
    const device float* r = rad + e * 6 * W + c;
"""
    + _rows("s", "w", "h", True)
    + """
    for (int i = 0; i < 9; i++) {
        dr[krow[i]] += d[i] * s[i];
        g[i] = d[i] * r[krow[i] * W];
    }
    for (int k = 0; k < 6; k++) atomic_store_explicit(&drad[(e * 6 + k) * W + c], dr[k], memory_order_relaxed);
"""
    + _rows("t", "w", "g", False)
    + """
    for (int j = 0; j < 9; j++) atomic_fetch_add_explicit(&dx[(n * 9 + j) * C + cc], t[j], memory_order_relaxed);
"""
    + _reduce(
        "g",
        "h",
        "atomic_store_explicit(&dwig[e * 81 + pidx[c]], s, memory_order_relaxed);",
    ),
)

# wie[e, i, j]: i l-ordered (output), j m-ordered (input); nonzero at the transposed pairs
_rs_fwd = mx.fast.metal_kernel(
    name="rotate_scatter",
    input_names=["o0", "o1", "o2", "wie", "dst"],
    output_names=["out"],
    header=HEADER,
    atomic_outputs=True,
    source="""
    const int W = C;
    const int c = thread_position_in_grid.x, e = thread_position_in_grid.y, n = dst[e];
"""
    + _LOAD9.format(a="o", v="v")
    + """
    const device float* w = wie + e * 81;
    float s[9];
"""
    + _rows("s", "w", "v", False, T=True)
    + """
    for (int i = 0; i < 9; i++) atomic_fetch_add_explicit(&out[(n * 9 + i) * C + c], s[i], memory_order_relaxed);
""",
)

_rs_bwd = mx.fast.metal_kernel(
    name="rotate_scatter_vjp",
    input_names=["dout", "o0", "o1", "o2", "wie", "dst"],
    output_names=["d0", "d1", "d2", "dwie"],
    header=HEADER,
    source="""
    const int W = C;
    const int c = thread_position_in_grid.x, e = thread_position_in_grid.y, n = dst[e];
    float g[9], d[9];
    for (int i = 0; i < 9; i++) g[i] = dout[(n * 9 + i) * C + c];
    const device float* w = wie + e * 81;
"""
    + _rows("d", "w", "g", True, T=True)
    + _STORE9.format(a="d", v="d")
    + _LOAD9.format(a="o", v="v")
    + _reduce("v", "g", "dwie[e * 81 + pidxT[c]] = s;"),
)


def _run(kernel, inputs, C, W, E, shapes):
    return kernel(
        inputs=inputs,
        template=[("C", C)],
        grid=(W, E, 1),
        threadgroup=(W, 1, 1),
        output_shapes=shapes,
        output_dtypes=[mx.float32] * len(shapes),
        init_value=0,
    )


def edge_ops(src, dst, N, C):
    """gather_rotate(x, wig, rad) -> (m0, m1, m2) and rotate_scatter(o0, o1, o2, wie) -> [N, 9, C]
    for a fixed graph (src, dst int32 [E])."""
    E = src.shape[0]
    blocks = lambda w: [(E, 3 * w), (E, 4 * w), (E, 2 * w)]

    @mx.custom_function
    def gather_rotate(x, wig, rad):
        return tuple(_run(_gr_fwd, [x, wig, rad, src, dst], C, 2 * C, E, blocks(2 * C)))

    @gather_rotate.vjp
    def _(primals, cot, _out):
        x, wig, rad = primals
        return tuple(
            _run(
                _gr_bwd,
                [*cot, x, wig, rad, src, dst],
                C,
                2 * C,
                E,
                [x.shape, wig.shape, rad.shape],
            )
        )

    @mx.custom_function
    def rotate_scatter(o0, o1, o2, wie):
        return _run(_rs_fwd, [o0, o1, o2, wie, dst], C, C, E, [(N, 9, C)])[0]

    @rotate_scatter.vjp
    def _(primals, cot, _out):
        o0, o1, o2, wie = primals
        cot = cot[0] if isinstance(cot, (list, tuple)) else cot
        return tuple(
            _run(_rs_bwd, [cot, o0, o1, o2, wie, dst], C, C, E, blocks(C) + [wie.shape])
        )

    return gather_rotate, rotate_scatter
