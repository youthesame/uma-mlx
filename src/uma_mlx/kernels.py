"""Fused Metal kernels (with custom VJPs) for the non-GEMM parts of the edge message pass.

gather_rotate:  m[e, i, c] = sum_j wig[e, i, j] * xcat[e, j, c] * rad[e, k(i), c]
                xcat[e] = concat(x[src[e]], x[dst[e]]) along channels (2C), k(i) = radial row of
                coefficient i (m0: 0..2, m+-1: 3,4,3,4, m+-2: 5,5). Written as the three m-blocks
                m0 [E, 3*2C], m1 [E, 4*2C], m2 [E, 2*2C] that the SO(2) GEMMs consume directly.
so2_gate:       u0 [E, 5C] (gates for l = 1, 2, then the m0 rows), u1 [E, 4C], u2 [E, 2C] ->
                o[i] = v[i] * sigmoid(g[l(i)]) over the m-blocks, g[0] = v[0] (SiLU on l = 0).
rotate_scatter: out[dst[e], j, c] += sum_i wig[e, i, j] * o[e, i, c] (wig^T, times the envelope),
                o given as the GEMM outputs o0 [E, 3C], o1 [E, 4C], o2 [E, 2C].
edge_degree:    rotate_scatter of o0 alone (the 9 pairs P0 on the m0 rows).
wig maps l-ordered coefficients (j) to m-ordered ones (i): a permutation (mappingReduced.to_m) of
the block-diagonal Wigner matrix D, so it is stored as the 35 nonzero entries [E, 35] of D's
l = 0, 1, 2 blocks (row-major, PAIRS gives their (i, j)). The loops are generated fully unrolled.
Index arrays are int32 and closed over (no gradient). Channels map to threads, one threadgroup per
edge, so the Wigner-gradient reduction over channels stays in threadgroup memory. The VJP kernels
have no derivatives of their own (no autodiff Hessians), and the atomic adds make runs differ
within fp32 rounding.
"""

import mlx.core as mx

# l-ordered index of each m-ordered coefficient (mappingReduced.to_m)
TO_M = [0, 2, 6, 3, 7, 1, 5, 8, 4]
L_M = [0, 1, 2, 1, 2, 1, 2, 2, 2]  # l of each m-ordered coefficient
# wig[e, i, j] = w[e, k] for (i, j) = PAIRS[k]
PAIRS = [
    (TO_M.index(s + r), s + j)
    for s, n in ((0, 1), (1, 3), (4, 5))
    for r in range(n)
    for j in range(n)
]
KROW = [0, 1, 2, 3, 4, 3, 4, 5, 5]
NP = len(PAIRS)
# the pairs acting on the m0 rows (9)
P0 = [k for k, (i, _) in enumerate(PAIRS) if i < 3]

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


def _rows(out, v, by_row, ks=range(NP)):
    """out[r] = sum of w[k] * v[...] over PAIRS[k] = (i, j), k in ks, as straight-line code.
    by_row: r = i, v[j] (wig @ v); else r = j, v[i] (wig^T @ v)."""
    lines = []
    for r in range(9):
        t = [
            f"w[{k}] * {v}[{PAIRS[k][1] if by_row else PAIRS[k][0]}]"
            for k in ks
            if PAIRS[k][0 if by_row else 1] == r
        ]
        lines.append(f"    {out}[{r}] = {_sum(t)};")
    return "\n".join(lines) + "\n"


def _reduce(g, h, store, ks=range(NP)):
    """grad[ks[c]] = sum over channels of g[i] h[j], (i, j) = PAIRS[ks[c]]: simd_sum, then across
    simdgroups; store writes s for slot c."""
    n = len(ks)
    lines = [
        f"    threadgroup float red[(W / 32) * {n}];",
        "    const uint sg = simdgroup_index_in_threadgroup, ln = thread_index_in_simdgroup;",
        "    float r_;",
    ]
    for c, k in enumerate(ks):
        i, j = PAIRS[k]
        lines.append(
            f"    r_ = simd_sum({g}[{i}] * {h}[{j}]); if (ln == 0) red[sg * {n} + {c}] = r_;"
        )
    lines.append(f"""    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c < {n}) {{
        float s = 0.0f;
        for (int k = 0; k < W / 32; k++) s += red[k * {n} + c];
        {store}
    }}
""")
    return "\n".join(lines)


_ints = lambda xs: ", ".join(map(str, xs))
HEADER = f"constant int krow[9] = {{{_ints(KROW)}}};"

_gr_fwd = mx.fast.metal_kernel(
    name="gather_rotate",
    input_names=["x", "wig", "rad", "src", "dst"],
    output_names=["m0", "m1", "m2"],
    header=HEADER,
    source="    const int W = 2 * C;\n"
    + _HEAD
    + f"""
    float h[9], s[9], m[9];
    for (int j = 0; j < 9; j++) h[j] = x[(n * 9 + j) * C + cc];
    const device float* w = wig + e * {NP};
    const device float* r = rad + e * 6 * W + c;
"""
    + _rows("s", "h", True)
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
    + f"""
    float h[9], s[9], g[9], t[9], dr[6] = {{0, 0, 0, 0, 0, 0}};
    for (int j = 0; j < 9; j++) h[j] = x[(n * 9 + j) * C + cc];
    const device float* w = wig + e * {NP};
    const device float* r = rad + e * 6 * W + c;
"""
    + _rows("s", "h", True)
    + """
    for (int i = 0; i < 9; i++) {
        dr[krow[i]] += d[i] * s[i];
        g[i] = d[i] * r[krow[i] * W];
    }
    for (int k = 0; k < 6; k++) atomic_store_explicit(&drad[(e * 6 + k) * W + c], dr[k], memory_order_relaxed);
"""
    + _rows("t", "g", False)
    + """
    for (int j = 0; j < 9; j++) atomic_fetch_add_explicit(&dx[(n * 9 + j) * C + cc], t[j], memory_order_relaxed);
"""
    + _reduce(
        "g",
        "h",
        f"atomic_store_explicit(&dwig[e * {NP} + c], s, memory_order_relaxed);",
    ),
)

_GATE = f"""
    const int c = thread_position_in_grid.x, e = thread_position_in_grid.y, W = C;
    const int lm[9] = {{{_ints(L_M)}}};
    float v[9], sg[3];
    for (int j = 0; j < 3; j++) v[j] = u0[(e * 5 + 2 + j) * C + c];
    for (int j = 0; j < 4; j++) v[3 + j] = u1[(e * 4 + j) * C + c];
    for (int j = 0; j < 2; j++) v[7 + j] = u2[(e * 2 + j) * C + c];
    sg[0] = v[0], sg[1] = u0[e * 5 * C + c], sg[2] = u0[(e * 5 + 1) * C + c];
    for (int l = 0; l < 3; l++) {{  // as MLX's sigmoid
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(sg[l])));
        sg[l] = sg[l] < 0 ? y : 1.0f - y;
    }}
"""

_gate_fwd = mx.fast.metal_kernel(
    name="so2_gate",
    input_names=["u0", "u1", "u2"],
    output_names=["o0", "o1", "o2"],
    source=_GATE
    + """
    float o[9];
    for (int i = 0; i < 9; i++) o[i] = v[i] * sg[lm[i]];
"""
    + _STORE9.format(a="o", v="o"),
)

_gate_bwd = mx.fast.metal_kernel(
    name="so2_gate_vjp",
    input_names=["d0", "d1", "d2", "u0", "u1", "u2"],
    output_names=["du0", "du1", "du2"],
    source=_GATE
    + _LOAD9.format(a="d", v="d")
    + """
    float dg[3] = {0, 0, 0};
    for (int i = 0; i < 9; i++) {
        dg[lm[i]] += d[i] * v[i];
        d[i] *= sg[lm[i]];
    }
    for (int l = 0; l < 3; l++) dg[l] *= sg[l] * (1.0f - sg[l]);
    d[0] += dg[0];
    du0[e * 5 * C + c] = dg[1];
    du0[(e * 5 + 1) * C + c] = dg[2];
    for (int j = 0; j < 3; j++) du0[(e * 5 + 2 + j) * C + c] = d[j];
    for (int j = 0; j < 4; j++) du1[(e * 4 + j) * C + c] = d[3 + j];
    for (int j = 0; j < 2; j++) du2[(e * 2 + j) * C + c] = d[7 + j];
""",
)

_rs_fwd = mx.fast.metal_kernel(
    name="rotate_scatter",
    input_names=["o0", "o1", "o2", "wie", "dst"],
    output_names=["out"],
    atomic_outputs=True,
    source="""
    const int W = C;
    const int c = thread_position_in_grid.x, e = thread_position_in_grid.y, n = dst[e];
"""
    + _LOAD9.format(a="o", v="v")
    + f"""
    const device float* w = wie + e * {NP};
    float s[9];
"""
    + _rows("s", "v", False)
    + """
    for (int j = 0; j < 9; j++) atomic_fetch_add_explicit(&out[(n * 9 + j) * C + c], s[j], memory_order_relaxed);
""",
)

_rs_bwd = mx.fast.metal_kernel(
    name="rotate_scatter_vjp",
    input_names=["dout", "o0", "o1", "o2", "wie", "dst"],
    output_names=["d0", "d1", "d2", "dwie"],
    source=f"""
    const int W = C;
    const int c = thread_position_in_grid.x, e = thread_position_in_grid.y, n = dst[e];
    float g[9], d[9];
    for (int j = 0; j < 9; j++) g[j] = dout[(n * 9 + j) * C + c];
    const device float* w = wie + e * {NP};
"""
    + _rows("d", "g", True)
    + _STORE9.format(a="d", v="d")
    + _LOAD9.format(a="o", v="v")
    + _reduce("v", "g", f"dwie[e * {NP} + c] = s;"),
)

# rotate_scatter with only m0 rows (o1 = o2 = 0): the edge degree embedding
_ed_fwd = mx.fast.metal_kernel(
    name="edge_degree",
    input_names=["o0", "wie", "dst"],
    output_names=["out"],
    atomic_outputs=True,
    source=f"""
    const int W = C;
    const int c = thread_position_in_grid.x, e = thread_position_in_grid.y, n = dst[e];
    const device float* w = wie + e * {NP};
    float v[3], s[9];
    for (int j = 0; j < 3; j++) v[j] = o0[(e * 3 + j) * W + c];
"""
    + _rows("s", "v", False, P0)
    + """
    for (int j = 0; j < 9; j++) atomic_fetch_add_explicit(&out[(n * 9 + j) * C + c], s[j], memory_order_relaxed);
""",
)

_ed_bwd = mx.fast.metal_kernel(
    name="edge_degree_vjp",
    input_names=["dout", "o0", "wie", "dst"],
    output_names=["d0", "dwie"],
    header=f"constant int p0[{len(P0)}] = {{{_ints(P0)}}};",
    source=f"""
    const int W = C;
    const int c = thread_position_in_grid.x, e = thread_position_in_grid.y, n = dst[e];
    const device float* w = wie + e * {NP};
    float g[9], d[9], v[3];
    for (int j = 0; j < 9; j++) g[j] = dout[(n * 9 + j) * C + c];
    for (int j = 0; j < 3; j++) v[j] = o0[(e * 3 + j) * W + c];
"""
    + _rows("d", "g", True, P0)
    + """
    for (int j = 0; j < 3; j++) d0[(e * 3 + j) * W + c] = d[j];
"""
    + _reduce("v", "g", f"dwie[e * {NP} + p0[c]] = s;", P0),
)


def _run(kernel, inputs, C, W, E, shapes, init=None):
    """init: fill value for outputs that are accumulated into (None: every element is written)."""
    return kernel(
        inputs=inputs,
        template=[("C", C)],
        grid=(W, E, 1),
        threadgroup=(W, 1, 1),
        output_shapes=shapes,
        output_dtypes=[mx.float32] * len(shapes),
        init_value=init,
    )


@mx.custom_function
def so2_gate(u0, u1, u2):
    E, C = u1.shape[0], u1.shape[1] // 4
    return tuple(
        _run(_gate_fwd, [u0, u1, u2], C, C, E, [(E, 3 * C), u1.shape, u2.shape])
    )


@so2_gate.vjp
def _(primals, cot, _out):
    E, C = primals[1].shape[0], primals[1].shape[1] // 4
    return tuple(_run(_gate_bwd, [*cot, *primals], C, C, E, [p.shape for p in primals]))


def edge_ops(src, dst, N, C):
    """gather_rotate(x, wig, rad) -> (m0, m1, m2), rotate_scatter(o0, o1, o2, wie) -> [N, 9, C]
    and edge_degree(o0, wie) = rotate_scatter(o0, 0, 0, wie) for a fixed graph (src, dst int32 [E])."""
    E = src.shape[0]
    blocks = lambda w: [(E, 3 * w), (E, 4 * w), (E, 2 * w)]

    @mx.custom_function
    def gather_rotate(x, wig, rad):
        return tuple(_run(_gr_fwd, [x, wig, rad, src, dst], C, 2 * C, E, blocks(2 * C)))

    @gather_rotate.vjp
    def _(primals, cot, _out):
        shapes = [p.shape for p in primals]
        return tuple(_run(_gr_bwd, [*cot, *primals, src, dst], C, 2 * C, E, shapes, 0))

    @mx.custom_function
    def rotate_scatter(o0, o1, o2, wie):
        return _run(_rs_fwd, [o0, o1, o2, wie, dst], C, C, E, [(N, 9, C)], 0)[0]

    @rotate_scatter.vjp
    def _(primals, cot, _out):
        cot = cot[0] if isinstance(cot, (list, tuple)) else cot
        shapes = blocks(C) + [primals[3].shape]
        return tuple(_run(_rs_bwd, [cot, *primals, dst], C, C, E, shapes))

    @mx.custom_function
    def edge_degree(o0, wie):
        return _run(_ed_fwd, [o0, wie, dst], C, C, E, [(N, 9, C)], 0)[0]

    @edge_degree.vjp
    def _(primals, cot, _out):
        cot = cot[0] if isinstance(cot, (list, tuple)) else cot
        shapes = [p.shape for p in primals]  # dwie: zero outside the m0 pairs
        return tuple(_run(_ed_bwd, [cot, *primals, dst], C, C, E, shapes, 0))

    return gather_rotate, rotate_scatter, edge_degree
