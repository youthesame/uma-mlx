"""The Metal kernels and their VJPs against dense MLX references. The Wigner layout is derived
here from the (l, m) orderings, independently of kernels.PAIRS / TO_M / KROW."""

import mlx.core as mx
import numpy as np
import pytest

from uma_mlx.kernels import edge_ops, so2_gate

pytestmark = pytest.mark.gpu

LM = [(l, m) for l in range(3) for m in range(-l, l + 1)]  # l-ordered (e3nn / fairchem)
# fairchem CoefficientMapping: m = 0, then +-1, then +-2, each by l
M_ORDER = [(l, 0) for l in range(3)] + [
    (l, s * m) for m in (1, 2) for s in (1, -1) for l in range(m, 3)
]
TO_M = [LM.index(c) for c in M_ORDER]
L_OF = [l for l, _ in M_ORDER]
# one radial row per (l, |m|)
RAD_ROWS = list(dict.fromkeys((l, abs(m)) for l, m in M_ORDER))
KROW = [RAD_ROWS.index((l, abs(m))) for l, m in M_ORDER]
# (first l-ordered index, size, offset in the 35)
BLOCKS = [(0, 1, 0), (1, 3, 1), (4, 5, 10)]
C, N, E = 128, 3, 40  # few atoms: many edges scatter onto the same atom


def dense_wigner(w):
    """[E, 35] -> [E, 9, 9]: row-major l = 0, 1, 2 blocks of D, rows permuted to m order."""
    D = mx.zeros((w.shape[0], 9, 9))
    for s, n, o in BLOCKS:
        D[:, s : s + n, s : s + n] = w[:, o : o + n * n].reshape(-1, n, n)
    return D[:, mx.array(TO_M)]


def blocks(v):  # [E, 9, W] -> m0 [E, 3W], m1 [E, 4W], m2 [E, 2W]
    return [v[:, a:b].reshape(v.shape[0], -1) for a, b in ((0, 3), (3, 7), (7, 9))]


def unblocks(*bs):
    return mx.concatenate(
        [b.reshape(b.shape[0], n, -1) for b, n in zip(bs, (3, 4, 2), strict=True)], 1
    )


def gather_rotate_ref(src, dst):
    def f(x, wig, rad):
        xcat = mx.concatenate([x[src], x[dst]], -1)
        r = rad.reshape(E, 6, 2 * C)[:, mx.array(KROW)]
        return blocks(dense_wigner(wig) @ xcat * r)

    return f


def so2_gate_ref(u0, u1, u2):
    v = unblocks(u0[:, 2 * C :], u1, u2)
    g = mx.sigmoid(mx.stack([v[:, 0], u0[:, :C], u0[:, C : 2 * C]], 1))
    return blocks(v * g[:, mx.array(L_OF)])


def rotate_scatter_ref(dst):
    def f(o0, o1, o2, wie):
        s = dense_wigner(wie).swapaxes(1, 2) @ unblocks(o0, o1, o2)
        return mx.zeros((N, 9, C)).at[dst].add(s)

    return f


def rn(*shape):
    return mx.random.normal(shape)


def assert_vjp(f, ref, primals):
    out = f(*primals)
    outs = out if isinstance(out, (list, tuple)) else [out]
    cot = [rn(*o.shape) for o in outs]
    (o1, g1), (o2, g2) = (mx.vjp(lambda *p, h=h: h(*p), primals, cot) for h in (f, ref))
    for a, b in zip([*o1, *g1], [*o2, *g2], strict=True):
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=1e-4, atol=1e-4)
    return g1


@pytest.fixture
def graph():
    mx.random.seed(0)
    rng = np.random.default_rng(0)
    src, dst = (mx.array(rng.integers(0, N, E), mx.int32) for _ in range(2))
    return src, dst, edge_ops(src, dst, N, C)


def test_gather_rotate(graph):
    src, dst, (gather_rotate, _, _) = graph
    assert_vjp(
        gather_rotate,
        gather_rotate_ref(src, dst),
        [rn(N, 9, C), rn(E, 35), rn(E, 12 * C)],
    )


def test_so2_gate():
    mx.random.seed(1)
    u = [3 * rn(E, 5 * C), 3 * rn(E, 4 * C), 3 * rn(E, 2 * C)]
    assert_vjp(so2_gate, so2_gate_ref, u)


def test_rotate_scatter(graph):
    _, dst, (_, rotate_scatter, _) = graph
    assert_vjp(
        rotate_scatter,
        rotate_scatter_ref(dst),
        [rn(E, 3 * C), rn(E, 4 * C), rn(E, 2 * C), rn(E, 35)],
    )


def test_edge_degree(graph):
    _, dst, (_, _, edge_degree) = graph
    rs = rotate_scatter_ref(dst)
    ref = lambda o0, wie: rs(o0, mx.zeros((E, 4 * C)), mx.zeros((E, 2 * C)), wie)
    _, dwie = assert_vjp(edge_degree, ref, [rn(E, 3 * C), rn(E, 35)])
    # rows of D (l-ordered) that are m = 0 coefficients; entries elsewhere have zero gradient
    m0 = {TO_M[i] for i in range(3)}
    zero = [
        o + r * n + c
        for s, n, o in BLOCKS
        for r in range(n)
        for c in range(n)
        if s + r not in m0
    ]
    assert len(zero) == 35 - 9 and not np.array(dwie)[:, zero].any()
