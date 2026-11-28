"""Fine-grained cost of the pieces of one E+F call (forward + VJP w.r.t. every input that depends
on positions), each compiled and timed in isolation at the real shapes of a molecule.

Usage: uv run -- python op_profile.py [molecule]
"""

import sys
import time

import mlx.core as mx
import numpy as np
from ase.neighborlist import neighbor_list
from mols import SMILES, from_smiles

import uma_mlx.model as U
from uma_mlx import UMACalculator
from uma_mlx.kernels import NP, edge_ops, so2_gate

name = sys.argv[1] if len(sys.argv) > 1 else "atorvastatin"
calc = UMACalculator(task_name="omol")
a = from_smiles(SMILES[name])
a.calc = calc
a.get_potential_energy()
i, j, S_ = neighbor_list("ijS", a, 6.0)
S, cfg = calc.S, calc.cfg
src, dst = mx.array(j), mx.array(i)
N, E, C, L = len(a), len(i), 128, 2
g = (mx.array(a.numbers), src, dst, mx.array(S_, mx.float32), 0, 1, "omol")
pos, cell = mx.array(a.positions, mx.float32), mx.array(np.eye(3), mx.float32)
p = "bb.blocks.0"
mx.random.seed(0)
rn = lambda *s: mx.random.normal(s)


def tmin(f, n=20):
    for _ in range(3):
        mx.eval(f())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(f())
        ts.append(time.perf_counter() - t0)
    return min(ts) * 1e3


def piece(label, fn, *args):
    """fn(*args) -> array; time fwd only and fwd + VJP w.r.t. all args (random cotangent)."""
    out = fn(*args)
    ct = [rn(*o.shape) for o in out] if isinstance(out, list) else rn(*out.shape)
    fwd = mx.compile(fn)
    vjp = mx.compile(
        lambda *x: mx.vjp(fn, list(x), ct if isinstance(ct, list) else [ct])[1]
    )
    tf, tb = tmin(lambda: fwd(*args)), tmin(lambda: vjp(*args))
    print(f"  {label:38s} fwd {tf:5.2f} ms   fwd+vjp {tb:5.2f} ms", flush=True)
    return tb


x = rn(N, 9, C)
wig, wie = rn(E, NP), rn(E, NP)
nx = S[f"{p}.edge_wise.so2_conv_1.rad_func.net.0.weight"].shape[1]
xe = rn(E, nx)
print(f"{name}: N={N} E={E}")
fef, fe = (
    mx.compile(lambda q, c: U.efs(S, cfg, q, c, *g)),
    mx.compile(lambda q, c: U.energy_fn(S, cfg, q, c, *g)),
)
print(
    f"full E+F (compiled): {tmin(lambda: fef(pos, cell)):.2f} ms, energy only: {tmin(lambda: fe(pos, cell)):.2f} ms"
)
print("per layer pieces:")
t = {}
ops = edge_ops(src.astype(mx.int32), dst.astype(mx.int32), N, C)
P1, P2 = f"{p}.edge_wise.so2_conv_1", f"{p}.edge_wise.so2_conv_2"
t["radial"] = piece(
    "radial MLP conv1 (x_edge)", lambda e: U.radial_mlp(S, P1 + ".rad_func", e), xe
)
rad = U.radial_mlp(S, P1 + ".rad_func", xe)
t["gather"] = piece(
    "gather_rotate kernel (x, wig, rad)", lambda *a: list(ops[0](*a)), x, wig, rad
)
m = ops[0](x, wig, rad)


def middle(m0, m1, m2):  # edge_messages between the gather and scatter kernels
    o0, o1, o2 = so2_gate(  # ty: ignore[not-iterable] (mx.custom_function)
        U.linear(S, P1 + ".fc_m0", m0),
        m1 @ S[P1 + ".so2_m_conv.0.fc.wc"],
        m2 @ S[P1 + ".so2_m_conv.1.fc.wc"],
    )
    return [
        U.linear(S, P2 + ".fc_m0", o0),
        o1 @ S[P2 + ".so2_m_conv.0.fc.wc"],
        o2 @ S[P2 + ".so2_m_conv.1.fc.wc"],
    ]


t["middle"] = piece("conv1 GEMMs + gate + conv2 GEMMs (m)", middle, *m)
o = middle(*m)
t["scatter"] = piece("rotate_scatter kernel (o, wie)", ops[1], *o, wie)
lay = sum(v for v in t.values() if v)
print(f"  sum per layer {lay:.2f} ms  x4 = {4 * lay:.2f} ms")


def geo(q):
    v = q[src] - q[dst]
    d = mx.linalg.norm(v, axis=-1)
    D = U.wigner_l012(
        U.quat_edge_to_y(v / d[:, None]), S["bb.wigner_data.custom_kernels.C_l2"]
    )
    return mx.concatenate([D, d[:, None]], 1)


piece("geometry + wigner (pos)", geo, pos)
piece(
    "edge_messages total (x, xe, wig, wie)",
    lambda *a: U.edge_messages(S, p, C, *a, ops),
    x,
    xe,
    wig,
    wie,
)
