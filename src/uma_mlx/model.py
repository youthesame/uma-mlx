"""MLX re-implementation of the fairchem eSCN-MD (UMA) backbone + EFS head, with MOLE routing.

Scope: lmax == mmax == 2 (hard-coded in edge_messages / kernels), rms_norm_sh, gate activation,
spectral FF, rand_emb charge/spin, dataset embedding, quaternion Wigner, "general" backend.
Weights come from a converted checkpoint (convert.py); experts are mixed by the calculator.
"""

import mlx.core as mx
import numpy as np

from .kernels import edge_ops


def complex_weight(W):
    """SO(2) m>0 weight [2h, n] -> one GEMM [x_+, x_-] @ [[Wa, Wb], [-Wb, Wa]] that yields
    [x_+ Wa - x_- Wb, x_- Wa + x_+ Wb] (fairchem: real/imag halves recombined after the GEMM)."""
    h = W.shape[0] // 2
    Wa, Wb = W[:h].T, W[h:].T
    return mx.concatenate(
        [mx.concatenate([Wa, Wb], 1), mx.concatenate([-Wb, Wa], 1)], 0
    )


def linear(S, p, x):
    y = x @ S[p + ".weight"].T
    return y + S[p + ".bias"] if p + ".bias" in S else y


def layer_norm(S, p, x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) * mx.rsqrt(var + eps) * S[p + ".weight"] + S[p + ".bias"]


def radial_mlp(S, p, x):  # Linear, LayerNorm, SiLU, Linear, LayerNorm, SiLU, Linear
    x = nn_silu(layer_norm(S, p + ".net.1", linear(S, p + ".net.0", x)))
    x = nn_silu(layer_norm(S, p + ".net.4", linear(S, p + ".net.3", x)))
    return linear(S, p + ".net.6", x)


def nn_silu(x):
    return x * mx.sigmoid(x)


def rms_norm_sh(S, p, x, eps=1e-5):
    l0 = x[:, :1] - x[:, :1].mean(axis=2, keepdims=True)
    f = mx.concatenate([l0, x[:, 1:]], axis=1)
    fn = mx.einsum("nic,ia->nac", f * f, S[p + ".balance_degree_weight"])
    fn = mx.rsqrt(fn.mean(axis=2, keepdims=True) + eps)
    w = S[p + ".affine_weight"][S[p + ".expand_index"]][None]
    out = f * (fn * w)
    return mx.concatenate([out[:, :1] + S[p + ".affine_bias"], out[:, 1:]], axis=1)


def gate(S, p, gating, x, lmax):
    g = mx.sigmoid(gating).reshape(gating.shape[0], lmax, -1)[:, S[p + ".expand_index"]]
    return mx.concatenate([nn_silu(x[:, :1]), x[:, 1:] * g], axis=1)


def so3_linear(S, p, x):
    w = S[p + ".weight"][S[p + ".expand_index"]]  # [L, out, in]
    out = mx.einsum("bmi,moi->bmo", x, w)
    return mx.concatenate([out[:, :1] + S[p + ".bias"], out[:, 1:]], axis=1)


def quat_edge_to_y(v):
    ex, ey, ez = v[:, 0], v[:, 1], v[:, 2]
    eps = float(np.finfo(np.float32).eps)

    def nrm(q):
        return q / mx.sqrt(mx.maximum((q * q).sum(-1, keepdims=True), eps))

    z = mx.zeros_like(ex)
    q1 = nrm(mx.stack([1.0 + ey, -ez, z, ex], -1))
    q2 = nrm(mx.stack([-ez, 1.0 - ey, ex, z], -1))
    t = mx.clip((ey + 0.9) / 1.8, 0, 1)
    r = mx.sigmoid((2 * t - 1) / mx.maximum(t * (1 - t), eps))
    r = mx.where(t < eps, 0.0, r)
    t = mx.where(t > 1 - eps, 1.0, r)[:, None]
    q2a = mx.where((q2 * q1).sum(-1, keepdims=True) < 0, -q2, q2)
    q = (1 - t) * q2a + t * q1
    return q / mx.maximum(mx.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def wigner_l012(q, C_l2):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = mx.stack(
        [
            mx.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1
            ),
            mx.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1
            ),
            mx.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        -2,
    )
    q2 = q[:, :, None] * q[:, None, :]
    q4 = q2[:, :, :, None, None] * q2[:, None, None, :, :]
    D2 = mx.einsum("nabcd,ijabcd->nij", q4, C_l2)
    E = q.shape[0]
    D = mx.concatenate(
        [
            mx.concatenate([mx.ones((E, 1, 1)), mx.zeros((E, 1, 8))], 2),
            mx.concatenate([mx.zeros((E, 3, 1)), R, mx.zeros((E, 3, 5))], 2),
            mx.concatenate([mx.zeros((E, 5, 4)), D2], 2),
        ],
        1,
    )
    return D


def edge_messages(S, p, C, x, x_edge, wig, wie, ops):
    """Edgewise block: gather + rotate (Metal), SO(2) conv 1, gate, SO(2) conv 2, rotate back +
    scatter (Metal). Messages stay as the m-blocks m0 [E, 3*ch], m+-1 [E, 4*ch], m+-2 [E, 2*ch]."""
    gather_rotate, rotate_scatter = ops
    p1, p2 = p + ".edge_wise.so2_conv_1", p + ".edge_wise.so2_conv_2"
    m0, m1, m2 = gather_rotate(x, wig, radial_mlp(S, p1 + ".rad_func", x_edge))
    E = m0.shape[0]
    y0 = linear(S, p1 + ".fc_m0", m0)
    g, y0 = (
        y0[:, : 2 * C].reshape(E, 2, C),
        y0[:, 2 * C :].reshape(E, 3, C),
    )  # gating for l = 1, 2
    sg = mx.sigmoid(
        g
    )  # gate: SiLU on l = 0, sigmoid(g_l) on l > 0 (rows of m0: l = 0, 1, 2)
    y0 = y0 * mx.sigmoid(mx.concatenate([y0[:, :1], g], 1))
    y1 = (m1 @ S[p1 + ".so2_m_conv.0.fc.wc"]).reshape(E, 2, 2, C) * sg[
        :, None
    ]  # rows l = 1, 2
    y2 = (m2 @ S[p1 + ".so2_m_conv.1.fc.wc"]).reshape(E, 2, C) * sg[
        :, 1:2
    ]  # rows l = 2
    return rotate_scatter(
        linear(S, p2 + ".fc_m0", y0.reshape(E, -1)),
        y1.reshape(E, -1) @ S[p2 + ".so2_m_conv.0.fc.wc"],
        y2.reshape(E, -1) @ S[p2 + ".so2_m_conv.1.fc.wc"],
        wie,
    )


def edgewise_chunked(S, p, cfg, x, x_edge, wig, wie, src, dst):
    """Edge messages, optionally in edge chunks with recomputation (like fairchem's
    activation checkpointing). Position-dependent inputs are passed explicitly so that
    mx.checkpoint differentiates through them."""
    C, N = cfg["C"], x.shape[0]

    def make_chunk(src, dst):  # integer indices are closed over (no VJP w.r.t. indices)
        ops = edge_ops(src.astype(mx.int32), dst.astype(mx.int32), N, C)
        return lambda x, x_edge, wig, wie: edge_messages(
            S, p, C, x, x_edge, wig, wie, ops
        )

    n = cfg.get("chunk")
    if not n:
        return make_chunk(src, dst)(x, x_edge, wig, wie)
    out = 0
    for s in range(0, src.shape[0], n):
        sl = slice(s, s + n)
        f = mx.checkpoint(make_chunk(src[sl], dst[sl]))
        out = out + f(x, x_edge[sl], wig[sl], wie[sl])
    return out


def csd_embedding(S, charge, spin, dataset):
    """Charge / spin / dataset embedding [1, C]."""
    chg = S["bb.charge_embedding.rand_emb.weight"][charge + 100]
    spn = S["bb.spin_embedding.rand_emb.weight"][spin]
    ds = S[f"bb.dataset_embedding.dataset_emb_dict.{dataset}.weight"]
    return nn_silu(
        linear(S, "bb.mix_csd", mx.concatenate([chg[None], spn[None], ds], 1))
    )


def mole_coefficients(S, Z, charge, spin, dataset, include_self=False):
    """Expert mixing coefficients [experts] (fairchem set_MOLE_coefficients, one system):
    routing MLP on [mean composition embedding, csd embedding], softmax + 0.005.
    include_self: UMA-S-1.2 also averages in a zero row (its composition-mean bug)."""
    comp = S["bb.composition_embedding.weight"][mx.array(Z)].sum(0) / (
        len(Z) + include_self
    )
    x = mx.concatenate([comp[None], csd_embedding(S, charge, spin, dataset)], 1)
    for i in (0, 2, 4):
        x = nn_silu(linear(S, f"bb.routing_mlp.{i}", x))
    return mx.softmax(x, axis=-1)[0] + 0.005


def energy_fn(S, cfg, pos, cell, Z, src, dst, offsets, charge, spin, dataset):
    C, L, nl, cutoff = cfg["C"], cfg["lmax"], cfg["num_layers"], cfg["cutoff"]
    N = pos.shape[0]
    b = "bb."
    csd = csd_embedding(S, charge, spin, dataset)
    # geometry (differentiable w.r.t. pos and cell)
    vec = pos[src] - pos[dst] + offsets @ cell
    # padding edges (src == dst, zero offset; also the dummy edge of an isolated system, as in
    # fairchem) are placed beyond the cutoff: envelope 0, no contribution, no gradient
    pad = (src == dst) & (offsets == 0).all(-1)
    vec = mx.where(pad[:, None], 1.0 + cutoff, vec)
    dist = mx.linalg.norm(vec, axis=-1)
    q = quat_edge_to_y(vec / dist[:, None])  # gamma = 0 (reference is patched to match)
    D = wigner_l012(q, S[b + "wigner_data.custom_kernels.C_l2"])
    to_m = S[b + "mappingReduced.to_m"]
    wig = to_m @ D
    wig_inv = D.transpose(0, 2, 1) @ to_m.T
    # node init
    x0 = S[b + "sphere_embedding.weight"][Z] + csd
    x = mx.concatenate([x0[:, None], mx.zeros((N, (L + 1) ** 2 - 1, C))], 1)
    # edge features
    d = dist / cutoff
    p_ = 5.0
    env = 1 + d**p_ * (
        -(p_ + 1) * (p_ + 2) / 2 + d * (p_ * (p_ + 2) - p_ * (p_ + 1) / 2 * d)
    )
    env = mx.where(d < 1, env, 0.0)
    off = S[b + "distance_expansion.offset"]
    coeff = -0.5 / (2.0 * (cutoff / (off.shape[0] - 1))) ** 2
    gauss = mx.exp(coeff * (dist[:, None] - off[None]) ** 2)
    x_edge = mx.concatenate(
        [
            gauss,
            S[b + "source_embedding.weight"][Z[src]],
            S[b + "target_embedding.weight"][Z[dst]],
        ],
        1,
    )
    wig_inv_env = wig_inv * env[:, None, None]
    rad = radial_mlp(S, b + "edge_degree_embedding.rad_func", x_edge).reshape(
        -1, L + 1, C
    )
    x = x.at[dst].add((wig_inv_env[:, :, : L + 1] @ rad) / 5.0)
    # message-passing blocks
    for i in range(nl):
        p = f"{b}blocks.{i}"
        res = x
        x = rms_norm_sh(S, p + ".norm_1", x)
        x = mx.concatenate([x[:, :1] + csd, x[:, 1:]], 1)
        x = edgewise_chunked(S, p, cfg, x, x_edge, wig, wig_inv_env, src, dst) + res
        res = x
        x = rms_norm_sh(S, p + ".norm_2", x)
        a = p + ".atom_wise"
        gs = nn_silu(linear(S, a + ".scalar_mlp.0", x[:, 0]))
        y = so3_linear(S, a + ".so3_linear_1", x)
        y = gate(S, a + ".act", gs, y, L)
        x = so3_linear(S, a + ".so3_linear_2", y) + res
        for key, target in (
            ("charge_ch", charge),
            ("spin_ch", spin - 1),
        ):  # balance_channels
            if cfg.get(key) and cfg[key][1] > cfg[key][0]:
                s, e_ = cfg[key]
                ch = x[:, 0, s:e_]
                ch = ch - (ch.sum(0) - target) / N
                l0 = mx.concatenate([x[:, :1, :s], ch[:, None], x[:, :1, e_:]], 2)
                x = mx.concatenate([l0, x[:, 1:]], 1)
    x = rms_norm_sh(S, b + "norm", x)
    h = "head.energy_block"
    e = nn_silu(linear(S, h + ".0", x[:, 0]))
    e = nn_silu(linear(S, h + ".2", e))
    return linear(S, h + ".4", e).sum()


def postprocess(E, F, refs, Z):
    """Raw model output -> physical units: normalizer (rmsd, mean) and element references."""
    rmsd, mean, elem = refs
    return E * rmsd + mean + float(np.asarray(elem)[np.asarray(Z)].sum()), F * rmsd


def efs(S, cfg, pos, cell, *graph):
    """Energy, forces, stress (same virial formula as fairchem outputs.compute_forces_and_stress)."""
    f = lambda p, c: energy_fn(S, cfg, p, c, *graph)
    E, (gp, gc) = mx.value_and_grad(f, argnums=(0, 1))(pos, cell)
    pv = (gp[:, :, None] * pos[:, None, :]).sum(0)
    cv = cell.T @ gc
    vir = (pv + pv.T + cv + cv.T) / 2
    a, b_, c = cell[0], cell[1], cell[2]
    vol = mx.abs(
        (
            a
            * mx.stack(
                [
                    b_[1] * c[2] - b_[2] * c[1],
                    b_[2] * c[0] - b_[0] * c[2],
                    b_[0] * c[1] - b_[1] * c[0],
                ]
            )
        ).sum()
    )
    return E, -gp, vir / vol
