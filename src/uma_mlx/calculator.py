"""ASE calculator running UMA on MLX. Loads a converted checkpoint (convert.py); the expert
weights live on the GPU and are mixed there per composition/charge/spin, and every force call is
pure MLX (no torch / fairchem at run time).
"""

import mlx.core as mx
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list

from .convert import read_meta, weights_path
from .model import complex_weight, efs, mole_coefficients, postprocess

PAD = 32  # padded edge counts are multiples of this
SKIN = 1.0  # neighbour list is built to cutoff + SKIN and reused until an atom moves SKIN / 2


class UMACalculator(Calculator):
    """UMACalculator("uma-s-1p2p1", task_name="omol"). model: a name set up with
    `uma-mlx setup` or a .safetensors path. Charge / spin are read from atoms.info."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]  # noqa: RUF012 (ASE API)

    def __init__(self, model="uma-s-1p2p1", task_name="omol", **kw):
        super().__init__(**kw)
        path = weights_path(model)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found: run `uma-mlx setup {model}` once"
            )
        self.base: dict[str, mx.array] = mx.load(str(path))  # ty: ignore[invalid-assignment]
        meta = read_meta(path)
        t = meta["tasks"][task_name]
        self.refs = (t["rmsd"], t["mean"], np.array(t["elem"]))
        self.cfg = dict(meta["cfg"], cutoff=meta["cutoff"])
        self.task, self.expert, self.cutoff = task_name, t["expert"], meta["cutoff"]
        self.include_self = meta["comp_include_self"]
        self.key, self.nl, self.esize = None, None, 0

    def _merge(self, Z, q, s):
        """Same as fairchem's merge_MOLE_model: weight = sum_e coeff[e] * weights[e]; the head
        experts are per dataset (one-hot)."""
        coef = mole_coefficients(self.base, Z, q, s, self.task, self.include_self)
        self.S = S = dict(self.base)
        for k in [k for k in S if k.endswith(".weights")]:
            W = S.pop(k)
            S[k[:-1]] = (
                W[self.expert]
                if k.startswith("head.")
                else mx.einsum("e,eoi->oi", coef, W)
            )
        for k in [k for k in S if k.endswith(".fc.weight") and ".so2_m_conv." in k]:
            S[k[:-6] + "wc"] = complex_weight(S[k])
        mx.eval(S)
        # mx.compile retraces when the edge count changes; padding (calculate, esize) keeps that rare
        self.fn = mx.compile(
            lambda pos, cell, Z, src, dst, off: efs(
                self.S, self.cfg, pos, cell, Z, src, dst, off, q, s, self.task
            )
        )

    def _neighbors(self, a):
        """Pairs within the cutoff, filtered from a cached cutoff + SKIN list. Exact: the list is
        rebuilt once a pair outside cutoff + SKIN could have come within the cutoff. With the cell
        change as an affine map M (cell = cell_ref @ M) and d the atom displacements beyond it,
        |v| >= |v_ref| (1 - |M - I|) - 2 max|d| (for a fixed cell: rebuild when max|d| > SKIN / 2)."""
        pos, cell, nl = a.positions, np.array(a.cell), self.nl
        if nl is None or not self._reusable(nl, pos, cell, a.pbc):
            nl = self.nl = (
                pos.copy(),
                cell,
                a.pbc.copy(),
                *neighbor_list("ijS", a, self.cutoff + SKIN),
            )
        i, j, S_ = nl[3:]
        v = pos[j] - pos[i] + S_ @ cell
        k = np.einsum("ij,ij->i", v, v) < self.cutoff**2
        return i[k], j[k], S_[k]

    def _reusable(self, nl, pos, cell, pbc):
        pos0, cell0, pbc0 = nl[:3]
        if pos.shape != pos0.shape or not np.array_equal(pbc, pbc0):
            return False
        if np.array_equal(cell, cell0):
            M = np.eye(3)
        elif pbc.all():
            M = np.linalg.solve(cell0, cell)
        else:  # partly periodic: the cell may be singular, just rebuild
            return False
        d = np.sqrt(((pos - pos0 @ M) ** 2).sum(1)).max()
        return (self.cutoff + SKIN) * (
            1 - np.linalg.norm(M - np.eye(3), 2)
        ) - 2 * d >= self.cutoff

    def check_state(
        self, atoms, tol=1e-15
    ):  # ASE ignores atoms.info; charge/spin live there
        q = lambda a: (a.info.get("charge"), a.info.get("spin"))
        changed = super().check_state(atoms, tol)
        return (
            changed + ["info"]
            if self.atoms is not None and q(atoms) != q(self.atoms)
            else changed
        )

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        assert a is not None
        q, s = (
            int(a.info.get("charge", 0)),
            int(a.info.get("spin", 0 if self.task != "omol" else 1)),
        )
        Z = a.numbers
        key = (
            tuple(np.bincount(Z)),
            q,
            s,
        )  # MOLE routing depends only on these (+ task)
        if key != self.key:
            self._merge(Z, q, s)
            self.key = key
        i, j, S_ = self._neighbors(a)
        # mx.compile retraces for every new edge count, so pad (src == dst, zero offset: ignored by
        # the model). Keep the current size while it fits with <= ~5 % waste; otherwise take ~1 %
        # headroom (ADR 0003: relaxations retrace more often but waste less, single points gain).
        E = len(i)
        if not E < self.esize <= 1.05 * E + PAD:
            self.esize = (int(1.01 * E) // PAD + 1) * PAD
            mx.clear_cache()  # drop buffers sized for the old edge count (ADR 0003)
        pad = self.esize - E
        src, dst = (
            np.concatenate([v, np.zeros(pad, int)]).astype(np.int32) for v in (j, i)
        )
        off = np.concatenate([S_, np.zeros((pad, 3))])
        # real cell whenever any direction is periodic (offsets are 0 along the others)
        cell = np.array(a.cell) if a.pbc.any() else np.eye(3)
        E, F, St = self.fn(
            mx.array(a.positions, mx.float32),
            mx.array(cell, mx.float32),
            mx.array(Z),
            mx.array(src),
            mx.array(dst),
            mx.array(off, mx.float32),
        )
        mx.eval(E, F, St)
        E, F = postprocess(E.item(), np.array(F, np.float64), self.refs, Z)
        self.results = {"energy": E, "free_energy": E, "forces": F}
        if (
            a.pbc.all()
        ):  # stress = virial / V of the raw model, scaled by the normalizer
            st = np.array(St, np.float64) * self.refs[0]
            self.results["stress"] = st.flat[[0, 4, 8, 5, 2, 1]]
