"""Organic test molecules: SMILES -> RDKit ETKDG + MMFF geometry -> ASE Atoms."""

import numpy as np
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

SMILES = {
    "ethanol": "CCO",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "atorvastatin": "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O",
}


def from_smiles(smi, seed=0):
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    rdDistGeom.EmbedMolecule(m, randomSeed=seed)
    rdForceFieldHelpers.MMFFOptimizeMolecule(m)
    a = Atoms([x.GetSymbol() for x in m.GetAtoms()], m.GetConformer().GetPositions())
    a.info.update(charge=Chem.GetFormalCharge(m), spin=1)
    return a


def kabsch_rmsd(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return np.sqrt(((a @ r - b) ** 2).sum(1).mean())


def waters(n, seed=0):
    """n randomly oriented water molecules on a 3.1 A grid (4 x 4 per layer)."""
    from ase.build import molecule

    rng = np.random.default_rng(seed)
    a = Atoms()
    for k in range(n):
        w = molecule("H2O")
        w.rotate(rng.uniform(0, 360), rng.normal(size=3))
        w.translate(3.1 * np.array([k % 4, (k // 4) % 4, k // 16]))
        a += w
    return a
