"""NVE MD with the MLX UMA calculator: energy conservation + spot check vs official fairchem."""

import sys
import time

import numpy as np
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from mols import waters
from official import official

from uma_mlx import UMACalculator

nsteps, dt = int(sys.argv[1]), float(sys.argv[2])
atoms = waters(30)
atoms.info.update(charge=0, spin=1)
atoms.calc = UMACalculator(task_name="omol")
MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=np.random.default_rng(0))
Stationary(atoms)
dyn = VelocityVerlet(atoms, dt * units.fs)
E0 = atoms.get_total_energy()
log = []
t0 = time.perf_counter()


def rec():
    log.append((dyn.nsteps, atoms.get_total_energy() - E0, atoms.get_temperature()))


dyn.attach(rec, interval=max(1, nsteps // 20))
dyn.run(nsteps)
wall = time.perf_counter() - t0
for st, de, T in log:
    print(f"step {st:5d}  E_tot-E0 = {de * 1e3:+8.3f} meV  T = {T:6.1f} K")
print(
    f"{nsteps} steps, dt={dt} fs: {wall / nsteps * 1e3:.1f} ms/step -> {86400 / (wall / nsteps) * dt * 1e-6:.2f} ns/day"
)
ref = atoms.copy()
ref.calc = official("omol")
print(
    f"final frame vs official: |dE|={abs(ref.get_potential_energy() - atoms.get_potential_energy()):.1e} eV"
    f"  max|dF|={np.abs(ref.get_forces() - atoms.get_forces()).max():.1e} eV/A"
)
