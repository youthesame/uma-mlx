# Relaxation defaults: Sella for molecules, LBFGS with exp_cell_factor=1 and maxstep=0.05 for crystals

Python's `relax()` and the `uma-mlx relax` command choose the optimizer from the periodicity of the structure.

## Molecules: Sella in internal coordinates with exact_geodesic=False

Sella needs 1/5 to 1/9 of the force calls of BFGS, LBFGS or FIRE. It took 14 calls for aspirin, 19 for ibuprofen and 13 for atorvastatin. It also reaches lower energies, because BFGS tends to stop on soft torsions. `exact_geodesic=False` halves the time Sella spends on its own work, and final energies change by at most 0.07 meV. geomeTRIC needed 1.5 to 2 times as many calls as Sella and more time per step.

## Crystals: LBFGS with FrechetCellFilter

By default (`exp_cell_factor` equal to the number of atoms), ASE scales the cell force to virial divided by the number of atoms. A relaxation that stops at fmax 0.01 then leaves about 150 MPa of stress, and the benzene volume varied from 461 to 490 Å³ between optimizers. With `exp_cell_factor=1` the residual stress is about 2 MPa or less.

With `exp_cell_factor=1`, LBFGS's step limit (`maxstep`, 0.2 by default) also bounds the cell strain per step, so one step can strain the cell by 20 %. With this setting, the benzene crystal sometimes collapsed into a denser minimum (409 Å³, 0.11 eV per molecule higher). The same command did this in 1 of 4 runs, because results vary slightly between runs ([0003](0003-fused-metal-edge-kernels.md)). With `maxstep=0.05`, all 16 benzene runs reached 461 Å³, and pentacene converged in 46 steps every time.

BFGS and BFGS with `FixSymmetry` needed about as many steps. FIRE needed about 1000 steps and stopped at a different minimum for pentacene. PreconLBFGS combined with this filter used more than 50 GB of memory while building its preconditioner.

## Slabs

For partly periodic structures, LBFGS moves only the atoms, because the cell may be singular.
