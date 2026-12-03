# Benchmarks and the measurements behind the defaults

Numbers are from an M4 Pro with 64 GB of memory (macOS, MLX, fp32), against the official fairchem implementation (commit `1d408a1`) in fp32 on the CPU. Run the scripts from this directory, for example `cd bench && uv run python cryst_opt.py mlx benzene`. `md_nve.py`, `opt_versus.py` and `cryst_opt.py` compare with the official implementation through `official.py`, which needs fairchem (installed by `uv sync`).

| Script | Measures |
|---|---|
| `opt_versus.py [molecule ...]` | the same optimizer with both calculators: time, force calls, final-structure agreement |
| `cryst_opt.py [mlx\|official\|both] [crystal ...]` | BFGS, LBFGS, FIRE and BFGS + `FixSymmetry` on the benzene and pentacene crystals, cell included |
| `opt_time.py [optimizer]` | calculator time against optimizer time for the test molecules |
| `seq_opt.py` | molecules in turn in one process, including expert mixing and compilation |
| `md_nve.py STEPS DT_FS` | NVE energy conservation of (H₂O)₃₀ and a spot check against the official implementation |
| `op_profile.py [molecule]` | forward and VJP time of each piece of one layer |

## Relaxation defaults (`relax()`, `uma-mlx relax`)

- Molecules: Sella in internal coordinates needs 1/5 to 1/9 of the force calls of BFGS, LBFGS or FIRE (14 for aspirin, 19 for ibuprofen, 13 for atorvastatin) and reaches lower energies, because BFGS tends to stop on soft torsions. `exact_geodesic=False` halves Sella's own time and changes final energies by at most 0.07 meV. geomeTRIC needed 1.5 to 2 times as many calls as Sella and more time per step.
- Crystals: with ASE's default `exp_cell_factor` (the number of atoms), a relaxation that stops at fmax 0.01 leaves about 150 MPa of stress, and the benzene volume varied from 461 to 490 Å³ between optimizers. With `exp_cell_factor=1` the residual stress is about 2 MPa or less.
- `maxstep`: with `exp_cell_factor=1`, LBFGS's step limit also bounds the cell strain per step. With the default 0.2, the benzene crystal (`structures/benzene_cod7238223.cif`) collapsed in 1 of 4 runs of the same command into a denser minimum (409 Å³, 0.11 eV per molecule higher), because results vary slightly between runs (the kernels' atomic adds). With `maxstep=0.05`, all 16 runs of `uma-mlx relax structures/benzene_cod7238223.cif --task omc` reached 461 Å³, and pentacene converged in 46 steps every time.
- BFGS and BFGS with `FixSymmetry` needed about as many steps as LBFGS. FIRE needed about 1000 steps and stopped at a different minimum for pentacene. PreconLBFGS with this filter used more than 50 GB of memory while building its preconditioner.
- Slabs (partly periodic): LBFGS moves only the atoms, because the cell may be singular.

## Edge padding

`mx.compile` retraces whenever the edge count changes (about 15 ms at 7k edges). The calculator pads to a multiple of 32, keeps the padded size while the waste stays under about 5 %, and otherwise takes about 1 % headroom (`src/uma_mlx/padding.py`). In replayed crystal relaxations this was as fast as the earlier 128-edge grid with 5 to 10 % headroom (three to four times the retraces, a third of the waste); single geometries and MD gain the 5 % that grid wasted. MLX reuses a cached buffer only for a request within two pages (32 KB) of its size and frees its cache only past 95 % of the recommended working set, so the calculator calls `mx.clear_cache()` when the size changes. In relaxations this cut peak Metal memory from 19 to 5.7 GB.

## Measured and kept

| Choice | Measurement |
|---|---|
| MLX instead of fairchem on PyTorch MPS | MPS has no float64, which fairchem uses for its sums. Patched, it took 3.35 s and 20 GB for Cu with 864 atoms; the first MLX version took 1.74 s, the current one 0.79 s and 8 GB |
| Fused Metal kernels with custom VJPs | One layer went from 14.8 ms to 7.1 ms (the GEMMs alone: 3.8 ms). Fusing the gate and the edge degree embedding and storing the Wigner matrices as their 35 nonzero entries cut an unpadded force call on the pentacene crystal (6.8k edges) from 71 to 60 ms |
| Converted weights, experts mixed on the GPU | Importing torch and fairchem and loading the model took about 7 s; without them the first result arrives about 0.8 s after start. Mixing takes 25 to 75 ms against 100 to 160 ms for fairchem's merge, for about 1.2 GB more GPU memory |

## Measured and rejected

All computation stays in fp32. Numbers are for atorvastatin (76 atoms) unless noted. Check this list before proposing one of these again.

| Idea | Result |
|---|---|
| fp16 or bf16 for the edge computations | 15 to 27 % faster, but force errors of 2 to 4 meV/Å with fp16 and 19 to 27 meV/Å with bf16, too large for relaxations to fmax 0.01 eV/Å |
| complex64 GEMMs (Karatsuba) for the SO(2) convolutions | At the real shapes, 10 to 25 % slower forward and 15 to 25 % slower backward |
| Split the first radial MLP layer into a distance term and per-element tables | No difference beyond measurement noise, because the final 128 to 1536 GEMM dominates |
| One batched GEMM for the radial MLPs of all four layers | At most 3 % per call |
| One-hot matrix products instead of gather and scatter | Not faster, because the scatter is not the bottleneck |
| `driver="evd"` for Sella's `eigh` | The eigensolver is 1.4 to 1.6 times faster, but a whole relaxation only 5 to 7 %, and it requires patching a private Sella function |
| Reuse the Hessian from a similar conformer | Saves about two force calls and can change the relaxation path |
| Edge chunks with `mx.checkpoint` | Peak memory drops by only about 20 %, because MLX evaluates the whole graph at once |
| Cache a merged model per composition | Mixing experts on the GPU already makes switching cheap |
| JAX persistent compilation cache, to start the CLI faster | No change, because most of the time goes to importing JAX |
| Split the `gather_rotate` VJP so that only `dx` is zero-filled | One kernel: 1.00 ms; split: 1.22 ms (pentacene crystal, 7k edges), because the second kernel recomputes the rotation |
| `edge_degree` as `rotate_scatter(rad, 0, 0, wie)`, with no kernel of its own | 0.47 to 0.75 ms against 0.38 to 0.45 ms for the dedicated kernel (2.7k to 6.8k edges) |
