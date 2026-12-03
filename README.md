# uma-mlx

English | [日本語](README_JA.md)

uma-mlx runs Meta's UMA machine-learning potential on the Apple Silicon GPU through MLX. We tested it with `uma-s-1p2p1`. Relaxing a molecule or a crystal takes about a tenth of the time the official fairchem implementation needs on the CPU. Energies and forces match the official implementation to within 3e-6 eV and 1e-5 eV/Å, as the [validation](#validation) section shows.

## First-time setup

```bash
git clone https://github.com/facebookresearch/fairchem third_party/fairchem
git -C third_party/fairchem checkout 1d408a1
uv sync
uv run uma-mlx setup
```

`setup` converts the fairchem checkpoint for MLX and saves it in `~/.cache/uma-mlx/`. The file is about 1.2 GB and the conversion takes about 10 seconds. This is the only step that uses fairchem. Later runs need neither torch nor fairchem. If you are offline or not logged in to Hugging Face, pass the path of a local `.pt` file, for example `uv run uma-mlx setup path/to/uma-s-1p2p1.pt`.

To run `uma-mlx` from any directory, install it as a tool.

```bash
uv tool install --editable .
```

## Relaxing structures from the command line

```bash
uma-mlx relax aspirin.xyz                   # a molecule, writes aspirin_relaxed.xyz
uma-mlx relax conformers/*.xyz -o relaxed/  # many files, the model loads once
uma-mlx relax benzene.cif --task omc        # a molecular crystal, cell included
uma-mlx relax radical.xyz --spin 2 -v       # a doublet, printing every step
uma-mlx info                                # the model and its tasks
uma-mlx relax --help                        # all options
```

Any format that ASE reads works as input, such as xyz, extxyz, cif and POSCAR.

For molecules, uma-mlx uses Sella in internal coordinates. For crystals it uses LBFGS and relaxes the cell as well. Use `--fix-cell` to move only the atoms, and `--symmetry` to keep the space group.

Periodic input needs `--task`. Use `omc` for molecular crystals and `omat` for inorganic materials. Molecules default to `omol`.

Set the charge and spin multiplicity with `--charge` and `--spin`. Without them, uma-mlx uses the values stored in an extxyz file, or 0 and 1.

Results go to stdout, one line per structure, or one JSON object per line with `--json`. Progress messages go to stderr. The exit status is 0 on success, 1 on an error, 2 on invalid usage and 3 when a structure did not converge.

## Using it from Python

```python
from uma_mlx import UMACalculator, relax

atoms.info.update(charge=0, spin=1)
atoms.calc = UMACalculator("uma-s-1p2p1", task_name="omol")
relax(atoms)  # same settings as the CLI
```

For molecular dynamics and other workflows, use the calculator with ASE as usual. Reuse one calculator within a process. Its compiled functions are kept, so later calls are faster.

## Validation

We compared uma-mlx with the official fairchem implementation, run in fp32 on the CPU. fairchem picks a random rotation angle about each edge on every call, which moves its own results by about 1e-6 eV between calls. For the comparison we fix that angle to 0 in both implementations. `uv run pytest` repeats the single-point comparisons below (`tests/test_vs_official.py`).

Single-point energy and forces:

| System | Task | Atoms | Charge, spin | \|ΔE\| (eV) | max \|ΔF\| (eV/Å) |
|---|---|---|---|---|---|
| H₂O, distorted | omol | 3 | 0, 1 | 2.1e-7 | 1.9e-6 |
| OH⁻ | omol | 2 | −1, 1 | 6.4e-7 | 8.6e-8 |
| CH₃, doublet | omol | 4 | 0, 2 | 6.6e-7 | 6.0e-6 |
| O₂, triplet | omol | 2 | 0, 3 | 0 | 6.2e-7 |
| Na⁺, isolated atom | omol | 1 | 1, 1 | 1.6e-6 | 0 |
| H₂O with a Ne atom 20 Å away | omol | 4 | 0, 1 | 2.9e-7 | 1.3e-6 |
| Aspirin | omol | 21 | 0, 1 | 1.8e-6 | 3.1e-6 |
| (H₂O)₃₀ | omol | 90 | 0, 1 | 2.1e-7 | 8.6e-6 |
| CO₂ crystal, distorted | omc | 12 | 0, 0 | 1.5e-6 | 2.9e-6 |
| Cu(111) slab, periodic in two directions | omat | 36 | 0, 0 | 2.7e-6 | 3.6e-6 |

For the CO₂ crystal the stress differs by at most 5.9e-8 eV/Å³, also after shearing the cell.

Relaxations and MD:

- With the same optimizer, uma-mlx and the official implementation reach the same structures. For aspirin, ibuprofen and atorvastatin with BFGS, LBFGS, FIRE and Sella, the RMSD between the final structures is at most 0.003 Å and the final energies differ by at most 0.8 meV.
- Relaxing the benzene and pentacene crystals with the cell gives the same volumes as the official implementation to within 0.2 Å³. The relaxed benzene cell, 461 Å³, agrees with the 4 K experimental value of about 462 Å³.
- In 1 ps of NVE MD of (H₂O)₃₀ with a 0.5 fs step, the total energy does not drift and fluctuates by 7 to 16 meV. At the last frame, energies differ from the official implementation by 3.2e-6 eV and forces by at most 3.8e-6 eV/Å.

## Speed

We measured on an M4 Pro with 64 GB of memory. Both columns use the same optimizer and fmax 0.01 eV/Å.

| Structure | Optimizer | Official, CPU | uma-mlx |
|---|---|---|---|
| Aspirin, 21 atoms | Sella | 1.49 s | 0.17 s |
| Ibuprofen, 33 atoms | Sella | 2.87 s | 0.33 s |
| Atorvastatin, 76 atoms | Sella | 4.36 s | 0.60 s |
| Aspirin | BFGS | 7.34 s | 0.58 s |
| Benzene crystal, 48 atoms, with the cell | LBFGS | 37.7 s | about 3 s |
| Pentacene crystal, 72 atoms, with the cell | LBFGS | 38.9 s | about 4 s |

One force call is 10 to 14 times faster. With Sella the overall gain is smaller, because Sella's own CPU work is the same for both. MD of (H₂O)₃₀ runs at 31 ms per step, 1.4 ns per day with a 0.5 fs step. `bench/opt_versus.py`, `bench/cryst_opt.py` and `bench/md_nve.py` reproduce these numbers.

## Development

| Path | Contents |
|---|---|
| `src/uma_mlx/model.py` | the model |
| `src/uma_mlx/kernels.py` | Metal kernels |
| `src/uma_mlx/calculator.py` | ASE calculator |
| `src/uma_mlx/relax.py` | relaxation settings |
| `src/uma_mlx/padding.py` | padded edge counts |
| `src/uma_mlx/convert.py` | checkpoint conversion |
| `src/uma_mlx/cli.py` | command line |
| `tests/test_vs_official.py` | agreement with the official implementation |
| `tests/test_kernels.py` | Metal kernels and their VJPs against dense MLX references |
| `bench/` | benchmarks; `official.py` builds the official calculator for comparison |
| [bench/README.md](bench/README.md) | the measurements behind the defaults, and the speedups that were tried and rejected |
| `verify/` | CrossHair contracts of the edge padding, Lean 4 proofs of the kernels' index tables |
| `third_party/` | the fairchem clone, not tracked by git |

- `uv run pytest` runs every test in about 20 seconds (skipping the Lean check unless `lean` is on PATH). It needs the Apple Silicon GPU and the converted model (`uma-mlx setup`).
- `uv run pytest -m "not official"` runs the checkpoint-free tests (including the Metal kernel VJPs) in a few seconds; pre-commit runs them with ty and ruff on every commit.
- `uv run crosshair check --analysis_kind=asserts verify/crosshair_padding.py` proves the contracts of the edge padding for all nonnegative integers.
- `nix shell . -c uv run pytest tests/test_lean_tables.py` checks the Lean 4 proofs in `verify/lean/` and that the tables in `kernels.py` equal the proved ones. `flake.nix` pins Lean.

## License

MIT. Parts of the model are ported from fairchem, also MIT; see [LICENSE](LICENSE).

The UMA weights are not part of this repository. They are under the FAIR Chemistry License, and you need to request access to [facebook/UMA](https://huggingface.co/facebook/UMA) on Hugging Face before `uma-mlx setup` can download them.
