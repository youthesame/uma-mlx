# Convert the checkpoint once and use neither torch nor fairchem at run time

`uma-mlx setup` is the only step that uses fairchem. It writes `~/.cache/uma-mlx/<model>.safetensors` with all weights, keeping the 64 MOLE experts and the per-dataset head experts unmixed, plus the normalizers and element reference energies of each task. At run time, MLX computes the expert coefficients from composition, charge, spin and task. It runs the mean composition embedding and the charge, spin and dataset embedding through the routing MLP, then adds 0.005 to the softmax, as fairchem does. The calculator then mixes the expert weights on the GPU.

Importing torch and fairchem and loading the model took about 7 s, while one force call takes 0.1 s. Without them, the first result arrives about 0.8 s after start, and the run-time dependencies are mlx, ase, numpy and sella.

## Considered options

Before this decision, fairchem merged the experts for each composition and we exported the merged weights. Switching to a new composition took 100 to 160 ms. Mixing on the GPU takes 25 to 75 ms and needs no torch, at the cost of about 1.2 GB more GPU memory.

## Constraints

The UMA weights are under the FAIR Chemistry License, not MIT. We therefore do not distribute converted weights, and each user runs `setup` locally. UMA-S-1.2 averages its composition embedding with an extra zero row, a fairchem bug. The `comp_include_self` flag reproduces it so that results match the official implementation.
