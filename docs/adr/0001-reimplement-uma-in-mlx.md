# Reimplement UMA in MLX instead of running fairchem on PyTorch MPS

To run UMA fast on Apple Silicon, we rewrote the model in MLX rather than running fairchem unchanged on PyTorch's MPS backend.

## Considered options

Running fairchem on MPS needs no port, but it does not run as is. fairchem sums its outputs in float64, and MPS has no float64. With that part patched, it ran slower and used more memory than the MLX version (Cu, 864 atoms, 3.35 s and 20 GB).

The first MLX rewrite took 1.74 s for the same system. With the fused Metal kernels of [0003](0003-fused-metal-edge-kernels.md) it takes 0.79 s and 8 GB. For molecules, one force call is 10 to 14 times faster than the official implementation on the CPU.

## Consequences

We follow fairchem changes ourselves, starting from commit `1d408a1`. Correctness therefore rests on agreement with the official implementation, which `tests/test_vs_official.py` checks with tolerances of 2e-5 eV for energies, 1e-4 eV/Å for forces and 1e-6 eV/Å³ for stress.
