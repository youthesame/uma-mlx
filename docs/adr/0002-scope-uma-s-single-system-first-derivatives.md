# Support only UMA-S, one system at a time, up to first derivatives

The kernels and gates assume lmax = mmax = 2, which is UMA-S. The calculator evaluates one system per call and has no batching. It computes energy, forces and stress, and no Hessian. We traded generality for speed because the intended use, relaxations and MD of molecules and crystals on a Mac, fits inside these limits.

## Consequences

UMA-M (lmax 4, 10 layers) would need its own kernels. Its intermediate tensors are about 3.4 times larger, so a 64 GB Mac would likely top out at a few hundred atoms. This estimate is untested. `uma-mlx setup` rejects checkpoints with lmax or mmax other than 2.

The backward kernels of [0003](0003-fused-metal-edge-kernels.md) cannot be differentiated again, so autodiff Hessians and vibrational analysis are not available. If they become necessary, use finite differences or add second-order rules to the kernels.
