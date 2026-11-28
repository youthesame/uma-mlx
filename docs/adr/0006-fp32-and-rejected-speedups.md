# Stay in fp32, and the speedups we measured and rejected

All computation stays in fp32. We measured each speedup below and rejected it. Check this list before proposing one of them again. Numbers are from an M4 Pro, for atorvastatin (76 atoms) unless noted.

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
| Cache a merged model per composition | Mixing experts on the GPU ([0004](0004-convert-once-no-torch-at-runtime.md)) already makes switching cheap |
| JAX persistent compilation cache, to start the CLI faster | No change, because most of the time goes to importing JAX |
| Split the `gather_rotate` VJP so that only `dx` is zero-filled | One kernel: 1.00 ms; split: 1.22 ms (pentacene crystal, 7k edges), because the second kernel recomputes the rotation |
| `edge_degree` as `rotate_scatter(rad, 0, 0, wie)`, with no kernel of its own | 0.47 to 0.75 ms against 0.38 to 0.45 ms for the dedicated kernel (2.7k to 6.8k edges) |
