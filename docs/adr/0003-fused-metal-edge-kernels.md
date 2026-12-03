# Fused Metal kernels for the edge pass, with block-sparse Wigner matrices and custom VJPs

Metal kernels do the non-GEMM work of each edge pass, and we wrote their backward passes by hand. `gather_rotate` gathers node features, applies the Wigner rotation and multiplies by the radial weights. `so2_gate` applies the gate between the two SO(2) convolutions. `rotate_scatter` rotates back and adds the messages to the atoms. `edge_degree` is `rotate_scatter` restricted to the m = 0 rows, for the edge degree embedding.

In plain MLX, the slicing, concatenation and small 9×9 batched matmuls with their VJPs took about three times as long as the GEMMs in each layer. The two kernels cut one layer from 14.8 ms to 7.1 ms, close to the 3.8 ms that the GEMMs alone need. The Wigner matrix is a permutation of 1×1, 3×3 and 5×5 blocks, so it is stored as its 35 nonzero entries `[E, 35]`, and the inverse rotation reuses them (it is the transpose). Kernels whose outputs are fully written skip MLX's zero fill (`init_value`). Fusing the gate and the edge degree embedding, plus the compact Wigner storage, cut an unpadded force call on a pentacene crystal (6.8k edges) from 71 to 60 ms.

## Consequences

The scatter uses atomic adds, and their order changes from run to run. The same input therefore gives results that differ within fp32 rounding, and runs are not bitwise reproducible. In relaxations with competing paths, this difference can change where the optimizer ends up ([0005](0005-relaxation-defaults.md)).

The backward kernels have no derivatives of their own ([0002](0002-scope-uma-s-single-system-first-derivatives.md)).

Kernel launch shapes depend on the edge count, so `mx.compile` retraces whenever it changes, and `shapeless` compilation cannot be used. The calculator pads the edge count to a multiple of 32 and keeps the padded size while the waste stays under about 5 %. Past that, it picks a new size with about 1 % headroom. A retrace costs about 15 ms at 7k edges. In replayed crystal relaxations this setting was as fast as the earlier 128-edge grid with 5 to 10 % (three to four times the retraces, a third of the waste). Single geometries and MD gain the 5 % that the earlier grid wasted. MLX reuses a cached buffer only for a request within two pages (32 KB) of its size, and frees the cache only when it passes `gc_limit` (95 % of the maximum recommended working set). Each new size would therefore leave the previous size's intermediates in the cache, so the calculator calls `mx.clear_cache()` when it changes the size and keeps one size's worth cached.
