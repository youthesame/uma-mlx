# Fused Metal kernels for the edge pass, with block-sparse Wigner matrices and custom VJPs

Two Metal kernels do the non-GEMM work of each edge pass, and we wrote their backward passes by hand. `gather_rotate` gathers node features, applies the Wigner rotation and multiplies by the radial weights. `rotate_scatter` rotates back and adds the messages to the atoms.

In plain MLX, the slicing, concatenation and small 9×9 batched matmuls with their VJPs took about three times as long as the GEMMs in each layer. The two kernels cut one layer from 14.8 ms to 7.1 ms, close to the 3.8 ms that the GEMMs alone need. The Wigner matrix is a permutation of 1×1, 3×3 and 5×5 blocks, so the kernels read only its 35 nonzero entries out of 81.

## Consequences

The scatter uses atomic adds, and their order changes from run to run. The same input therefore gives results that differ within fp32 rounding, and runs are not bitwise reproducible. In relaxations with competing paths, this difference can change where the optimizer ends up ([0005](0005-relaxation-defaults.md)).

The backward kernels have no derivatives of their own ([0002](0002-scope-uma-s-single-system-first-derivatives.md)).

Kernel launch shapes depend on the edge count, so `mx.compile` retraces whenever it changes, and `shapeless` compilation cannot be used. The calculator pads the edge count and keeps the padded size while the waste stays under about 10 %. Past that, it picks a new size with about 5 % headroom.
