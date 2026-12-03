"""Official fairchem reference (dev dependency) for tests/ and bench/: the checkpoint the MLX
weights were converted from, with the random Wigner gamma set to 0 as in the MLX port."""

import functools

import fairchem.core.models.uma.escn_md as M
import torch
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

from uma_mlx.convert import read_meta

MODEL = "uma-s-1p2p1"
_orig = M.axis_angle_wigner_hybrid
M.axis_angle_wigner_hybrid = lambda v, lmax, **kw: _orig(  # ty: ignore[invalid-assignment]
    v, lmax, gamma=torch.zeros(v.shape[0], dtype=v.dtype), **kw
)


@functools.cache
def _predict_unit(model):
    return pretrained_mlip.get_predict_unit(
        read_meta(model)["source"],
        device="cpu",
        inference_settings=InferenceSettings(merge_mole=True, compile=False),
    )


def official(task, model=MODEL):
    return FAIRChemCalculator(_predict_unit(model), task_name=task)
