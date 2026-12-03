"""fairchem UMA checkpoint -> one safetensors file (all weights, unmerged experts, metadata).

Needs fairchem + torch, once per checkpoint; everything else in uma_mlx runs on MLX alone.
"""

import json
import os
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import numpy as np

CACHE = Path(os.environ.get("UMA_MLX_CACHE", Path.home() / ".cache" / "uma-mlx"))


def weights_path(model):
    """A .safetensors path as is, otherwise the converted file for a model name."""
    return (
        Path(model)
        if str(model).endswith(".safetensors")
        else CACHE / f"{model}.safetensors"
    )


def check_cfg(cfg):
    """The Metal kernels hard-code lmax = 2 (35 Wigner entries), run one threadgroup of C or 2 C
    threads (at most 1024) per edge, reduce over whole 32-wide simdgroups and need a thread for
    each of the 35 Wigner-gradient entries."""
    if cfg["lmax"] != 2 or not 35 <= cfg["C"] <= 512 or cfg["C"] % 32:
        raise ValueError(
            f"lmax={cfg['lmax']}, C={cfg['C']}: the kernels need lmax = 2 and C a multiple of "
            "32 in [64, 512] (UMA-S)"
        )


def convert(model="uma-s-1p2p1", out=None):
    """model: a fairchem checkpoint (.pt) or a fairchem model name (downloaded by fairchem)."""
    from fairchem.core.calculate.pretrained_mlip import (
        pretrained_checkpoint_path_from_name,
    )
    from fairchem.core.units.mlip_unit.utils import load_inference_model

    ckpt = (
        model if Path(model).is_file() else pretrained_checkpoint_path_from_name(model)
    )
    hydra, ck = cast(
        Any,
        load_inference_model(
            str(ckpt),
            use_ema=True,
            overrides={
                "backbone": {
                    "otf_graph": False,
                    "always_use_pbc": False,
                    "activation_checkpointing": False,
                }
            },
        ),
    )
    hydra = hydra.module.eval()
    # normalizers + element references, as fairchem's predictor
    hydra.setup_tasks(ck.tasks_config)
    bb, wrap = hydra.backbone, hydra.output_heads["energyandforcehead"]
    cfg = {
        "C": bb.sphere_channels,
        "lmax": bb.lmax,
        "num_layers": bb.num_layers,
        "charge_ch": (bb.charge_channel_start, bb.charge_channel_end),
        "spin_ch": (bb.spin_channel_start, bb.spin_channel_end),
    }
    if bb.mmax != 2:
        raise ValueError(
            f"{model}: mmax={bb.mmax}; only UMA-S (lmax = mmax = 2) is ported"
        )
    check_cfg(cfg)
    S = {}
    for prefix, mod in (("bb.", bb), ("head.", wrap.head)):
        for k, v in list(mod.named_parameters()) + list(mod.named_buffers()):
            a = v.detach().cpu().numpy()
            S[prefix + k] = mx.array(a.astype(np.float32) if a.dtype.kind == "f" else a)
    tasks = {}
    for name, t in hydra.tasks.items():
        if name.endswith("_energy"):
            d = name[: -len("_energy")]
            tasks[d] = {
                "rmsd": t.normalizer.rmsd.item(),
                "mean": t.normalizer.mean.item(),
                "elem": t.element_references.element_references.double().tolist(),
                "expert": wrap.dataset_name_to_exp[d],
            }
    meta = {
        "model_id": bb.model_id,
        "cutoff": bb.cutoff,
        "tasks": tasks,
        "source": str(ckpt),
        "comp_include_self": bb.model_id == "UMA-S-1.2",  # see model.mole_coefficients
        "cfg": cfg,
    }
    out = Path(out) if out else weights_path(Path(str(model)).stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out), S, metadata={"uma_mlx": json.dumps(meta)})
    return out


def read_meta(model):
    """Metadata of a converted file without loading the weights (safetensors header)."""
    with open(weights_path(model), "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(json.loads(f.read(n))["__metadata__"]["uma_mlx"])
