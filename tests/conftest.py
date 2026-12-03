import json

import pytest

# small, so that the neighbour lists of the checkpoint-free tests stay cheap
CUTOFF = 3.0
CFG = {"C": 128, "lmax": 2, "num_layers": 4, "charge_ch": [0, 0], "spin_ch": [0, 0]}
META = {
    "model_id": "fake",
    "cutoff": CUTOFF,
    "source": "",
    "comp_include_self": False,
    "tasks": {"omat": {"rmsd": 1.0, "mean": 0.0, "elem": [0.0] * 100, "expert": 0}},
}


@pytest.fixture(scope="session")
def fake_model(tmp_path_factory):
    """fake_model(**cfg) -> a converted-model file with metadata and no weights: enough for
    UMACalculator.__init__, not for a force call."""

    def make(**cfg):
        meta = dict(META, cfg=dict(CFG, **cfg))
        header = json.dumps({"__metadata__": {"uma_mlx": json.dumps(meta)}}).encode()
        path = tmp_path_factory.mktemp("model") / "fake.safetensors"
        path.write_bytes(len(header).to_bytes(8, "little") + header)
        return path

    return make
