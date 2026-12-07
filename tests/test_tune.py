import pytest
from hydra import compose, initialize_config_dir
from optuna.trial import FixedTrial

from neural_geometry.tune import CONFIG_DIR, FIXED, RUN, suggest

PARAMS = {
    "lr_decoder": 1e-3,
    "lr_codes": 1e-2,
    "lr_decay_at": 0.7,
    "lr_reconstruct": 2e-2,
    "beta": 1e-4,
    "delta": 0.1,
    "hidden": 64,
    "layers": 3,
    "min_det": 0.2,
    "blocks": 4,
}


@pytest.mark.parametrize("model", ["baseline", "adaptive", "adaptive_explicit", "quantum"])
def test_search_space_fits_the_configs(model):
    # a typo in a key would only show up on the cluster
    overrides = [f"model={model}", *FIXED, *suggest(FixedTrial(PARAMS), model), *RUN]
    with initialize_config_dir(CONFIG_DIR, version_base="1.3"):
        cfg = compose("train", overrides=overrides)
    if model == "quantum":
        assert cfg.model.blocks == 4
        assert cfg.model.n_qubits == 6
        assert not cfg.train.compile
        assert cfg.train.lr_decoder == PARAMS["lr_decoder"]
    else:
        assert cfg.model.hidden == 64
    assert cfg.model.local == "hat"
    assert cfg.model.get("explicit_shift", False) == (model == "adaptive_explicit")
    assert cfg.loss.reg == "mean"
