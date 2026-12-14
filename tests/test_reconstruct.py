import csv

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from neural_geometry.reconstruct import (
    build_model,
    load_eval_sets,
    load_model,
    main,
    reconstruct_sets,
)
from neural_geometry.tune import CONFIG_DIR

# tiny decoder and few points, so it runs on the cpu of the ci
SMALL = [
    "model.hidden=8",
    "model.layers=1",
    "data.n_heldout=3",
    "data.n_points_val=200",
    "eval_resolution=32",
    "reconstruct.steps=5",
    "reconstruct.points_per_step=64",
    "reconstruct.compile=false",
]


def small_model():
    with initialize_config_dir(CONFIG_DIR, version_base="1.3"):
        cfg = compose("train", overrides=SMALL)
    torch.manual_seed(0)
    model = build_model(cfg.model)
    # random output weights, the zero init would make every prediction 0
    torch.nn.init.normal_(model.decoder[-1].weight, std=0.1)
    return cfg, model


def test_reconstruct_from_a_saved_decoder(tmp_path):
    # a decoder folder as train.py writes it
    cfg, model = small_model()
    torch.save(model.state_dict(), tmp_path / "model.pt")
    OmegaConf.save(cfg, tmp_path / "config.yaml", resolve=True)

    main(["--decoder", str(tmp_path), "--eval-on", "heldout", "--eval-n-ctrl", "4", "6"])

    for n in (4, 6):
        codes = torch.load(tmp_path / f"codes_heldout_n{n}.pt")
        assert codes.shape == (3, n, n, 4)
        with open(tmp_path / f"metrics_heldout_n{n}.csv") as f:
            rows = list(csv.DictReader(f))
        assert [r["shape"] for r in rows] == ["scene-0", "scene-1", "scene-2"]
        assert all(float(r["chamfer"]) >= 0 for r in rows)
    # a second call must not replace the results silently
    with pytest.raises(SystemExit):
        main(["--decoder", str(tmp_path), "--eval-on", "heldout", "--eval-n-ctrl", "4"])
    loaded = load_model(tmp_path)
    assert all(
        torch.equal(a, b) for a, b in zip(model.parameters(), loaded.parameters(), strict=True)
    )


def test_reconstruction_keeps_the_decoder_fixed():
    cfg, model = small_model()
    before = [p.clone() for p in model.parameters()]
    sets = load_eval_sets(cfg, ["heldout"], "cpu")
    reconstruct_sets(model, cfg, sets, [4])
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
