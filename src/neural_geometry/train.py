"""Train the decoder on primitive scenes, then reconstruct the sets in eval_on.

uv run python -m neural_geometry.train                 # baseline
uv run python -m neural_geometry.train model=quantum   # quantum decoder
uv run python -m neural_geometry.train model=spline    # B-spline reference, nothing to train

The run folder (model.pt, config.yaml) is a decoder for reconstruct.py.
"""

import logging
from collections.abc import Callable
from pathlib import Path

import hydra
import mlflow
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from neural_geometry.fit import fit
from neural_geometry.reconstruct import (
    build_model,
    load_eval_sets,
    log_every,
    reconstruct_sets,
    to_tensors,
)
from neural_geometry.shapes import primitive_scenes

log = logging.getLogger(__name__)


def flat_params(cfg: DictConfig) -> dict:
    params = {}
    for key, value in OmegaConf.to_container(cfg, resolve=True).items():
        if isinstance(value, dict):
            params.update({f"{key}.{k}": v for k, v in value.items()})
        else:
            params[key] = value
    return params


def run(cfg: DictConfig, out_dir: Path, report: Callable[[int, float], None] | None = None):
    """Train and evaluate. Returns the objective on mpeg7_val (None without mpeg7_val).

    report(step, objective) is called after every validation during training (pruning).
    """
    # every tiling and every n_ctrl is its own graph, the default limit of 8 is too low
    torch._dynamo.config.recompile_limit = 64
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.model).to(device)
    eval_n_ctrl = cfg.eval_n_ctrl or [cfg.model.n_ctrl]
    # with model.pt this is all reconstruct.py needs
    OmegaConf.save(cfg, out_dir / "config.yaml", resolve=True)
    sets = load_eval_sets(cfg, cfg.eval_on, device)

    mlflow.set_experiment(cfg.experiment)
    with mlflow.start_run(run_name=cfg.model.name):
        mlflow.log_params(flat_params(cfg))
        mlflow.log_param("budget", cfg.model.n_ctrl**2 * cfg.model.code_length)
        mlflow.log_param("decoder_params", sum(p.numel() for p in model.parameters()))

        steps = 0
        # spline has nothing to train, the adaptive model without decoder still has its offset
        if any(True for _ in model.parameters()):
            steps = cfg.train.steps
            log_train = log_every("train", steps)

            def on_train_step(step: int, loss: torch.Tensor) -> None:
                log_train(step, loss)
                # every validation is a full reconstruction, so not too often
                done = step + 1
                regular = cfg.eval_every and done % cfg.eval_every == 0
                if (regular or done in cfg.get("eval_at", [])) and done < steps:
                    value = reconstruct_sets(model, cfg, sets, eval_n_ctrl, done)
                    if report is not None and value is not None:
                        report(done, value)

            scenes = primitive_scenes(cfg.data.n_train, cfg.data.train_seed)
            points, sdf = to_tensors(scenes, cfg.data.n_points, cfg.data.train_seed, device)
            train_codes = fit(
                model,
                points,
                sdf,
                **cfg.train,
                **cfg.loss,
                seed=cfg.seed,
                on_step=on_train_step,
            )
            torch.save(model.state_dict(), out_dir / "model.pt")
            # one tensor per tiling with train.tilings
            if isinstance(train_codes, list):
                train_codes = [c.cpu() for c in train_codes]
            torch.save(train_codes, out_dir / "codes_train.pt")
            mlflow.log_artifact(str(out_dir / "model.pt"))
            mlflow.log_artifact(str(out_dir / "codes_train.pt"))

        log.info("reconstructing " + ", ".join(sets) + f" at n_ctrl {list(eval_n_ctrl)}")
        return reconstruct_sets(model, cfg, sets, eval_n_ctrl, steps, out_dir)


@hydra.main(config_path="../../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
