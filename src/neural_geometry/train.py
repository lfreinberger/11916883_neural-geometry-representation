"""Train the decoder on primitive scenes, then reconstruct held-out scenes and MPEG-7 val.

uv run python -m neural_geometry.train                 # baseline
uv run python -m neural_geometry.train model=quantum   # quantum decoder
uv run python -m neural_geometry.train model=spline    # B-spline reference, nothing to train
"""

import csv
import logging
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from shapely.geometry.base import BaseGeometry

from neural_geometry import mpeg7
from neural_geometry.adaptive import AdaptiveLatentSDF
from neural_geometry.evaluate import evaluate, predict_grid, sdf_grid, summarize
from neural_geometry.fit import clamped_l1, fit
from neural_geometry.model import LOCAL_FEATURES, LatentSDF, mlp
from neural_geometry.quantum import QNN
from neural_geometry.shapes import primitive_scenes, sample_dataset

log = logging.getLogger(__name__)


def build_model(cfg: DictConfig) -> LatentSDF:
    decoder = None
    local = cfg.get("local", "hat")
    n_inputs = cfg.code_length + LOCAL_FEATURES[local]
    # the 2 own lattice channels of the adaptive model don't go to the decoder
    if cfg.get("own_lattice", False):
        n_inputs -= 2
    if cfg.decoder == "mlp":
        decoder = mlp(
            n_inputs, cfg.hidden, cfg.layers, cfg.activation, cfg.get("layer_norm", False)
        )
    elif cfg.decoder == "qnn":
        decoder = QNN(n_inputs, cfg.n_qubits, cfg.blocks)
    if cfg.get("lattice", "fixed") == "adaptive":
        return AdaptiveLatentSDF(
            cfg.n_ctrl,
            cfg.code_length,
            decoder,
            local,
            cfg.fold_weight,
            cfg.min_det,
            cfg.get("own_lattice", False),
            cfg.get("offset", True),
        )
    return LatentSDF(cfg.n_ctrl, cfg.degree, cfg.code_length, decoder, local)


def to_tensors(
    shapes: list[BaseGeometry], n_points: int, seed: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    points, sdf = sample_dataset(shapes, n_points, seed)
    return torch.from_numpy(points).to(device), torch.from_numpy(sdf).to(device)


def flat_params(cfg: DictConfig) -> dict:
    params = {}
    for key, value in OmegaConf.to_container(cfg, resolve=True).items():
        if isinstance(value, dict):
            params.update({f"{key}.{k}": v for k, v in value.items()})
        else:
            params[key] = value
    return params


def log_every(name: str, total: int, every: int = 100):
    def on_step(step: int, loss: torch.Tensor) -> None:
        if step % every == 0:
            mlflow.log_metric(f"{name}_loss", loss.item(), step=step)
        if step % (10 * every) == 0 or step == total - 1:
            log.info(f"{name} {step + 1}/{total}  loss {loss.item():.2e}")

    return on_step


def reconstruct(
    model: LatentSDF,
    points: torch.Tensor,
    sdf: torch.Tensor,
    cfg: DictConfig,
    on_step=None,
) -> tuple[torch.Tensor, float]:
    codes = fit(
        model,
        points,
        sdf,
        **cfg.reconstruct,
        **cfg.loss,
        seed=cfg.seed,
        on_step=on_step,
    )
    with torch.no_grad():
        error = clamped_l1(model(codes, points), sdf, cfg.loss.delta)
    return codes, error.item()


def validate(
    model: LatentSDF,
    points: torch.Tensor,
    sdf: torch.Tensor,
    true: np.ndarray,
    cfg: DictConfig,
    name: str,
    step: int,
    on_step=None,
) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    """Reconstruct, compute the shape metrics and log them."""
    codes, l1 = reconstruct(model, points, sdf, cfg, on_step)
    per_shape = evaluate(predict_grid(model, codes, cfg.eval_resolution), true)
    summary = {"l1": l1, **summarize(per_shape)}
    mlflow.log_metrics({f"{name}_{k}": v for k, v in summary.items()}, step=step)
    log.info(f"{name}  " + "  ".join(f"{k} {v:.3g}" for k, v in summary.items()))
    return codes, per_shape


def save_per_shape(path: Path, names: list[str], per_shape: dict[str, np.ndarray]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["shape", *per_shape])
        writer.writerows(zip(names, *per_shape.values(), strict=True))


@hydra.main(config_path="../../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.model).to(device)
    out_dir = Path(HydraConfig.get().runtime.output_dir)

    mpeg7_dir = Path(cfg.data.mpeg7_dir)
    val_names = mpeg7.split(mpeg7.shape_names(mpeg7_dir))["val"]
    targets = {
        # held-out scenes come from the training distribution (overfitting check)
        "heldout": primitive_scenes(cfg.data.n_heldout, cfg.data.heldout_seed),
        "mpeg7_val": [mpeg7.load_shape(mpeg7_dir / name) for name in val_names],
    }
    shape_names = {
        "heldout": [f"scene-{i}" for i in range(cfg.data.n_heldout)],
        "mpeg7_val": val_names,
    }
    val_data = {
        name: to_tensors(shapes, cfg.data.n_points_val, cfg.data.heldout_seed, device)
        for name, shapes in targets.items()
    }
    # exact sdf on the eval grid (only once)
    log.info("computing true sdf grids")
    true_grids = {name: sdf_grid(shapes, cfg.eval_resolution) for name, shapes in targets.items()}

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
                    for name, (points, sdf) in val_data.items():
                        validate(model, points, sdf, true_grids[name], cfg, name, step + 1)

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

        for name, (points, sdf) in val_data.items():
            log.info(f"reconstructing {name} ({len(points)} shapes)")
            codes, per_shape = validate(
                model,
                points,
                sdf,
                true_grids[name],
                cfg,
                name,
                steps,
                on_step=log_every(name, cfg.reconstruct.steps),
            )
            torch.save(codes.cpu(), out_dir / f"codes_{name}.pt")
            save_per_shape(out_dir / f"metrics_{name}.csv", shape_names[name], per_shape)
            mlflow.log_artifact(str(out_dir / f"codes_{name}.pt"))
            mlflow.log_artifact(str(out_dir / f"metrics_{name}.csv"))


if __name__ == "__main__":
    main()
