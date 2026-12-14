"""Reconstruct shapes with a trained decoder: the decoder is frozen, only the codes are fitted.

uv run python -m neural_geometry.reconstruct --decoder outputs/final/adaptive_s2
uv run python -m neural_geometry.reconstruct --decoder outputs/final/adaptive_s2 \\
    --eval-on mpeg7_test --eval-n-ctrl 5

Codes and per-shape metrics are written next to the decoder, where report.py finds them.
"""

import argparse
import csv
import logging
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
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
EVAL_SETS = ("heldout", "mpeg7_val", "mpeg7_test")
# fixed color per variant, the same in every figure
COLORS = {
    "spline": "#8c8c8c",
    "baseline": "#257de0",
    "quantum": "#f2a600",
    "adaptive": "#f47230",
    "adaptive_explicit": "#00b894",
}


def variant_of(cfg: DictConfig) -> str:
    model = cfg.model
    if model.decoder is None:
        return "spline"
    if model.decoder == "qnn":
        return "quantum"
    if model.get("lattice", "fixed") == "adaptive":
        return "adaptive_explicit" if model.get("explicit_shift", False) else "adaptive"
    return "baseline"


def build_model(cfg: DictConfig) -> LatentSDF:
    decoder = None
    local = cfg.get("local", "hat")
    n_inputs = cfg.code_length + LOCAL_FEATURES[local]
    # the 2 shift channels of the explicit model don't go to the decoder
    if cfg.get("explicit_shift", False):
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
            cfg.get("explicit_shift", False),
            cfg.get("offset", True),
        )
    return LatentSDF(cfg.n_ctrl, cfg.degree, cfg.code_length, decoder, local)


def config_file(run_dir: Path) -> Path:
    # runs trained before config.yaml was saved only have hydra's copy
    path = run_dir / "config.yaml"
    return path if path.exists() else run_dir / ".hydra" / "config.yaml"


def load_model(run_dir: Path) -> LatentSDF:
    cfg = OmegaConf.load(config_file(run_dir))
    model = build_model(cfg.model)
    # the spline has nothing trained
    if cfg.model.decoder is not None:
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return model.eval()


def to_tensors(
    shapes: list[BaseGeometry], n_points: int, seed: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    points, sdf = sample_dataset(shapes, n_points, seed)
    return torch.from_numpy(points).to(device), torch.from_numpy(sdf).to(device)


def log_every(name: str, total: int, every: int = 100):
    def on_step(step: int, loss: torch.Tensor) -> None:
        # mlflow only inside a training run, reconstruct.py on its own just logs
        if step % every == 0 and mlflow.active_run():
            mlflow.log_metric(f"{name}_loss", loss.item(), step=step)
        if step % (10 * every) == 0 or step == total - 1:
            log.info(f"{name} {step + 1}/{total}  loss {loss.item():.2e}")

    return on_step


def reconstruct(
    model: LatentSDF,
    points: torch.Tensor,
    sdf: torch.Tensor,
    cfg: DictConfig,
    n_ctrl: int,
    on_step=None,
) -> tuple[torch.Tensor, float]:
    codes = fit(
        model,
        points,
        sdf,
        **cfg.reconstruct,
        **cfg.loss,
        n_ctrl=n_ctrl,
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
    n_ctrl: int,
    step: int,
    on_step=None,
) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    """Reconstruct, compute the shape metrics and log them."""
    codes, l1 = reconstruct(model, points, sdf, cfg, n_ctrl, on_step)
    per_shape = evaluate(predict_grid(model, codes, cfg.eval_resolution), true)
    summary = {"l1": l1, **summarize(per_shape)}
    if mlflow.active_run():
        mlflow.log_metrics({f"{name}_{k}": v for k, v in summary.items()}, step=step)
    log.info(f"{name}  " + "  ".join(f"{k} {v:.3g}" for k, v in summary.items()))
    return codes, per_shape


def save_per_shape(path: Path, names: list[str], per_shape: dict[str, np.ndarray]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["shape", *per_shape])
        writer.writerows(zip(names, *per_shape.values(), strict=True))


def objective(chamfers: list[float]) -> float:
    # geometric mean, the plain mean would be dominated by the smallest n_ctrl
    return float(np.exp(np.mean(np.log(chamfers))))


class EvalSet(NamedTuple):
    shape_names: list[str]
    points: torch.Tensor
    sdf: torch.Tensor
    # exact sdf on the eval grid, for chamfer, iou and topology
    true: np.ndarray


def load_eval_sets(cfg: DictConfig, names: list[str], device: str) -> dict[str, EvalSet]:
    mpeg7_dir = Path(cfg.data.mpeg7_dir)
    splits = None
    sets = {}
    for name in names:
        if name == "heldout":
            # held-out scenes come from the training distribution (overfitting check)
            shape_names = [f"scene-{i}" for i in range(cfg.data.n_heldout)]
            shapes = primitive_scenes(cfg.data.n_heldout, cfg.data.heldout_seed)
        else:
            splits = splits or mpeg7.split(mpeg7.shape_names(mpeg7_dir))
            shape_names = splits[name.removeprefix("mpeg7_")]
            shapes = [mpeg7.load_shape(mpeg7_dir / n) for n in shape_names]
        points, sdf = to_tensors(shapes, cfg.data.n_points_val, cfg.data.heldout_seed, device)
        log.info(f"computing the true sdf grid of {name}")
        sets[name] = EvalSet(shape_names, points, sdf, sdf_grid(shapes, cfg.eval_resolution))
    return sets


def plot_sheet(model, codes, eval_set, per_shape, color: str, title: str, path: Path) -> None:
    """Every shape of a set on one page: target black, reconstruction filled, lattice grey."""
    pred = predict_grid(model, codes, eval_set.true.shape[-1])
    n_ctrl = codes.shape[1]
    if isinstance(model, AdaptiveLatentSDF):
        with torch.no_grad():
            nodes = model.nodes(codes).cpu().numpy()
    else:
        axis = np.linspace(-1, 1, n_ctrl)
        nodes = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1)[None].repeat(len(codes), 0)
    cols = 10
    rows = -(-len(codes) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(1.6 * cols, 1.8 * rows + 0.4), squeeze=False)
    axis = np.linspace(-1, 1, pred.shape[-1])
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= len(codes):
            continue
        for k in range(n_ctrl):
            ax.plot(*nodes[i, k].T, color="0.7", lw=0.4)
            ax.plot(*nodes[i, :, k].T, color="0.7", lw=0.4)
        # an empty or full prediction has no zero level to draw
        if pred[i].min() < 0 < pred[i].max():
            ax.contourf(
                axis, axis, pred[i], levels=[pred[i].min() - 1, 0], colors=[color], alpha=0.35
            )
            ax.contour(axis, axis, pred[i], levels=[0], colors=[color], linewidths=1.0)
        ax.contour(axis, axis, eval_set.true[i], levels=[0], colors=["k"], linewidths=0.5)
        ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), aspect="equal")
        name = eval_set.shape_names[i].removesuffix(".gif")
        ax.set_title(f"{name}\n{per_shape['chamfer'][i] * 1e3:.1f}e-3", fontsize=6)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def reconstruct_sets(
    model: LatentSDF,
    cfg: DictConfig,
    sets: dict[str, EvalSet],
    n_ctrls: list[int],
    step: int = 0,
    out_dir: Path | None = None,
    plot: bool = False,
) -> float | None:
    """Reconstruct every set at every n_ctrl, with out_dir save codes and per-shape metrics.

    With plot also one png per set and n_ctrl with every reconstruction (reconstruct.py).

    Returns the objective on mpeg7_val (None without mpeg7_val), tune.py prunes on it.
    """
    chamfers = []
    for name, eval_set in sets.items():
        for n_ctrl in n_ctrls:
            key = f"{name}_n{n_ctrl}"
            on_step = log_every(key, cfg.reconstruct.steps) if out_dir else None
            codes, per_shape = validate(
                model, eval_set.points, eval_set.sdf, eval_set.true, cfg, key, n_ctrl, step, on_step
            )
            if name == "mpeg7_val":
                chamfers.append(per_shape["chamfer"].mean())
            if out_dir is not None:
                torch.save(codes.cpu(), out_dir / f"codes_{key}.pt")
                save_per_shape(out_dir / f"metrics_{key}.csv", eval_set.shape_names, per_shape)
                if mlflow.active_run():
                    mlflow.log_artifact(str(out_dir / f"codes_{key}.pt"))
                    mlflow.log_artifact(str(out_dir / f"metrics_{key}.csv"))
                if plot:
                    variables = n_ctrl**2 * cfg.model.code_length
                    title = f"{out_dir.name}, {name}, {variables} variables, black = target"
                    color = COLORS[variant_of(cfg)]
                    path = out_dir / f"reconstructions_{key}.png"
                    plot_sheet(model, codes, eval_set, per_shape, color, title, path)
    if not chamfers:
        return None
    value = objective(chamfers)
    if mlflow.active_run():
        mlflow.log_metric("objective", value, step=step)
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--decoder", type=Path, required=True, help="folder with model.pt and config.yaml"
    )
    parser.add_argument(
        "--eval-on",
        nargs="+",
        choices=EVAL_SETS,
        default=["mpeg7_val", "mpeg7_test"],
        help="shape sets to reconstruct (default: mpeg7_val mpeg7_test)",
    )
    parser.add_argument(
        "--eval-n-ctrl",
        nargs="+",
        type=int,
        default=[4, 5, 6, 7, 8, 9],
        help="lattice nodes per side, one reconstruction each (default: 4 ... 9)",
    )
    parser.add_argument("--mpeg7-dir", type=Path, default=Path("data/mpeg7/original"))
    parser.add_argument("--no-compile", action="store_true", help="without torch.compile (cpu)")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace codes and metrics that already exist"
    )
    parser.add_argument("--no-plot", action="store_true", help="no png of the reconstructions")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # the decoder folder may hold the results of the training run, don't replace them silently
    existing = [
        f"{kind}_{name}_n{n}.{ext}"
        for name in args.eval_on
        for n in args.eval_n_ctrl
        for kind, ext in (("codes", "pt"), ("metrics", "csv"))
        if (args.decoder / f"{kind}_{name}_n{n}.{ext}").exists()
    ]
    if existing and not args.overwrite:
        parser.error(f"{', '.join(existing)} already exist in {args.decoder}, use --overwrite")

    # reconstruction settings come from the training config, the same as in the training run
    cfg = OmegaConf.load(config_file(args.decoder))
    cfg.data.mpeg7_dir = str(args.mpeg7_dir)
    if args.no_compile:
        cfg.reconstruct.compile = False
    # every n_ctrl is its own graph, the default limit of 8 is too low
    torch._dynamo.config.recompile_limit = 64
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.decoder).to(device)
    sets = load_eval_sets(cfg, args.eval_on, device)
    log.info(f"reconstructing {', '.join(sets)} at n_ctrl {args.eval_n_ctrl}")
    reconstruct_sets(
        model, cfg, sets, args.eval_n_ctrl, out_dir=args.decoder, plot=not args.no_plot
    )


if __name__ == "__main__":
    main()
