"""Figures and table of the final runs: error vs latent variables and reconstructions."""

import argparse
import csv
from collections import defaultdict
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shapely
import torch
from matplotlib.ticker import NullFormatter, ScalarFormatter
from omegaconf import OmegaConf

from neural_geometry import mpeg7
from neural_geometry.adaptive import AdaptiveLatentSDF
from neural_geometry.evaluate import grid
from neural_geometry.model import LatentSDF
from neural_geometry.train import build_model

SPLIT = "mpeg7_test"
# fixed color per variant, the same in every figure
COLORS = {
    "spline": "#8c8c8c",
    "baseline": "#257de0",
    "adaptive": "#f47230",
    "adaptive_explicit": "#00b894",
    "quantum": "#f2a600",
}
LINE_STYLES = {4: ("-", "o"), 6: ("--", "s"), 8: (":", "^")}
# reconstruction raster, shapes picked to show the lattice effects (two of them from val)
SHAPES = ["device1-19", "hammer-11", "watch-9", "device5-13"]
N_CTRL, CODE_LENGTH, SEED = 5, 4, 2
RESOLUTION = 220


def variant_of(cfg) -> str:
    model = cfg.model
    if model.decoder is None:
        return "spline"
    if model.decoder == "qnn":
        return "quantum"
    if model.get("lattice", "fixed") == "adaptive":
        return "adaptive_explicit" if model.get("explicit_shift", False) else "adaptive"
    return "baseline"


def find_runs(root: Path) -> list[dict]:
    """Every run folder below root, described by its hydra config, not by its name."""
    runs = []
    for path in sorted(root.glob("*/.hydra/config.yaml")):
        cfg = OmegaConf.load(path)
        runs.append(
            {
                "dir": path.parent.parent,
                "variant": variant_of(cfg),
                "seed": cfg.seed,
                "code_length": cfg.model.code_length,
                "degree": cfg.model.degree,
            }
        )
    return runs


def chamfers(path: Path) -> dict[str, float]:
    with open(path) as f:
        return {row["shape"]: float(row["chamfer"]) for row in csv.DictReader(f)}


def collect(runs: list[dict]) -> dict:
    """(variant, code_length) -> n_ctrl -> mean chamfer of every seed."""
    results = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for path in run["dir"].glob(f"metrics_{SPLIT}_n*.csv"):
            n_ctrl = int(path.stem.rsplit("_n", 1)[1])
            mean = np.mean(list(chamfers(path).values()))
            results[run["variant"], run["code_length"]][n_ctrl].append(mean)
    return results


def variants_and_code_lengths(results: dict) -> tuple[list[str], list[int]]:
    variants = [v for v in COLORS if v != "spline" and any(key[0] == v for key in results)]
    code_lengths = sorted({cl for v, cl in results if v != "spline"})
    return variants, code_lengths


def curve(ax, chamfers: dict, code_length: int, color: str, line_style: str, marker: str, label):
    n_ctrls = sorted(chamfers)
    x = [n * n * code_length for n in n_ctrls]
    values = [np.array(chamfers[n]) * 1e3 for n in n_ctrls]
    mean = [v.mean() for v in values]
    ax.plot(x, mean, color=color, ls=line_style, marker=marker, lw=1.8, ms=5, label=label)
    # band from the best to the worst seed
    low, high = [v.min() for v in values], [v.max() for v in values]
    ax.fill_between(x, low, high, color=color, alpha=0.12, lw=0)


def facets(panels: dict[str, list], spline, path: Path) -> None:
    """One log-log panel per key, each with the spline and the given curves."""
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.6 * len(panels), 4.4), sharey=True, squeeze=False
    )
    for ax, (title, lines) in zip(axes[0], panels.items(), strict=True):
        if spline:
            curve(ax, spline, 1, COLORS["spline"], "-.", "x", "spline")
        for line in lines:
            curve(ax, *line)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([64, 100, 150, 200, 300, 400, 650])
        ax.set_yticks([2, 3, 4, 6, 8, 10, 15, 20])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(ScalarFormatter())
            axis.set_minor_formatter(NullFormatter())
        ax.minorticks_off()
        ax.grid(True, color="0.9", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("latent variables per shape")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    axes[0, 0].set_ylabel(f"mean chamfer on {SPLIT} [×1e-3]")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(results: dict, out: Path) -> None:
    variants, code_lengths = variants_and_code_lengths(results)
    spline = results.get(("spline", 1))
    # which variant is better at the same budget
    by_code_length = {
        f"code length {cl}": [
            (results[v, cl], cl, COLORS[v], "-", "o", v) for v in variants if (v, cl) in results
        ]
        for cl in code_lengths
    }
    facets(by_code_length, spline, out / "error_by_code_length.png")
    # more nodes or longer codes for the same budget
    by_variant = {
        v: [
            (results[v, cl], cl, COLORS[v], *LINE_STYLES.get(cl, ("-.", "d")), f"code length {cl}")
            for cl in code_lengths
            if (v, cl) in results
        ]
        for v in variants
    }
    facets(by_variant, spline, out / "error_by_variant.png")


def results_table(results: dict) -> str:
    """Markdown table, mean chamfer ×1e-3 and the change against baseline in brackets."""
    variants, code_lengths = variants_and_code_lengths(results)
    n_ctrls = sorted({n for (v, _), c in results.items() if v != "spline" for n in c})
    lines = [
        "| code length | variant | seeds | " + " | ".join(f"n_ctrl {n}" for n in n_ctrls) + " |",
        "|---" * (3 + len(n_ctrls)) + "|",
    ]
    for cl in code_lengths:
        baseline = {n: np.mean(c) for n, c in results.get(("baseline", cl), {}).items()}
        for v in variants:
            if (v, cl) not in results:
                continue
            mean = {n: np.mean(c) for n, c in results[v, cl].items()}
            cells = []
            for n in n_ctrls:
                cell = f"{mean[n] * 1e3:.2f}" if n in mean else "–"
                if v != "baseline" and n in mean and n in baseline:
                    cell += f" ({100 * (mean[n] / baseline[n] - 1):+.0f} %)"
                cells.append(cell)
            seeds = min(len(c) for c in results[v, cl].values())
            lines.append(f"| {cl} | {v} | {seeds} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def load_model(run_dir: Path) -> LatentSDF:
    cfg = OmegaConf.load(run_dir / ".hydra/config.yaml")
    model = build_model(cfg.model)
    # the spline has nothing trained
    if cfg.model.decoder is not None:
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return model.eval()


def regular_lattice(n_ctrl: int) -> np.ndarray:
    axis = np.linspace(-1, 1, n_ctrl)
    return np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)


@torch.no_grad()
def field_on_grid(sdf, codes: torch.Tensor) -> np.ndarray:
    points = torch.from_numpy(grid(RESOLUTION).reshape(1, -1, 2))
    return sdf(codes[None], points).reshape(RESOLUTION, RESOLUTION).numpy()


def rings(shape) -> list[np.ndarray]:
    return [
        np.asarray(ring.coords)
        for part in shapely.get_parts(shape)
        for ring in [part.exterior, *part.interiors]
    ]


def draw(ax, field, color, targets, nodes=None, knots=(), chamfer=None) -> None:
    axis = np.linspace(-1, 1, RESOLUTION)
    ax.contourf(axis, axis, field, levels=[field.min() - 1, 0], colors=[color], alpha=0.3)
    ax.contour(axis, axis, field, levels=[0], colors=[color], linewidths=1.6)
    for target in targets:
        ax.plot(*target.T, color="k", lw=0.7)
    for knot in knots:
        ax.axvline(knot, color="0.75", lw=0.5, zorder=0)
        ax.axhline(knot, color="0.75", lw=0.5, zorder=0)
    if nodes is not None:
        for i in range(len(nodes)):
            ax.plot(*nodes[i].T, color="0.4", lw=0.7)
            ax.plot(*nodes[:, i].T, color="0.4", lw=0.7)
        ax.scatter(nodes[..., 0], nodes[..., 1], s=7, color="0.25", zorder=3)
    if chamfer is not None:
        ax.text(0.03, 0.03, f"{chamfer * 1e3:.1f}e-3", transform=ax.transAxes, fontsize=8)
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), aspect="equal", xticks=[], yticks=[])


def draw_parameter_space(ax, model, codes, color, targets, n_ctrl) -> None:
    """The decoder on the reference square, the target pulled back by newton."""
    with torch.no_grad():
        nodes = model.nodes(codes[None])
        mapped = [model.invert(nodes, torch.from_numpy(t).float()[None])[0] for t in targets]
    # explicit_shift: the last 2 channels move the nodes, they do not go to the decoder
    latent = codes[..., :-2] if model.explicit_shift else codes
    field = field_on_grid(partial(LatentSDF.forward, model), latent)
    draw(ax, field, color, [m.numpy() for m in mapped], nodes=regular_lattice(n_ctrl))


def plot_reconstructions(runs: list[dict], mpeg7_dir: Path, path: Path, parameter_space=False):
    """Rows = shapes, columns = variants at the same number of latent variables.

    With parameter_space only the adaptive variants, drawn on their reference square.
    """
    budget = N_CTRL**2 * CODE_LENGTH
    spline_n = round(budget**0.5)
    columns = [
        (run, spline_n)
        for run in runs
        if run["variant"] == "spline"
        and not parameter_space
        and spline_n**2 == budget
        and (run["dir"] / f"metrics_{SPLIT}_n{spline_n}.csv").exists()
    ]
    if parameter_space:
        variants = ["adaptive", "adaptive_explicit"]
    else:
        variants = ["baseline", "adaptive", "adaptive_explicit", "quantum"]
    for v in variants:
        for run in runs:
            if (run["variant"], run["code_length"], run["seed"]) == (v, CODE_LENGTH, SEED):
                columns.append((run, N_CTRL))
    models = {id(run): load_model(run["dir"]) for run, _ in columns}

    splits = mpeg7.split(mpeg7.shape_names(mpeg7_dir))
    fig, axes = plt.subplots(
        len(SHAPES), len(columns), figsize=(2.3 * len(columns), 2.45 * len(SHAPES)), squeeze=False
    )
    for row, name in enumerate(SHAPES):
        file = f"{name}.gif"
        split = "test" if file in splits["test"] else "val"
        index = splits[split].index(file)
        targets = rings(mpeg7.load_shape(mpeg7_dir / file))
        for col, (run, n) in enumerate(columns):
            ax = axes[row, col]
            model = models[id(run)]
            codes = torch.load(run["dir"] / f"codes_mpeg7_{split}_n{n}.pt", map_location="cpu")
            codes = codes[index]
            chamfer = chamfers(run["dir"] / f"metrics_mpeg7_{split}_n{n}.csv")[file]
            color = COLORS[run["variant"]]
            if parameter_space:
                draw_parameter_space(ax, model, codes, color, targets, n)
            elif isinstance(model, AdaptiveLatentSDF):
                with torch.no_grad():
                    nodes = model.nodes(codes[None])[0].numpy()
                draw(ax, field_on_grid(model, codes), color, targets, nodes=nodes, chamfer=chamfer)
            elif run["variant"] == "spline":
                knots = np.linspace(-1, 1, n - run["degree"] + 1)
                draw(ax, field_on_grid(model, codes), color, targets, knots=knots, chamfer=chamfer)
            else:
                field = field_on_grid(model, codes)
                draw(ax, field, color, targets, nodes=regular_lattice(n), chamfer=chamfer)
            if row == 0:
                ax.set_title(run["variant"], fontsize=9)
        axes[row, 0].set_ylabel(name + ("  (val)" if split == "val" else ""), fontsize=9)
    if parameter_space:
        title = "parameter space,\nblack = target mapped by the lattice"
    else:
        title = f"{budget} latent variables per shape, chamfer bottom left, black = target"
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="?", default=Path("outputs/final"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    parser.add_argument("--mpeg7-dir", type=Path, default=Path("data/mpeg7/original"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    runs = find_runs(args.runs)
    results = collect(runs)
    plot_curves(results, args.out)
    table = results_table(results)
    (args.out / f"results_{SPLIT}.md").write_text(table)
    print(table)
    plot_reconstructions(runs, args.mpeg7_dir, args.out / "reconstructions.png")
    plot_reconstructions(runs, args.mpeg7_dir, args.out / "parameter_space.png", True)


if __name__ == "__main__":
    main()
