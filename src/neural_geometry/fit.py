"""Auto-decoder training and reconstruction with the clamped L1 loss of DeepSDF."""

from collections.abc import Callable

import torch

from neural_geometry.model import LatentSDF


def clamped_l1(pred: torch.Tensor, target: torch.Tensor, delta: float) -> torch.Tensor:
    return (pred.clamp(-delta, delta) - target.clamp(-delta, delta)).abs().mean()


def fit(
    model: LatentSDF,
    points: torch.Tensor,
    sdf: torch.Tensor,
    *,
    steps: int,
    lr_codes: float,
    points_per_step: int,
    delta: float,
    beta: float,
    reg: str = "sum",
    lr_decoder: float = 0.0,
    shapes_per_step: int | None = None,
    init_std: float = 0.0,
    lr_decay_at: float = 1.0,
    lr_decay: float = 1.0,
    tilings: list[int] | None = None,
    n_ctrl: int | None = None,
    compile: bool = False,
    seed: int = 0,
    on_step: Callable[[int, torch.Tensor], None] | None = None,
) -> torch.Tensor | list[torch.Tensor]:
    """Fit one code grid per shape to points (S, N, 2) and sdf (S, N).

    With lr_decoder > 0 the decoder is trained as well (training), otherwise it is
    frozen (reconstruction). Returns the codes (S, n_ctrl, n_ctrl, code_length).
    """
    device = points.device
    generator = torch.Generator(device).manual_seed(seed)
    n_shapes, n_points = sdf.shape
    n_ctrls = [n_ctrl or model.n_ctrl] if tilings is None else [t + model.degree for t in tilings]
    members = [torch.arange(k, n_shapes, len(n_ctrls), device=device) for k in range(len(n_ctrls))]
    codes = [
        init_std
        * torch.randn((len(m), n, n, model.code_length), generator=generator, device=device)
        for m, n in zip(members, n_ctrls, strict=True)
    ]
    codes = [c.requires_grad_() for c in codes]

    model.requires_grad_(lr_decoder > 0)
    groups = [{"params": codes, "lr": lr_codes}]
    if lr_decoder > 0:
        groups.append({"params": model.parameters(), "lr": lr_decoder})
    optimizer = torch.optim.Adam(groups)
    # one step decay, lr * lr_decay after lr_decay_at of the steps (default off)
    milestone = int(lr_decay_at * steps)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [milestone], gamma=lr_decay)

    def loss_fn(c: torch.Tensor, p: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        # sum: over the control points as in the paper, mean over shapes
        # mean: over all numbers, does not grow with the budget
        if reg == "sum":
            code_reg = c.pow(2).sum(dim=(1, 2, 3)).mean()
        elif reg == "mean":
            code_reg = c.pow(2).mean()
        else:
            raise ValueError(f"unknown code regularization {reg!r}")
        return clamped_l1(model(c, p), s, delta) + beta * code_reg + model.penalty(c)

    if compile:
        # many tiny kernels per step, cuda graphs launch them at once
        loss_fn = torch.compile(loss_fn, mode="reduce-overhead")

    for step in range(steps):
        k = step % len(codes)
        batch = torch.randperm(len(members[k]), generator=generator, device=device)
        batch = batch[:shapes_per_step]
        idx = torch.randint(
            n_points, (len(batch), points_per_step), generator=generator, device=device
        )
        rows = members[k][batch][:, None]
        loss = loss_fn(codes[k][batch], points[rows, idx], sdf[rows, idx])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if on_step is not None:
            on_step(step, loss.detach())
    # fit can run inside another fit (validation during training)
    model.requires_grad_(True)
    codes = [c.detach() for c in codes]
    return codes[0] if tilings is None else codes
