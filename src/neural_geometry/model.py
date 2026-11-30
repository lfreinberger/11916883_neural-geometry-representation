"""Latent field SDF shared by all models, its mlp decoder and the B-spline reference."""

import torch
from torch import nn

# number of decoder inputs per local coordinate
LOCAL_FEATURES = {"hat": 2, "cossin": 4}


def bspline_basis(
    x: torch.Tensor, n_ctrl: int, degree: int, derivative: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Clamped uniform B-spline basis on [-1, 1], shape (...) -> (..., n_ctrl).

    With derivative=True also d/dx of the basis.
    """
    inner = torch.linspace(-1, 1, n_ctrl - degree + 1, dtype=x.dtype, device=x.device)
    knots = torch.cat([inner[:1].repeat(degree), inner, inner[-1:].repeat(degree)])
    # spans are half-open, so x = 1 would get no basis function
    x = x.clamp(-1, 1 - 1e-6)[..., None]
    basis = ((knots[:-1] <= x) & (x < knots[1:])).to(x.dtype)
    # cox-de boor
    for k in range(1, degree + 1):
        lower = basis
        left = _ratio(x - knots[: -k - 1], knots[k:-1] - knots[: -k - 1])
        right = _ratio(knots[k + 1 :] - x, knots[k + 1 :] - knots[1:-k])
        basis = left * basis[..., :-1] + right * basis[..., 1:]
    if not derivative:
        return basis
    p = degree
    slope = p * (
        _ratio(lower[..., :-1], knots[p:-1] - knots[: -p - 1])
        - _ratio(lower[..., 1:], knots[p + 1 :] - knots[1:-p])
    )
    return basis, slope


def _ratio(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    # 0/0 = 0 at the repeated end knots
    return torch.where(denominator > 0, numerator / denominator.clamp_min(1e-12), 0.0)


def local_coordinate(x: torch.Tensor, n_tiles: int, kind: str = "hat") -> torch.Tensor:
    """Local position inside the tile.

    hat: triangle wave in [-1, 1], mirrored in every second tile.
    cossin: cos(pi s) is a smooth hat, sin(pi s) tells mirrored neighbour tiles apart.
    """
    s = (x + 1) / 2 * n_tiles
    if kind == "hat":
        return 1 - 2 * torch.abs(torch.remainder(s, 2) - 1)
    if kind == "cossin":
        return torch.cat([torch.cos(torch.pi * s), torch.sin(torch.pi * s)], dim=-1)
    raise ValueError(f"unknown local coordinate {kind!r}")


def mlp(
    in_features: int,
    hidden: int,
    layers: int,
    activation: str = "relu",
    layer_norm: bool = False,
) -> nn.Sequential:
    act = {"relu": nn.ReLU, "silu": nn.SiLU}[activation]
    modules = []
    for i in range(layers):
        modules.append(nn.Linear(in_features if i == 0 else hidden, hidden))
        if layer_norm:
            modules.append(nn.LayerNorm(hidden))
        modules.append(act())
    out = nn.Linear(hidden, 1)
    # start at sdf = 0, inside the clamp of the loss. A decoder that starts outside
    # +-delta everywhere gets no gradient at all (with relu)
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    return nn.Sequential(*modules, out)


class LatentSDF(nn.Module):
    """sdf(x) = decoder(lambda(x), u(x)) with a B-spline latent field lambda.

    Without decoder the field itself is the sdf (code_length 1), i.e. a classical
    B-spline SDF.
    """

    def __init__(
        self,
        n_ctrl: int,
        degree: int,
        code_length: int,
        decoder: nn.Module | None = None,
        local: str = "hat",
    ):
        super().__init__()
        self.n_ctrl = n_ctrl
        self.degree = degree
        self.code_length = code_length
        self.decoder = decoder
        self.local = local

    def field(
        self, coeffs: torch.Tensor, points: torch.Tensor, jacobian: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the spline field at the points.

        coeffs are the values at the control points, (B, n, n, C). Used for the latent
        codes and, in the adaptive model, for the node positions.
        points (B, P, 2) -> values (B, P, C).
        With jacobian=True it also returns the derivative with respect to the point, (B, P, C, 2).
        """
        n = coeffs.shape[1]
        bx = bspline_basis(points[..., 0], n, self.degree, jacobian)
        by = bspline_basis(points[..., 1], n, self.degree, jacobian)
        if not jacobian:
            return torch.einsum("bpi,bpj,bijc->bpc", bx, by, coeffs)
        (bx, dbx), (by, dby) = bx, by
        value = torch.einsum("bpi,bpj,bijc->bpc", bx, by, coeffs)
        dx = torch.einsum("bpi,bpj,bijc->bpc", dbx, by, coeffs)
        dy = torch.einsum("bpi,bpj,bijc->bpc", bx, dby, coeffs)
        return value, torch.stack([dx, dy], dim=-1)

    def forward(self, codes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """codes (B, n_ctrl, n_ctrl, code_length), points (B, P, 2) -> sdf (B, P)."""
        n_ctrl = codes.shape[1]
        latent = self.field(codes, points)
        if self.decoder is None:
            return latent[..., 0]
        local = local_coordinate(points, n_ctrl - self.degree, self.local)
        return self.decoder(torch.cat([latent, local], dim=-1))[..., 0]

    def penalty(self, codes: torch.Tensor) -> torch.Tensor:
        # extra loss term of a model, nothing for the fixed lattice
        return codes.new_zeros(())
