"""Network-adapted lattice: the nodes move with their own codes, the map is isoparametric."""

import torch
from torch import nn

from neural_geometry.model import LatentSDF


def solve2(jac: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """jac^-1 r for stacks of 2x2 matrices."""
    a, b, c, d = jac[..., 0, 0], jac[..., 0, 1], jac[..., 1, 0], jac[..., 1, 1]
    det = a * d - b * c
    det = torch.where(det.abs() < 1e-8, torch.full_like(det, 1e-8), det)
    return (
        torch.stack([d * r[..., 0] - b * r[..., 1], a * r[..., 1] - c * r[..., 0]], -1)
        / det[..., None]
    )


class AdaptiveLatentSDF(LatentSDF):
    """The node positions are a second field on the same spline: x(u) = field(nodes, u).

    sdf(x) = sdf_fixed(codes, u) with u = x^-1(x) from Newton. Boundary nodes only slide
    along the boundary, so the lattice always covers the whole domain.
    """

    def __init__(
        self,
        n_ctrl: int,
        code_length: int,
        decoder: nn.Module,
        local: str = "hat",
        fold_weight: float = 100.0,
        min_det: float = 0.25,
        newton_steps: int = 5,
    ):
        # bilinear, the barrier only checks the tile corners
        super().__init__(n_ctrl, 1, code_length, decoder, local)
        # zero = regular lattice at the start
        self.readout = nn.Parameter(torch.zeros(code_length, 2))
        self.fold_weight = fold_weight
        self.min_det = min_det
        self.newton_steps = newton_steps

    def nodes(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (B, n, n, code_length) -> node positions (B, n, n, 2), index [i (x), j (y)]."""
        n = codes.shape[1]
        axis = torch.linspace(-1, 1, n, dtype=codes.dtype, device=codes.device)
        rest = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
        # no normal shift on the boundary: left / right nodes keep x, bottom / top keep y
        mask = torch.ones_like(rest)
        mask[[0, -1], :, 0] = 0
        mask[:, [0, -1], 1] = 0
        return rest + 0.9 * 2 / (n - 1) * (codes @ self.readout) * mask

    def invert(self, nodes: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            fixed = nodes.detach()
            u = x.clamp(-1, 1)
            xu, jac = self.field(fixed, u, jacobian=True)
            res = (xu - x).norm(dim=-1)
            for _ in range(self.newton_steps):
                step = solve2(jac, xu - x)
                done = torch.zeros_like(res, dtype=torch.bool)
                # backtracking, a point keeps the first step that lowers its residual
                for alpha in (1.0, 0.5, 0.25, 0.1):
                    u_new = (u - alpha * step).clamp(-1, 1)
                    x_new, jac_new = self.field(fixed, u_new, jacobian=True)
                    res_new = (x_new - x).norm(dim=-1)
                    ok = ~done & (res_new < res)
                    u = torch.where(ok[..., None], u_new, u)
                    xu = torch.where(ok[..., None], x_new, xu)
                    jac = torch.where(ok[..., None, None], jac_new, jac)
                    res = torch.where(ok, res_new, res)
                    done |= ok
                    if done.all():
                        break
                if not done.any():
                    break
        # one more step with grad but jac frozen: same u at convergence, gradient of the
        # implicit function theorem
        return (u - solve2(jac, self.field(nodes, u) - x)).clamp(-1, 1)

    def forward(self, codes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        return super().forward(codes, self.invert(self.nodes(codes), points))

    def penalty(self, codes: torch.Tensor) -> torch.Tensor:
        """Fold barrier on det(dx/du) at the 4 corners of every tile."""
        nodes = self.nodes(codes)
        t = nodes.shape[1] - 1
        # scaled so that det = 1 on the regular lattice
        du = (nodes[:, 1:] - nodes[:, :-1]) * t / 2
        dv = (nodes[:, :, 1:] - nodes[:, :, :-1]) * t / 2
        dets = []
        for i in (0, 1):
            for j in (0, 1):
                e1, e2 = du[:, :, j : j + t], dv[:, i : i + t]
                dets.append(e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0])
        det = torch.stack(dets)
        return self.fold_weight * torch.relu(self.min_det - det).pow(2).mean()
