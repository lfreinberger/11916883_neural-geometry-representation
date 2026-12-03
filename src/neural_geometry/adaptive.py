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

    sdf(x) = sdf_fixed(codes, u) with u = x^-1(x) from Newton. All nodes move freely, also
    on the boundary. The shape is cut at the lattice edge and outside the lattice is air,
    so the geometry never sticks out of the moved lattice.

    explicit_shift = False: the node shift is a linear readout of the whole code.
    explicit_shift = True: the last 2 code channels are the node shift (in tile widths) and
    only the other channels go to the decoder.
    In both cases a learned offset field shared by all shapes is added on top.
    """

    def __init__(
        self,
        n_ctrl: int,
        code_length: int,
        decoder: nn.Module,
        local: str = "hat",
        fold_weight: float = 100.0,
        min_det: float = 0.25,
        explicit_shift: bool = False,
        offset: bool = True,
        newton_steps: int = 5,
    ):
        # bilinear, the barrier only checks the tile corners
        super().__init__(n_ctrl, 1, code_length, decoder, local)
        self.explicit_shift = explicit_shift
        if explicit_shift and code_length < 3:
            raise ValueError("explicit_shift needs code_length >= 3, 2 channels move the nodes")
        # zero = regular lattice at the start
        if not explicit_shift:
            self.readout = nn.Parameter(torch.zeros(code_length, 2))
        self.offset = None
        if offset:
            # a field on its own n_ctrl x n_ctrl grid, so it fits every tiling
            self.offset = nn.Parameter(torch.zeros(1, n_ctrl, n_ctrl, 2))
        self.fold_weight = fold_weight
        self.min_det = min_det
        self.newton_steps = newton_steps

    def nodes(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (B, n, n, code_length) -> node positions (B, n, n, 2), index [i (x), j (y)]."""
        n = codes.shape[1]
        axis = torch.linspace(-1, 1, n, dtype=codes.dtype, device=codes.device)
        rest = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
        if self.explicit_shift:
            shift = 2 / (n - 1) * codes[..., -2:]
        else:
            shift = 0.9 * 2 / (n - 1) * codes @ self.readout
        if self.offset is not None:
            shift = shift + self.field(self.offset, rest.reshape(1, -1, 2)).reshape(n, n, 2)
        return rest + shift

    def invert(self, nodes: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            fixed = nodes.detach()
            u = x.clamp(-1, 1)
            xu, jac = self.field(fixed, u, jacobian=True)
            res = (xu - x).norm(dim=-1)
            for _ in range(self.newton_steps):
                # converged points count as done
                done = res < 1e-6
                step = solve2(jac, xu - x)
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
        # one more step with grad but jac frozen: same u at convergence, gradient of the
        # implicit function theorem
        return (u - solve2(jac, self.field(nodes, u) - x)).clamp(-1, 1)

    def forward(self, codes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        nodes = self.nodes(codes)
        u = self.invert(nodes, points)
        field = codes[..., :-2] if self.explicit_shift else codes
        # the shape ends at the lattice edge
        sdf = torch.maximum(super().forward(field, u), u.abs().amax(-1) - 1)
        # points outside the lattice: newton stops on the edge, add the distance to it
        return sdf + (self.field(nodes, u) - points).norm(dim=-1)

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
