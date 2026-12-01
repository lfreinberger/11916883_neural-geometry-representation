import pytest
import torch

from neural_geometry.adaptive import AdaptiveLatentSDF
from neural_geometry.model import LatentSDF, bspline_basis, mlp


def test_regular_lattice_is_the_fixed_model():
    torch.manual_seed(0)
    decoder = mlp(4, 32, 2, "silu")
    # random last layer, the zero init would make both models return 0
    torch.nn.init.normal_(decoder[-1].weight)
    fixed = LatentSDF(5, 1, 2, decoder)
    adaptive = AdaptiveLatentSDF(5, 2, decoder)
    codes = torch.randn(3, 5, 5, 2)
    points = 2 * torch.rand(3, 100, 2) - 1
    # u = x, only the cut at the edge differs
    expected = torch.maximum(fixed(codes, points), points.abs().amax(-1) - 1)
    torch.testing.assert_close(adaptive(codes, points), expected)
    assert adaptive.penalty(codes) == 0


def test_own_lattice_with_zero_shift_is_the_fixed_model():
    torch.manual_seed(0)
    decoder = mlp(4, 32, 2, "silu")
    torch.nn.init.normal_(decoder[-1].weight)
    fixed = LatentSDF(5, 1, 2, decoder)
    adaptive = AdaptiveLatentSDF(5, 4, decoder, own_lattice=True)
    codes = torch.randn(3, 5, 5, 4)
    codes[..., -2:] = 0
    points = 2 * torch.rand(3, 100, 2) - 1
    expected = torch.maximum(fixed(codes[..., :2], points), points.abs().amax(-1) - 1)
    torch.testing.assert_close(adaptive(codes, points), expected)


def test_newton_inverts_a_moved_lattice():
    torch.manual_seed(0)
    model = AdaptiveLatentSDF(6, 2, mlp(4, 8, 1))
    with torch.no_grad():
        model.readout.copy_(0.1 * torch.eye(2))
    codes = torch.randn(2, 6, 6, 2)
    nodes = model.nodes(codes)
    # nodes move up to 1/3 of a tile, no fold yet
    assert model.penalty(codes) == 0
    u = 1.8 * torch.rand(2, 200, 2) - 0.9
    x = model.field(nodes, u)
    torch.testing.assert_close(model.invert(nodes, x), u, atol=1e-5, rtol=0)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_basis_derivative_matches_autograd(degree):
    # inside, away from the knots and the clamp
    x = torch.linspace(-0.97, 0.97, 300, dtype=torch.float64, requires_grad=True)
    basis, slope = bspline_basis(x, 7, degree, derivative=True)
    for i in range(7):
        grad = torch.autograd.grad(basis[:, i].sum(), x, retain_graph=True)[0]
        torch.testing.assert_close(slope[:, i], grad)
