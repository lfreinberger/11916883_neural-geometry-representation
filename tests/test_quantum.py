import pytest
import torch

from neural_geometry.quantum import QNN


def test_qnn_size_and_start():
    torch.manual_seed(0)
    qnn = QNN(in_features=4, n_qubits=5, blocks=6)
    assert sum(p.numel() for p in qnn.parameters()) == 122
    out = qnn(2 * torch.rand(3, 100, 4) - 1)
    assert out.shape == (3, 100, 1)
    # inside the clamp of the loss, otherwise no gradient (dead start)
    assert out.abs().max() <= 0.1 + 1e-6


def test_qnn_needs_a_qubit_per_input():
    with pytest.raises(ValueError):
        QNN(in_features=6, n_qubits=5)
