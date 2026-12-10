import torch

from torch_concepts.data.datasets import mnist


def test_arithmetic_equations(monkeypatch, tmp_path):
    digits = torch.tensor([0, 1, 2, 3, 4])  # the 0 is dropped: nothing is divided by it
    monkeypatch.setattr(mnist, "load_mnist", lambda root, train: (torch.rand(5, 28, 28), digits))
    dataset = mnist.MNISTArithmeticDataset(root=str(tmp_path))
    # 1 + 4, 2 - 3, 3 x 2, 4 / 1
    assert dataset.concepts.tensor.tolist() == [[1, 4, 5], [2, 3, -1], [3, 2, 6], [4, 1, 4]]
    x = dataset[0]["inputs"]["x"]
    assert x.shape == dataset.n_features == (3, 84, 84)
    assert x[:, :28].sum() == x[:, -28:].sum() == 0  # padded to a square
    products = mnist.MNISTArithmeticDataset(root=str(tmp_path), operators=["x"])
    assert products.concepts.tensor[:, 2].tolist() == [4, 6, 6, 4]
