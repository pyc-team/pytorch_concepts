import os

import numpy as np
import pytest
import torch

from torch_concepts.data.datamodules.colormnist import ColorMNISTDataModule
from torch_concepts.data.datamodules.mnist_arithmetic import MNISTArithmeticDataModule
from torch_concepts.data.datasets import mnist
from torch_concepts.data.datasets.colormnist import CHANNELS, ColorMNISTDataset
from torch_concepts.data.splitters import RandomSplitter


def test_arithmetic_equations(monkeypatch, tmp_path):
    digits = torch.tensor([0, 1, 2, 3, 4, 2, 1, 3, 4])  # the 0 is dropped: nothing is divided by it
    monkeypatch.setattr(mnist, "load_mnist", lambda root, train: (torch.rand(9, 28, 28), digits))
    dataset = mnist.MNISTArithmeticDataset(root=str(tmp_path))
    # 1 + 4, 2 - 3, 3 x 1, 4 / 2
    assert dataset.concepts.tensor.tolist() == [[1, 4, 5], [2, 3, -1], [3, 1, 3], [4, 2, 2]]
    x = dataset[0]["inputs"]["x"]
    assert x.shape == dataset.n_features == (3, 84, 84)
    assert x[:, :28].sum() == x[:, -28:].sum() == 0  # padded to a square
    products = mnist.MNISTArithmeticDataset(root=str(tmp_path), operators=["x"])
    assert products.concepts.tensor[:, 2].tolist() == [4, 6, 3, 8]


# On fake MNIST files ########################################################

N = 40   # images per split; digit i % 10, so each digit appears 4 times


def _fake_mnist(root, n=N):
    """Small MNIST files where torchvision looks for them, so it downloads nothing."""
    raw = os.path.join(root, "MNIST", "raw")
    os.makedirs(raw)
    rng = np.random.default_rng(0)
    for split in ("train", "t10k"):
        with open(os.path.join(raw, f"{split}-images-idx3-ubyte"), "wb") as f:
            f.write(np.array([2051, n, 28, 28], dtype=">i4").tobytes()
                    + rng.integers(1, 256, (n, 28, 28), dtype=np.uint8).tobytes())
        with open(os.path.join(raw, f"{split}-labels-idx1-ubyte"), "wb") as f:
            f.write(np.array([2049, n], dtype=">i4").tobytes() + (np.arange(n) % 10).astype(np.uint8).tobytes())


@pytest.fixture
def root(tmp_path):
    _fake_mnist(str(tmp_path))
    return str(tmp_path)


def _column(dataset, name):
    return dataset.concepts[[name]].tensor[:, 0].long()


@pytest.mark.parametrize("dataset_cls", [mnist.MNISTEvenOddDataset, mnist.MNISTAdditionDataset,
                                         mnist.MNISTArithmeticDataset, ColorMNISTDataset])
def test_without_a_root_mnist_is_read_from_the_cache_folder(dataset_cls, monkeypatch, tmp_path):
    _fake_mnist(str(tmp_path / "mnist"))
    monkeypatch.setattr(mnist, "DATA_ROOT", str(tmp_path))
    assert dataset_cls().root == str(tmp_path / "mnist")


def test_even_odd_and_addition_concepts_describe_their_images(root):
    images, digits = mnist.load_mnist(root, train=True)
    even_odd = mnist.MNISTEvenOddDataset(root=root)
    addition = mnist.MNISTAdditionDataset(root=root)

    assert torch.equal(even_odd.input_data[:, 0], images)
    assert torch.equal(_column(even_odd, "digit"), digits)
    assert torch.equal(_column(even_odd, "parity"), (digits % 2 == 0).long())
    half = N // 2
    assert torch.equal(addition.input_data[:, 0, :, 28:], images.flip(0)[:half])   # image i next to image -i
    assert torch.equal(_column(addition, "second_digit"), digits.flip(0)[:half])
    assert torch.equal(_column(addition, "sum"), (digits + digits.flip(0))[:half])


@pytest.mark.parametrize("dataset_cls", [mnist.MNISTAdditionDataset, mnist.MNISTArithmeticDataset])
def test_each_image_is_used_once(dataset_cls, root):
    """Otherwise two splits could share images."""
    dataset = dataset_cls(root=root)
    used = torch.cat([dataset.input_data[..., :28], dataset.input_data[..., -28:]])
    assert len(used.unique(dim=0)) == 2 * len(dataset)


# ColorMNIST

LOW_RED = {"red": range(5), "green": range(5, 10)}
LOW_GREEN = {"red": range(5, 10), "green": range(5)}


def test_each_digit_is_drawn_in_the_channel_of_its_colour(root):
    colors = ("blue", "red")
    dataset = ColorMNISTDataset(root=root, colors=colors, seed=0)
    images, digits = mnist.load_mnist(root, train=True)
    color = _column(dataset, "color")
    channel = torch.tensor([CHANNELS[c] for c in colors])[color]

    assert set(color.tolist()) == {0, 1}
    assert torch.equal(dataset.input_data[torch.arange(N), channel], images)
    lit = dataset.input_data.flatten(2).sum(-1) > 0                     # (N, 3): channels with ink
    assert torch.equal(lit, torch.nn.functional.one_hot(channel, 3).bool())
    assert torch.equal(_column(dataset, "digit"), digits)
    assert torch.equal(_column(dataset, "parity"), (digits % 2 == 0).long())
    assert {(s, t) for s in dataset.graph.node_names for t in dataset.graph.get_successors(s)} == {("digit", "parity")}


def test_random_colours_follow_the_seed(root):
    colours = [_column(ColorMNISTDataset(root=root, seed=seed), "color") for seed in (0, 0, 1)]
    assert torch.equal(colours[0], colours[1]) and not torch.equal(colours[0], colours[2])


def test_colour_map_fixes_the_colour_of_each_digit(root):
    dataset = ColorMNISTDataset(root=root, coloring={"red": [0, 2, 4, 6, 8], "green": [1, 3, 5, 7, 9]})
    assert torch.equal(_column(dataset, "color"), _column(dataset, "digit") % 2)   # green (1) when odd


@pytest.mark.parametrize("kwargs, error, match", [
    (dict(coloring={"red": range(5)}), ValueError, "assigns no colour to"),
    (dict(coloring={"red": range(5), "blue": range(5, 10)}), ValueError, "assigns no colour to"),   # not a colour in use
    (dict(colors=("red", "purple")), ValueError, "unknown colors"),
    (dict(coloring="biased"), TypeError, "coloring"),
    (dict(coloring=[0, 1]), TypeError, "coloring"),
], ids=["digits left out", "colour not in palette", "unknown colour", "unknown mode", "list"])
def test_invalid_colourings_are_rejected(kwargs, error, match, root):
    with pytest.raises(error, match=match):
        ColorMNISTDataset(root=root, **kwargs)


def test_digit_under_two_colours_is_rejected(root):
    with pytest.raises(ValueError):
        ColorMNISTDataset(root=root, coloring={"red": range(6), "green": range(5, 10)})


def _follows(dataset, rows, coloring):
    color, digit = _column(dataset, "color")[rows], _column(dataset, "digit")[rows]
    return torch.equal(color == 0, torch.isin(digit, torch.tensor(list(coloring["red"]))))


def test_datamodule_shifts_the_colouring_on_mnist_test_images_only(root):
    dm = ColorMNISTDataModule(root=root, coloring=LOW_RED, coloring_test=LOW_GREEN, val_size=0.25, seed=0)
    dm.setup("fit")
    train, val, test = (list(s.indices) for s in (dm.trainset, dm.valset, dm.testset))

    assert sorted(test) == list(range(N, 2 * N))                   # MNIST's own test images
    assert sorted(train + val) == list(range(N)) and len(val) == N // 4
    assert _follows(dm.dataset, train + val, LOW_RED) and _follows(dm.dataset, test, LOW_GREEN)
    batch = next(iter(dm.test_dataloader()))["concepts"]["c"]
    assert torch.equal(batch[["color"]].tensor == 1, batch[["digit"]].tensor < 5)   # low digits green at test


def test_without_a_test_colouring_both_populations_share_one(root):
    dm = ColorMNISTDataModule(root=root, coloring=LOW_RED)
    assert len(dm.dataset) == 2 * N and _follows(dm.dataset, list(range(2 * N)), LOW_RED)


def test_max_samples_keeps_each_population_in_its_split(root):
    dm = ColorMNISTDataModule(root=root, coloring=LOW_RED, coloring_test=LOW_GREEN, max_samples=30, seed=1)
    dm.setup("fit")
    train_val = list(dm.trainset.indices) + list(dm.valset.indices)

    assert len(train_val) + len(dm.testset) == 30
    assert _follows(dm.dataset, train_val, LOW_RED) and _follows(dm.dataset, list(dm.testset.indices), LOW_GREEN)


# MNIST arithmetic

def test_operator_drawn_between_the_digits_is_the_one_computed(root):
    dataset = mnist.MNISTArithmeticDataset(root=root)
    glyphs = mnist._operator_glyphs()
    apply = {0: torch.add, 1: torch.sub, 2: torch.mul, 3: torch.div}
    first, second, result = (dataset.concepts[[n]].tensor[:, 0] for n in ("first_digit", "second_digit", "result"))
    drawn = [next(k for k in range(4) if torch.equal(glyphs[k], x[0, :, 28:56])) for x in dataset.input_data]

    assert set(drawn) == {0, 1, 2, 3}
    assert dataset.shape == (len(dataset), 3, 84, 84)
    assert all(torch.isclose(apply[op](a, b), r) for op, a, b, r in zip(drawn, first, second, result))
    images, digits = mnist.load_mnist(root, train=True)
    assert torch.equal(dataset.input_data[:, 0, :, :28], images[digits != 0][:len(dataset)])   # the first operand's image


@pytest.mark.parametrize("operators", [[], ["%"], ["+", "plus"]])
def test_unknown_operators_are_rejected(operators, root):
    with pytest.raises(ValueError, match="operators must be chosen among"):
        mnist.MNISTArithmeticDataset(root=root, operators=operators)


def test_arithmetic_datamodule_tests_on_mnist_test_digits_only(root):
    dm = MNISTArithmeticDataModule(root=root, operators=["+"], val_size=0.25, seed=0)
    dm.setup("fit")
    n_train = (N - N // 10) // 2   # pairs, without the zeros
    train, val, test = (list(s.indices) for s in (dm.trainset, dm.valset, dm.testset))
    test_images, test_digits = mnist.load_mnist(root, train=False)

    assert sorted(test) == list(range(n_train, len(dm.dataset)))
    assert sorted(train + val) == list(range(n_train)) and len(val) == n_train // 4
    assert torch.equal(dm.dataset.input_data[test, 0, :, :28], test_images[test_digits != 0][:len(test)])


@pytest.mark.parametrize("make", [
    lambda root, **kw: ColorMNISTDataModule(root=root, coloring=LOW_RED, coloring_test=LOW_GREEN, **kw),
    lambda root, **kw: MNISTArithmeticDataModule(root=root, operators=["+"], **kw),
], ids=["colormnist", "arithmetic"])
def test_another_splitter_replaces_the_mnist_boundary(make, root):
    dm = make(root, splitter=RandomSplitter(val_size=0.1, test_size=0.5), seed=0)
    dm.setup("fit")
    test, n_train = list(dm.testset.indices), len(dm.dataset) // 2
    assert dm.splitter.seed == 0
    assert min(test) < n_train <= max(test)   # train and test images alike
