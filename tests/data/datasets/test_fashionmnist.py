from types import MappingProxyType

import pytest
import torch

from torch_concepts.data import ColorFashionMNISTDataModule
from torch_concepts.data.datasets import fashionmnist
from torch_concepts.data.datasets.fashionmnist import ColorFashionMNISTDataset

N = 20
GREY = {True: 0.25, False: 0.75}  # train and test images told apart by their intensity
LOW_RED = {'red': range(5), 'green': range(5, 10)}
LOW_GREEN = {'red': range(5, 10), 'green': range(5)}


@pytest.fixture(autouse=True)
def fake_fashion_mnist(monkeypatch):
    monkeypatch.setattr(fashionmnist, "load_fashion_mnist",
                        lambda root, train=True: (torch.full((N, 28, 28), GREY[train]), torch.arange(N) % 10))


def _tints(dataset):
    """The channel each served image is drawn in, checking the other two are black."""
    x = torch.stack([dataset[i]["inputs"]["x"] for i in range(len(dataset))])
    lit = x.flatten(2).amax(-1) > 0
    assert (lit.sum(1) == 1).all()
    return lit.int().argmax(1)


@pytest.mark.parametrize("coloring", [LOW_RED, MappingProxyType(LOW_RED)])  # any mapping, as Hydra's
def test_colour_follows_the_class_map(tmp_path, coloring):
    dataset = ColorFashionMNISTDataset(root=str(tmp_path), colors=('green', 'red'), coloring=coloring)
    clothing, color = (dataset.concepts.tensor[:, dataset.concept_names.index(c)].long()
                       for c in ("clothing", "color"))
    assert (color == (clothing < 5).long()).all()          # index into colors: red is 1
    assert (_tints(dataset) == torch.where(clothing < 5, 0, 1)).all()  # red channel 0, green 1
    assert dataset.processed_dir == ColorFashionMNISTDataset(
        root=str(tmp_path), colors=('green', 'red'), coloring=LOW_RED).processed_dir


def test_random_colours_are_seeded(tmp_path):
    def colours(seed):
        dataset = ColorFashionMNISTDataset(root=str(tmp_path), seed=seed)
        return dataset.concepts.tensor[:, dataset.concept_names.index("color")]
    assert torch.equal(colours(0), colours(0))
    assert not torch.equal(colours(0), colours(1))
    assert set(colours(0).tolist()) == {0, 1}


@pytest.mark.parametrize("kwargs, error, match", [
    (dict(colors=('red', 'purple')), ValueError, "unknown colors"),
    (dict(coloring={'red': range(5)}), ValueError, r"no colour to classes \[5, 6, 7, 8, 9\]"),
    (dict(coloring='blue'), TypeError, "'random' or a"),
])
def test_invalid_colouring_is_rejected(tmp_path, kwargs, error, match):
    with pytest.raises(error, match=match):
        ColorFashionMNISTDataset(root=str(tmp_path), **kwargs)


def test_datamodule_shifts_colours_on_the_test_images_only(tmp_path):
    dm = ColorFashionMNISTDataModule(root=str(tmp_path), coloring=LOW_RED, coloring_test=LOW_GREEN,
                                     val_size=0.25, batch_size=4)
    dm.setup()
    train, val, test = (set(s.indices) for s in (dm.trainset, dm.valset, dm.testset))
    assert (len(train), len(val), len(test)) == (15, 5, N) and not train & val
    for split, train_images, low_colour in ((dm.trainset, True, 0), (dm.testset, False, 1)):
        x = torch.stack([split[i]["inputs"]["x"] for i in range(len(split))])
        assert torch.allclose(x.amax((1, 2, 3)), torch.tensor(GREY[train_images]))
        column = dm.dataset.concept_names.index("clothing")
        clothing = torch.stack([split[i]["concepts"]["c"][column] for i in range(len(split))])
        assert (_tints(split) == torch.where(clothing < 5, low_colour, 1 - low_colour)).all()
