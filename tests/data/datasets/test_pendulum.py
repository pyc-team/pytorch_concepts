"""PendulumDataset: rendered pendulum scenes, loaded from a list of image files."""
import math

import pytest
import torch

from torch_concepts.data.datamodules.pendulum import PendulumDataModule
from torch_concepts.data.datasets.pendulum import PendulumDataset

SIZE = dict(n_theta=3, n_phi=3)   # phi = 60, 100, 140: the vertical light (100) is left out


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("pendulum"))
    PendulumDataset(root=root, **SIZE)   # rendered once, reloaded by each test
    return root


class MeanStd(torch.nn.Module):
    filename = "mean_std.pt"

    def forward(self, x):
        x = x.flatten(1).float()
        return torch.stack([x.mean(1), x.std(1)], 1)


def _angles_match_their_files(dataset):
    """Each image file is named after its angles: a_<theta>_<phi>.png, in units of pi / 200."""
    theta, phi = (dataset.concepts[[name]].tensor[:, 0] for name in ("theta", "phi"))
    named = torch.tensor([[float(a) for a in name[2:-4].split("_")] for name in dataset.input_data])
    return torch.allclose(torch.stack([theta, phi], 1), named * math.pi / 200, atol=1e-3)


def test_concepts_describe_the_scene(root):
    dataset = PendulumDataset(root=root, **SIZE)
    theta, phi, x = (dataset.concepts[[name]].tensor[:, 0] for name in ("theta", "phi", "pendulum_x"))

    assert len(dataset) == 6
    assert not torch.isclose(phi, torch.tensor(math.pi / 2)).any()
    assert torch.allclose(x, 10 + 8 * torch.sin(theta))
    assert _angles_match_their_files(dataset)


def test_each_image_shows_its_scene(root):
    dataset = PendulumDataset(root=root, **SIZE)
    images = torch.stack([dataset[i]["inputs"]["x"] for i in range(len(dataset))])
    theta, phi = (dataset.concepts[[name]].tensor[:, 0] for name in ("theta", "phi"))
    # theta = -pi and pi put the pendulum in the same place
    scenes = torch.stack([theta.sin(), theta.cos(), phi], 1).round(decimals=3).tolist()

    assert images.shape == dataset.shape == (6, *dataset.n_features) and dataset.n_features[0] == 3
    assert 0 <= images.min() and images.max() <= 1
    first = {}
    for scene, image in zip(map(tuple, scenes), images):
        assert torch.equal(first.setdefault(scene, image), image)
    assert len({image.numpy().tobytes() for image in images}) == len(first) == 4
    dataset.precompute_embeddings(MeanStd(), cache=False)
    assert dataset.n_features == (2,) and dataset.shape == (6, 2)
    assert torch.allclose(dataset[0]["inputs"]["x"], MeanStd()(images[:1])[0])


def test_subsampled_file_list_keeps_images_and_concepts_together(root):
    dm = PendulumDataModule(root=root, max_samples=4, seed=0, val_size=1, test_size=1, batch_size=2, **SIZE)

    assert isinstance(dm.dataset.input_data, list) and len(dm.dataset) == 4
    assert _angles_match_their_files(dm.dataset)
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    assert batch["inputs"]["x"].shape == (2, *dm.dataset.n_features)
