"""DSpritesRegressionDataset: per-shape formula targets, on a small fake dSprites archive."""
import os
import urllib.request

import numpy as np
import pytest
import torch

from torch_concepts.data.datasets import dsprites_regression
from torch_concepts.data.datasets.dsprites_regression import DSpritesRegressionDataset

FORMULAS = {"square": "x_position + scale", "circle": "2 * orientation", "heart": "y_position - scale"}


def _fake_dsprites(root, n=30):
    """latents_values columns: color, shape (1-3), scale, orientation, x_position, y_position."""
    rng = np.random.default_rng(0)
    latents = np.column_stack([np.ones(n), np.arange(n) % 3 + 1, rng.random((n, 4))])
    np.savez(os.path.join(root, "dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"),
             imgs=rng.integers(0, 2, (n, 64, 64), dtype=np.uint8), latents_values=latents)


@pytest.fixture
def root(tmp_path):
    _fake_dsprites(str(tmp_path))
    return str(tmp_path)


class MeanStd(torch.nn.Module):
    filename = "mean_std.pt"

    def forward(self, x):
        x = x.flatten(1).float()
        return torch.stack([x.mean(1), x.std(1)], 1)


def test_target_applies_the_formula_of_each_shape(root):
    dataset = DSpritesRegressionDataset(FORMULAS, root=root)
    column = {name: dataset.concepts[[name]].tensor[:, 0] for name in dataset.concept_names}
    shape = column["shape"]
    expected = torch.where(shape == 1, column["x_position"] + column["scale"],
                           torch.where(shape == 2, 2 * column["orientation"], column["y_position"] - column["scale"]))

    assert set(shape.tolist()) == {1.0, 2.0, 3.0}
    assert torch.allclose(column["target"], expected)


@pytest.mark.parametrize("formulas, match", [
    ({"square": "scale", "circle": "scale"}, "Missing formula for shape 'heart'"),
    ({**FORMULAS, "heart": "2 * size"}, "unknown variable 'size'"),
])
def test_formulas_must_cover_every_shape_with_known_concepts(formulas, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        DSpritesRegressionDataset(formulas, root=str(tmp_path))


def test_images_are_served_on_three_channels_until_embeddings_replace_them(root):
    dataset = DSpritesRegressionDataset(FORMULAS, root=root)
    x = dataset[4]["inputs"]["x"]

    assert dataset.n_features == x.shape == (3, 64, 64) and dataset.shape == (30, 3, 64, 64)
    assert all(torch.equal(channel, dataset.input_data[4].float()) for channel in x)
    dataset.precompute_embeddings(MeanStd(), cache=False)
    assert dataset.n_features == (2,) and dataset.shape == (30, 2)


def test_missing_archive_is_downloaded_once_to_the_cache_folder(monkeypatch, tmp_path):
    urls = []

    def urlretrieve(url, path):
        urls.append(url)
        _fake_dsprites(os.path.dirname(path))

    monkeypatch.setattr(urllib.request, "urlretrieve", urlretrieve)
    monkeypatch.setattr(dsprites_regression, "DATA_ROOT", str(tmp_path))
    dataset = DSpritesRegressionDataset(FORMULAS)
    DSpritesRegressionDataset({**FORMULAS, "heart": "scale"})   # another configuration, same archive

    assert dataset.root_dir == os.path.join(str(tmp_path), "dsprites_regression")
    assert len(urls) == 1 and urls[0].endswith(dataset.raw_filenames[0])
    assert len(dataset) == 30
