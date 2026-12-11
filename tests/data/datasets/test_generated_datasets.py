"""Datasets generated on first use: by default in a folder of the cache, with nothing to download."""
import os

import pytest

from torch_concepts.data.datasets import categorical_toy_dag, pendulum, toy, wear

GENERATED = {  # name: (module, dataset built with the given keyword arguments, folder in the cache)
    "ToyDataset": (toy, lambda **kw: toy.ToyDataset("xor", n_gen=10, **kw), "xor"),
    "ToyDAGDataset": (categorical_toy_dag, lambda **kw: categorical_toy_dag.ToyDAGDataset(
        variables=["a"], cardinalities={"a": 2}, dag=[], conditional_probs=None, n_gen=10,
        autoencoder_kwargs={"latent_dim": 2, "epochs": 1}, **kw), "toy_dag"),
    "PendulumDataset": (pendulum, lambda **kw: pendulum.PendulumDataset(n_theta=2, n_phi=2, **kw), "pendulum"),
    "WearDataset": (wear, lambda **kw: wear.WearDataset(n_gen=3, n_steps=2, **kw), "wear"),
}


@pytest.mark.parametrize("name", GENERATED)
def test_without_a_root_the_data_goes_to_a_folder_of_the_cache(name, monkeypatch, tmp_path):
    module, build, folder = GENERATED[name]
    monkeypatch.setattr(module, "DATA_ROOT", str(tmp_path))
    dataset = build()

    assert dataset.root_dir == os.path.join(str(tmp_path), folder)
    assert all(os.path.isfile(path) for path in dataset.processed_paths)


@pytest.mark.parametrize("name", GENERATED)
def test_generated_data_needs_no_download(name, tmp_path):
    dataset = GENERATED[name][1](root=str(tmp_path))
    before = sorted(os.listdir(tmp_path))
    dataset.maybe_download()
    assert sorted(os.listdir(tmp_path)) == before
