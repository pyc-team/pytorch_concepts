"""The caching contract of datasets: each constructor argument either keys the
cache (``cache_keys``) or is declared not to (``cache_ignore``), so a new dataset,
or a new argument, cannot silently reuse data built with other values.

Kept out of ``tests/data``, which the default test run skips, so that it always runs.
"""
import importlib
import inspect
import json
import os
import pkgutil
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
import torch

from torch_concepts.annotations import Annotations
from torch_concepts.data.base.dataset import ConceptDataset, _cache_contract_problems, _canonical
from torch_concepts.data.datasets.bnlearn import BnLearnDataset
from torch_concepts.data.datasets.categorical_toy_dag import ToyDAGDataset
from torch_concepts.data.datasets.colormnist import ColorMNISTDataset
from torch_concepts.data.datasets.fashionmnist import ColorFashionMNISTDataset
from torch_concepts.data.datasets.dsprites_regression import DSpritesRegressionDataset
from torch_concepts.data.datasets.mnist import (
    MNISTAdditionDataset, MNISTArithmeticDataset, MNISTEvenOddDataset)
from torch_concepts.data.datasets.pendulum import PendulumDataset
from torch_concepts.data.datasets.toy import ToyDataset
from torch_concepts.data.datasets.wear import WearDataset
from torch_concepts.data.preprocessing.autoencoder import extract_embs_from_autoencoder
from torch_concepts.data.utils import concat_datasets


def _dataset_classes():
    """Every ConceptDataset subclass of the library, including any in a module of
    ``torch_concepts.data.datasets`` that is not exported yet."""
    package = importlib.import_module("torch_concepts.data.datasets")
    for module in pkgutil.iter_modules(package.__path__):
        if not module.name.startswith("TODO_"):
            importlib.import_module(f"{package.__name__}.{module.name}")
    found, stack = set(), [ConceptDataset]
    while stack:
        for subclass in stack.pop().__subclasses__():
            if subclass not in found and subclass.__module__.startswith("torch_concepts."):
                found.add(subclass)
                stack.append(subclass)
    return sorted(found, key=lambda c: c.__name__)


DATASETS = _dataset_classes()


def test_datasets_are_found():
    names = {c.__name__ for c in DATASETS}
    assert {"CelebADataset", "ToyDataset", "BnLearnDataset"} <= names


@pytest.mark.parametrize("cls", DATASETS, ids=lambda c: c.__name__)
def test_every_constructor_argument_is_classified(cls):
    assert _cache_contract_problems(cls) == []


def test_unclassified_argument_warns_at_definition():
    with pytest.warns(UserWarning, match=r"\['n_gen'\] are in neither cache_keys nor cache_ignore"):
        class Forgot(ConceptDataset):
            cache_keys = ("seed",)

            def __init__(self, root, seed, n_gen):
                pass


def test_misspelled_key_warns_at_definition():
    with pytest.warns(UserWarning) as record:  # also warns that `seed` is unclassified
        class Misspelled(ConceptDataset):
            cache_keys = ("sed",)

            def __init__(self, root, seed):
                pass
    assert any("name ['sed'], which its constructor does not take" in str(w.message)
               for w in record)


class Noise(ConceptDataset):
    """Four random numbers drawn from ``seed``; counts its builds."""
    cache_keys = ("seed",)
    builds = 0

    def __init__(self, root, seed=0, concept_subset=None):
        self.root, self.seed = root, seed
        x = self.load()
        self.seed = "overwritten"  # what a dataset does to its attributes must not move its cache
        super().__init__(
            input_data=x, concepts=(x > 0).long(),
            annotations=Annotations(labels=["positive"], cardinalities=[1], types=["binary"]),
            concept_names_subset=concept_subset,
        )

    @property
    def raw_filenames(self):
        return []

    @property
    def processed_filenames(self):
        return ["x.pt"]

    def build(self):
        type(self).builds += 1
        generator = torch.Generator().manual_seed(self.seed)
        torch.save(torch.randn(4, 1, generator=generator), self.processed_paths[0])

    def load_raw(self):
        self.maybe_build()
        return torch.load(self.processed_paths[0])


def test_each_configuration_has_its_own_folder(tmp_path):
    Noise.builds = 0
    first, other, again = (Noise(str(tmp_path), seed) for seed in (0, 1, 0))
    assert first.processed_dir != other.processed_dir
    assert not torch.equal(first.input_data, other.input_data)
    assert again.processed_dir == first.processed_dir
    assert torch.equal(again.input_data, first.input_data)
    assert Noise.builds == 2


def test_key_is_fixed_at_construction(tmp_path):
    dataset = Noise(str(tmp_path), seed=3)
    assert dataset.build_config == {"seed": 3}
    assert os.path.isfile(os.path.join(dataset.processed_dir, "x.pt"))


def test_catalogue_lists_every_configuration(tmp_path):
    for seed in (0, 1):
        Noise(str(tmp_path), seed)
    with open(tmp_path / "catalogue.json") as f:
        catalogue = json.load(f)
    assert sorted(entry["args"]["seed"] for entry in catalogue.values()) == [0, 1]
    for folder, entry in catalogue.items():
        with open(tmp_path / folder / "config.json") as f:
            assert json.load(f) == entry


def test_interrupted_build_is_redone(tmp_path, monkeypatch):
    def interrupted(self):
        torch.save(torch.zeros(1), self.processed_paths[0])  # stands for a half-written file
        raise KeyboardInterrupt
    with monkeypatch.context() as patch:
        patch.setattr(Noise, "build", interrupted)
        with pytest.raises(KeyboardInterrupt):
            Noise(str(tmp_path))
    assert Noise(str(tmp_path)).input_data.shape == (4, 1)


def test_subclass_passing_arguments_on_keys_them(tmp_path):
    class PassesOn(Noise):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
    assert PassesOn(str(tmp_path), seed=3).build_config == {"seed": 3}


def test_concatenated_datasets_have_their_own_key(tmp_path):
    parts = [Noise(str(tmp_path), seed) for seed in (0, 1)]
    merged = concat_datasets(*parts)
    assert merged.build_config == {"parts": [{"seed": 0}, {"seed": 1}]}
    assert merged.config_id not in {part.config_id for part in parts}


def test_key_values_have_a_stable_text_form():
    assert _canonical({"b", "a"}) == ["a", "b"]  # not the order of this process's set
    assert _canonical(MappingProxyType({"a": range(2)})) == {"a": [0, 1]}  # any mapping, sequence
    with pytest.raises(TypeError, match="no stable"):
        _canonical(object())


def test_functions_are_keyed_by_their_code():
    def double(x):
        return 2 * x
    key = _canonical(double)
    assert key == _canonical(double) and key.startswith(f"{__name__}.")
    namespace = {}
    exec("def double(x):\n    return 3 * x", namespace)  # same name, other code, no source file
    with pytest.raises(TypeError, match="no source code"):
        _canonical(namespace["double"])

    def double(x):  # redefined: another body under the same name
        return x + x
    assert _canonical(double) != key


# Same cache_keys, same data ----------------------------------------------------------
# The cache reuses the first data built for a set of cache_keys, so a build must not
# depend on anything else: each dataset taking a `root` is either built twice below,
# offline, or processed from fixed raw files that need a download.

FIXED_RAW_FILES = {"AWA2Dataset", "CBISDDSMDataset", "CUBDataset", "CelebADataset",
                   "HAM10000Dataset", "PneumothoraxDataset", "UniRefSwissProtDataset"}


def _fake_mnist(root, n=40, name="MNIST"):
    """Small MNIST files where torchvision looks for them, so it downloads nothing."""
    raw = os.path.join(root, name, "raw")
    os.makedirs(raw)
    rng = np.random.default_rng(0)
    for split in ("train", "t10k"):
        with open(os.path.join(raw, f"{split}-images-idx3-ubyte"), "wb") as f:
            f.write(np.array([2051, n, 28, 28], dtype=">i4").tobytes()
                    + rng.integers(0, 256, (n, 28, 28), dtype=np.uint8).tobytes())
        with open(os.path.join(raw, f"{split}-labels-idx1-ubyte"), "wb") as f:
            f.write(np.array([2049, n], dtype=">i4").tobytes()
                    + (np.arange(n) % 10).astype(np.uint8).tobytes())


def _fake_dsprites(root, n=30):
    rng = np.random.default_rng(0)
    latents = np.column_stack([np.ones(n), rng.integers(1, 4, n), rng.random((n, 4))])
    np.savez(os.path.join(root, "dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"),
             imgs=rng.integers(0, 2, (n, 64, 64), dtype=np.uint8), latents_values=latents)


def _tiny_network(root):
    """A two-variable Bayesian network, read from `root` instead of downloaded."""
    pytest.importorskip("bnlearn")
    with open(os.path.join(root, "tiny.bif"), "w") as f:
        f.write("network tiny {\n}\n"
                "variable rain {\n  type discrete [ 2 ] { no, yes };\n}\n"
                "variable wet {\n  type discrete [ 2 ] { no, yes };\n}\n"
                "probability ( rain ) {\n  table 0.7, 0.3;\n}\n"
                "probability ( wet | rain ) {\n  (no) 0.9, 0.1;\n  (yes) 0.2, 0.8;\n}\n")


AUTOENCODER = {"latent_dim": 3, "epochs": 2}
SHAPES = ("square", "circle", "heart")
BUILD_TWICE = {  # name: (prepare the root, build configuration k = 0 or 1 in it)
    "ToyDataset": (None, lambda root, k: ToyDataset("xor", root=root, n_gen=60, seed=k)),
    "ToyDAGDataset": (None, lambda root, k: ToyDAGDataset(
        variables=["a", "b", "c"], cardinalities={"a": 2, "b": 3, "c": 2},
        dag=[("a", "b"), ("b", "c")], conditional_probs=None,  # drawn from the seed
        root=root, n_gen=60, seed=k, autoencoder_kwargs=AUTOENCODER)),
    "BnLearnDataset": (_tiny_network, lambda root, k: BnLearnDataset(
        "tiny", root=root, n_gen=60, seed=k, autoencoder_kwargs=AUTOENCODER)),
    "PendulumDataset": (None, lambda root, k: PendulumDataset(root=root, n_theta=3 + k, n_phi=3)),
    "WearDataset": (None, lambda root, k: WearDataset(root=root, n_gen=10, seed=k)),
    "MNISTArithmeticDataset": (_fake_mnist, lambda root, k: MNISTArithmeticDataset(root=root, train=bool(k))),
    "ColorMNISTDataset": (_fake_mnist, lambda root, k: ColorMNISTDataset(root=root, train=False, seed=k)),
    "ColorFashionMNISTDataset": (lambda root: _fake_mnist(root, name="FashionMNIST"),
                                 lambda root, k: ColorFashionMNISTDataset(root=root, train=False, seed=k)),
    "MNISTEvenOddDataset": (_fake_mnist, lambda root, k: MNISTEvenOddDataset(root=root, train=bool(k))),
    "MNISTAdditionDataset": (_fake_mnist, lambda root, k: MNISTAdditionDataset(root=root, train=bool(k))),
    "DSpritesRegressionDataset": (_fake_dsprites, lambda root, k: DSpritesRegressionDataset(
        {shape: f"x_position + {k + 1} * scale" for shape in SHAPES}, root=root)),
}


def test_every_cached_dataset_is_built_twice_or_has_fixed_raw_files():
    cached = {c.__name__ for c in DATASETS if "root" in inspect.signature(c.__init__).parameters}
    unchecked = cached - set(BUILD_TWICE) - FIXED_RAW_FILES
    assert not unchecked, (
        f"{sorted(unchecked)}: add small offline arguments to BUILD_TWICE, to check that "
        "the same cache_keys build the same data, or list them in FIXED_RAW_FILES if "
        "they are processed, without randomness, from files that need a download."
    )
    assert (set(BUILD_TWICE) | FIXED_RAW_FILES) <= cached, "a listed dataset no longer exists"


def _served_inputs(dataset):
    return torch.stack([dataset[i]["inputs"]["x"] for i in range(len(dataset))])


class MeanStd(torch.nn.Module):
    """A deterministic stand-in backbone: the mean and spread of each input."""
    filename = "mean_std.pt"

    def forward(self, x):
        x = x.flatten(1).float()
        return torch.stack([x.mean(1), x.std(1)], 1)


@pytest.mark.parametrize("name", sorted(BUILD_TWICE))
def test_same_cache_keys_build_the_same_data(name, tmp_path):
    """Configuration A built alone must match A built in a root shared with
    configuration B, before and after B: data and embeddings."""
    prepare, build = BUILD_TWICE[name]
    alone, shared = str(tmp_path / "alone"), str(tmp_path / "shared")
    datasets = []
    for root, k in ((alone, 0), (shared, 0), (shared, 1), (shared, 0)):
        if not os.path.isdir(root):
            os.makedirs(root)
            if prepare is not None:
                prepare(root)
        dataset = build(root, k)
        inputs = _served_inputs(dataset)
        dataset.precompute_embeddings(MeanStd())  # the last A reads them from the cache
        assert torch.allclose(_served_inputs(dataset), MeanStd()(inputs)), "embeddings of other inputs"
        datasets.append((dataset, inputs))
        np.random.rand(3), torch.rand(3)  # other code moving the global random state on
    (a, a_inputs), _, (b, _), _ = datasets
    assert b.config_id != a.config_id
    for again, again_inputs in datasets[1::2]:
        assert again.config_id == a.config_id
        assert torch.equal(again.concepts.tensor, a.concepts.tensor)
        assert torch.equal(again_inputs, a_inputs)


def test_seeded_autoencoder_is_reproducible_and_leaves_the_global_state():
    table = pd.DataFrame(np.random.default_rng(0).random((30, 5)))
    state = torch.get_rng_state()
    embeddings = extract_embs_from_autoencoder(table, AUTOENCODER, seed=1)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(extract_embs_from_autoencoder(table, AUTOENCODER, seed=1), embeddings)
