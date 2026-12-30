"""Tests for CUBDataset and CUBDataModule, offline.

A tiny CUB-200-2011 is written in the real layout: the extracted archive
(``images/<NNN.Class_Name>/*.jpg``, the annotation text files, ``attributes/``,
``parts/``) and Koh et al.'s ``class_attr_data_10/{train,val,test}.pkl``, whose
entries carry the absolute image paths of the cluster they were made on.
Downloads are replaced by fakes serving those files.
"""
import inspect
import os
import pickle
import sys
import tarfile

import pytest
import torch
from PIL import Image

from torch_concepts.data.datamodules.cub import CUBDataModule
from torch_concepts.data.datasets import cub
from torch_concepts.data.datasets.cub import CUBDataset
from torch_concepts.data.utils import files_exist

CLUSTER = "/juice/scr/scr102/scr/thaonguyen/CUB_supervision/datasets/"
SAMPLES = [  # (native split, image under images/, class index), in pickle order
    ("train", "001.Black_footed_Albatross/Black_Footed_Albatross_0001_1.jpg", 0),
    ("train", "002.Laysan_Albatross/Laysan_Albatross_0002_2.jpg", 1),
    ("val", "001.Black_footed_Albatross/Black_Footed_Albatross_0003_3.jpg", 0),
    ("test", "200.Common_Yellowthroat/Common_Yellowthroat_0004_4.jpg", 199),
    ("test", "002.Laysan_Albatross/Laysan_Albatross_0005_5.jpg", 1),
]
N_ATTRS = 112
TEXT_FILES = ("attributes.txt", "bounding_boxes.txt", "classes.txt",
              "image_class_labels.txt", "images.txt", "train_test_split.txt")


def _attributes(k):
    return [int((j + k) % 3 == 0) for j in range(N_ATTRS)]


def _level(k):
    return 40 * k + 20  # sample k is uniformly this grey


def _write_tree(folder, mode="RGB"):
    """The content of CUB_200_2011.tgz: images and the (unread) annotation files."""
    for k, (_, image, _) in enumerate(SAMPLES):
        path = os.path.join(folder, "images", image)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.new("RGB", (12, 9), (_level(k),) * 3).convert(mode).save(path, format="JPEG")
    for name in ("attributes", "parts"):
        os.makedirs(os.path.join(folder, name), exist_ok=True)
    for name in TEXT_FILES:
        with open(os.path.join(folder, name), "w") as f:
            f.write("1 1\n")


def _pickle_entries(split, image_path=lambda image: CLUSTER + "CUB_200_2011/images/" + image):
    return [{"id": k + 1, "img_path": image_path(image), "class_label": label,
             "attribute_label": _attributes(k), "attribute_certainty": [4] * N_ATTRS,
             "uncertain_attribute_label": [1.0] * N_ATTRS}
            for k, (s, image, label) in enumerate(SAMPLES) if s == split]


def _write_pickles(folder, **kwargs):
    os.makedirs(folder, exist_ok=True)
    for split in ("train", "val", "test"):
        with open(os.path.join(folder, f"{split}.pkl"), "wb") as f:
            pickle.dump(_pickle_entries(split, **kwargs), f)


def _fake_cub(root, mode="RGB", **kwargs):
    _write_tree(root, mode)
    _write_pickles(os.path.join(root, "class_attr_data_10"), **kwargs)
    return str(root)


def _grey(level, size):
    return torch.full((3, size, size), level / 255)


class MeanStd(torch.nn.Module):
    """A deterministic stand-in backbone: the mean and spread of each image."""
    filename = "mean_std.pt"

    def forward(self, x):
        x = x.flatten(1)
        return torch.stack([x.mean(1), x.std(1)], 1)


@pytest.fixture(autouse=True)
def _reset_default_splitter():
    """CUBDataModule's default NativeSplitter() is a single shared instance (see
    test_each_datamodule_gets_its_own_native_split): keep tests independent."""
    default = inspect.signature(CUBDataModule.__init__).parameters["splitter"].default
    default.reset()
    yield
    default.reset()


# Build ------------------------------------------------------------------------------

def test_build_reads_the_pickles_in_split_order(tmp_path):
    ds = CUBDataset(root=_fake_cub(tmp_path), image_size=8)
    assert len(ds) == len(SAMPLES)
    for k, (_, image, label) in enumerate(SAMPLES):
        path = os.path.join(str(tmp_path), "images", image)
        assert ds.input_data[k] == path
        assert ds.concepts.tensor[k].tolist() == _attributes(k) + [label]
        assert ds.data[k] == {"img_path": path, "class_label": label}
        # the class index names the species of the image's folder, NNN.Species
        assert ds.annotations.get_label_state("class", label) == image.split("/")[0][4:]
    assert ds.annotations.concept("class").cardinality == 200


@pytest.mark.parametrize("image_path", [
    lambda image: CLUSTER + "CUB_200_2011/images/" + image,
    lambda image: "/home/someone/data/CUB_200_2011/images/" + image,
    lambda image: CLUSTER + "images/" + image,
], ids=["koh-cluster", "other-machine", "cluster-without-CUB_200_2011"])
def test_pickled_image_paths_point_into_root(tmp_path, image_path):
    ds = CUBDataset(root=_fake_cub(tmp_path, image_path=image_path), image_size=4)
    for k, (_, image, _) in enumerate(SAMPLES):
        assert os.path.samefile(ds.input_data[k], tmp_path / "images" / image)
        assert torch.allclose(ds[k]["inputs"]["x"], _grey(_level(k), 4), atol=3 / 255)


@pytest.mark.parametrize("mode", ["RGB", "L", "CMYK"])
def test_getitem_serves_three_channel_images_of_image_size(tmp_path, mode):
    """CUB holds some greyscale JPEGs: every image comes out RGB."""
    ds = CUBDataset(root=_fake_cub(tmp_path, mode=mode), image_size=5)
    x = ds[3]["inputs"]["x"]
    assert ds.shape == (len(SAMPLES), 3, 5, 5)
    if mode != "CMYK":  # PIL's naive CMYK->RGB does not round-trip a grey
        assert torch.allclose(x, _grey(_level(3), 5), atol=3 / 255)


@pytest.mark.parametrize("bad_entries", [
    lambda entries: [{**entries[0], "attribute_label": _attributes(0)[:-1]}] + entries[1:],
    lambda entries: [{**e, "attribute_label": e["attribute_label"][:-1]} for e in entries],
    lambda entries: [{k: v for k, v in entries[0].items() if k != "class_label"}] + entries[1:],
], ids=["one-short-attribute-vector", "all-short-attribute-vectors", "no-class-label"])
def test_malformed_pickle_is_rejected(tmp_path, bad_entries):
    root = _fake_cub(tmp_path)
    path = tmp_path / "class_attr_data_10" / "train.pkl"
    path.write_bytes(pickle.dumps(bad_entries(pickle.loads(path.read_bytes()))))
    with pytest.raises((ValueError, KeyError)):
        CUBDataset(root=root)


def test_concept_subset_keeps_the_named_columns(tmp_path):
    names = [cub.SELECTED_CONCEPT_NAMES[5], "class", cub.SELECTED_CONCEPT_NAMES[0]]
    ds = CUBDataset(root=_fake_cub(tmp_path), concept_subset=names)
    assert ds.concept_names == [names[0], names[2], "class"]  # binary first, then categorical
    for k, (_, _, label) in enumerate(SAMPLES):
        assert ds.concepts.tensor[k].tolist() == [_attributes(k)[5], _attributes(k)[0], label]


# Native split -----------------------------------------------------------------------

@pytest.mark.parametrize("split", ["train", "val", "test", "TEST"])
def test_split_keeps_only_its_partition(tmp_path, split):
    ds = CUBDataset(root=_fake_cub(tmp_path), split=split, image_size=4)
    keep = [k for k, (s, _, _) in enumerate(SAMPLES) if s == split.lower()]
    assert ds.input_data == [os.path.join(str(tmp_path), "images", SAMPLES[k][1]) for k in keep]
    assert ds.concepts.tensor.tolist() == [_attributes(k) + [SAMPLES[k][2]] for k in keep]
    assert [d["class_label"] for d in ds.data] == [SAMPLES[k][2] for k in keep]
    assert torch.allclose(ds[0]["inputs"]["x"], _grey(_level(keep[0]), 4), atol=3 / 255)


@pytest.mark.parametrize("split", ["valid", "all"])
def test_unknown_split_is_rejected(tmp_path, split):
    with pytest.raises(ValueError, match="split must be one of"):
        CUBDataset(root=_fake_cub(tmp_path), split=split)


def test_build_is_cached_per_image_size_and_split(tmp_path, monkeypatch):
    builds, build = [], CUBDataset.build
    monkeypatch.setattr(CUBDataset, "build",
                        lambda self: (builds.append((self.image_size, self.split)), build(self)))
    root = _fake_cub(tmp_path)
    configs = [(224, None), (224, None), (8, None), (224, "train"), (8, None)]
    datasets = [CUBDataset(root=root, image_size=size, split=split) for size, split in configs]
    assert builds == [(224, None), (8, None), (224, "train")]
    assert len({ds.processed_dir for ds in datasets}) == 3
    assert datasets[1].input_data == datasets[0].input_data == datasets[2].input_data


def test_default_root_is_under_the_data_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cub, "DATA_ROOT", str(tmp_path))
    _fake_cub(tmp_path / "cub")
    ds = CUBDataset()
    assert ds.processed_dir.startswith(str(tmp_path / "cub"))
    assert os.path.samefile(ds.input_data[0], tmp_path / "cub" / "images" / SAMPLES[0][1])


@pytest.mark.parametrize("downloaded", [False, True], ids=["raw-present", "downloaded"])
def test_root_with_tilde(tmp_path, monkeypatch, downloaded, fake_download):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")  # a literal "~" folder would land here
    if not downloaded:
        _fake_cub(tmp_path / "cub")
    ds = CUBDataset(root="~/cub", image_size=4)
    assert ds[0]["inputs"]["x"].shape == (3, 4, 4)
    assert (tmp_path / "cub" / "images").is_dir() and not (tmp_path / "cwd" / "~").exists()


def test_getitem_without_torchvision_says_how_to_install_it(tmp_path, monkeypatch):
    ds = CUBDataset(root=_fake_cub(tmp_path))
    monkeypatch.setitem(sys.modules, "torchvision", None)
    with pytest.raises(ImportError, match="pip install torchvision"):
        ds[0]


# Download --------------------------------------------------------------------------

@pytest.fixture
def fake_download(tmp_path, monkeypatch):
    """Serves the pickles and CUB_200_2011.tgz (whose files sit in a CUB_200_2011/
    folder) from a local copy; returns the URLs requested."""
    archive = tmp_path / "server" / "CUB_200_2011"
    _write_tree(archive)
    calls = []

    def download_url(url, folder):
        calls.append(url)
        os.makedirs(folder, exist_ok=True)
        name = url.rpartition("/")[2].split("?")[0]
        path = os.path.join(folder, name)
        if name.endswith(".pkl"):
            with open(path, "wb") as f:
                pickle.dump(_pickle_entries(name[:-4]), f)
        else:
            with tarfile.open(path, "w:gz") as tar:
                tar.add(archive, arcname="CUB_200_2011")
        return path

    monkeypatch.setattr(cub, "download_url", download_url)
    return calls


def test_download_unpacks_the_archive_into_root(tmp_path, fake_download):
    root = tmp_path / "cub"
    (root / "images" / "stale").mkdir(parents=True)  # left by an older copy: replaced
    (root / "classes.txt").write_text("stale")
    ds = CUBDataset(root=str(root), image_size=4)

    assert [url.rpartition("/")[2] for url in fake_download] == [
        "train.pkl", "val.pkl", "test.pkl", "CUB_200_2011.tgz?download=1"]
    assert files_exist(ds.raw_paths)
    assert sorted(os.listdir(root)) == sorted(
        ["attributes", "class_attr_data_10", "images", "parts", *TEXT_FILES, ds.config_id, "catalogue.json"])
    assert not (root / "images" / "stale").exists()
    assert (root / "classes.txt").read_text() == "1 1\n"
    for k in range(len(SAMPLES)):
        assert torch.allclose(ds[k]["inputs"]["x"], _grey(_level(k), 4), atol=3 / 255)


def test_download_keeps_pickles_already_there(tmp_path, fake_download):
    root = tmp_path / "cub"
    _write_pickles(root / "class_attr_data_10")
    ds = CUBDataset(root=str(root))
    assert len(fake_download) == 1 and "CUB_200_2011.tgz" in fake_download[0]
    assert len(ds) == len(SAMPLES)


def test_download_fills_an_empty_pickle_folder(tmp_path, fake_download):
    (tmp_path / "cub" / "class_attr_data_10").mkdir(parents=True)
    assert len(CUBDataset(root=str(tmp_path / "cub"))) == len(SAMPLES)


# DataModule ------------------------------------------------------------------------

def test_datamodule_serves_the_native_partition(tmp_path):
    dm = CUBDataModule(root=_fake_cub(tmp_path), image_size=6, batch_size=2)
    dm.setup()
    assert (dm.trainset.indices, dm.valset.indices, dm.testset.indices) == ([0, 1], [2], [3, 4])
    batch = next(iter(dm.test_dataloader()))
    assert batch["inputs"]["x"].shape == (2, 3, 6, 6)
    assert batch["concepts"]["c"].tensor[:, -1].tolist() == [199, 1]

    dm.precompute_embeddings(MeanStd())  # images are uniform: their mean, little spread
    x = next(iter(dm.test_dataloader()))["inputs"]["x"]
    assert torch.allclose(x[:, 0], torch.tensor([_level(3), _level(4)]) / 255, atol=3 / 255)


def test_max_samples_keeps_rows_class_labels_and_images_aligned(tmp_path):
    root = _fake_cub(tmp_path)
    dm, again = (CUBDataModule(root=root, image_size=4, splitter=None, max_samples=3,
                               val_size=1, test_size=1, seed=1) for _ in range(2))
    dm.setup()
    assert (dm.train_len, dm.val_len, dm.test_len) == (1, 1, 1)
    ds = dm.dataset
    assert again.dataset.input_data == ds.input_data != [ds.input_data[0]] * 3
    for i, path in enumerate(ds.input_data):
        k = next(k for k, (_, image, _) in enumerate(SAMPLES) if path.endswith(image))
        assert ds.data[i] == {"img_path": path, "class_label": SAMPLES[k][2]}
        assert ds.concepts.tensor[i].tolist() == _attributes(k) + [SAMPLES[k][2]]
        assert torch.allclose(ds[i]["inputs"]["x"], _grey(_level(k), 4), atol=3 / 255)


def test_each_datamodule_gets_its_own_native_split(tmp_path):
    CUBDataModule(root=_fake_cub(tmp_path / "a")).setup()
    root = _fake_cub(tmp_path / "b")  # the same images, all in the test split
    everything = [e for split in ("train", "val", "test") for e in _pickle_entries(split)]
    for split, entries in (("train", []), ("val", []), ("test", everything)):
        (tmp_path / "b" / "class_attr_data_10" / f"{split}.pkl").write_bytes(pickle.dumps(entries))
    dm = CUBDataModule(root=root)
    dm.setup()
    assert (dm.train_len, dm.val_len, dm.test_len) == (None, None, len(SAMPLES))
