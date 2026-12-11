"""Tests for AWA2Dataset and AWA2DataModule, offline.

A tiny AwA2 is written in the real layout (``classes.txt``,
``predicate-matrix-binary.txt``, ..., ``Features/ResNet101/``, and
``JPEGImages/<class>/`` for each of the 50 classes, a few holding images);
downloads are replaced by fakes serving it as the official zip archives.
"""
import os
import random
import sys
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from torch_concepts.data.datamodules.awa2 import AWA2DataModule
from torch_concepts.data.datasets import awa2
from torch_concepts.data.datasets.awa2 import CLASS_NAMES, AWA2Dataset
from torch_concepts.data.utils import files_exist

PREDICATES = np.random.default_rng(0).integers(0, 2, (50, 85))
IMAGES = {  # class folder: image files (only .jpg, any case, are images)
    "antelope": ["antelope_10002.jpg", "antelope_10001.jpg", ".DS_Store"],
    "zebra": ["zebra_10001.jpg", "notes.txt"],
    "dolphin": ["dolphin_10001.JPG"],
    "giant+panda": ["giant+panda_10003.jpg", "giant+panda_10001.jpg", "giant+panda_10002.jpg"],
    "otter": ["otter_10001.jpg", "otter_10002.jpg"],
}
EXPECTED = sorted(f"{c}/{f}" for c, files in IMAGES.items() for f in files if f.lower().endswith(".jpg"))
BASE_FILES = ("classes.txt", "predicate-matrix-binary.txt", "predicate-matrix-continuous.txt",
              "predicates.txt", "trainclasses.txt", "testclasses.txt", "README-attributes.txt",
              "predicate-matrix.png")


def _level(rel):
    return 20 + 25 * EXPECTED.index(rel)  # each image is uniformly its own grey


def _fake_awa2(root, mode="RGB", predicates=PREDICATES):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "classes.txt"), "w") as f:  # "      1\tantelope", then a blank line
        f.writelines(f"{i + 1:7d}\t{name}\n" for i, name in enumerate(CLASS_NAMES))
        f.write("\n")
    np.savetxt(os.path.join(root, "predicate-matrix-binary.txt"), predicates, fmt="%d")
    for name in BASE_FILES[2:-1] + ("README-images.txt",):
        with open(os.path.join(root, name), "w") as f:
            f.write("unused\n")
    Image.new("RGB", (4, 4)).save(os.path.join(root, "predicate-matrix.png"))
    features = os.path.join(root, "Features", "ResNet101")
    os.makedirs(features)
    for name in ("features", "filenames", "labels"):
        open(os.path.join(features, f"AwA2-{name}.txt"), "w").close()
    for name in CLASS_NAMES + ["not_a_class"]:
        os.makedirs(os.path.join(root, "JPEGImages", name))
    for folder, files in {**IMAGES, "not_a_class": ["stray_1.jpg"]}.items():
        for name in files:
            path = os.path.join(root, "JPEGImages", folder, name)
            rel = f"{folder}/{name}"
            if rel in EXPECTED:
                Image.new("RGB", (10, 7), (_level(rel),) * 3).convert(mode).save(path, format="JPEG")
            else:
                open(path, "w").close()
    return str(root)


def _rel(path):
    return "/".join(path.split(os.sep)[-2:])


def _class_of(path):
    return CLASS_NAMES.index(os.path.basename(os.path.dirname(path)))


def _grey(level, size):
    return torch.full((3, size, size), level / 255)


class MeanStd(torch.nn.Module):
    """A deterministic stand-in backbone: the mean and spread of each image."""
    filename = "mean_std.pt"

    def forward(self, x):
        x = x.flatten(1)
        return torch.stack([x.mean(1), x.std(1)], 1)


# Build ------------------------------------------------------------------------------

def test_build_labels_each_image_with_its_class_attributes(tmp_path):
    ds = AWA2Dataset(root=_fake_awa2(tmp_path), image_size=8)
    assert [_rel(p) for p in ds.input_data] == EXPECTED  # not .txt/.DS_Store, nor unknown folders
    for i, path in enumerate(ds.input_data):
        assert os.path.isabs(path)
        label = _class_of(path)
        assert ds.concepts.tensor[i].tolist() == PREDICATES[label].tolist() + [label]
        assert ds.annotations.get_label_state("class", label) == os.path.basename(os.path.dirname(path))
        assert torch.allclose(ds[i]["inputs"]["x"], _grey(_level(EXPECTED[i]), 8), atol=3 / 255)


@pytest.mark.parametrize("scramble", [list.reverse, random.Random(0).shuffle], ids=["reversed", "shuffled"])
def test_rows_do_not_depend_on_the_filesystem_listing_order(tmp_path, monkeypatch, scramble):
    reference = AWA2Dataset(root=_fake_awa2(tmp_path / "a"))
    walk = os.walk

    def scrambled_walk(top, *args, **kwargs):
        entries = [(d, sub, list(files)) for d, sub, files in walk(top, *args, **kwargs)]
        for _, _, files in entries:
            scramble(files)
        scramble(entries)
        return iter(entries)

    monkeypatch.setattr(awa2.os, "walk", scrambled_walk)
    ds = AWA2Dataset(root=_fake_awa2(tmp_path / "b"))
    assert [_rel(p) for p in ds.input_data] == [_rel(p) for p in reference.input_data]
    assert torch.equal(ds.concepts.tensor, reference.concepts.tensor)


@pytest.mark.parametrize("predicates", [PREDICATES[:-15], PREDICATES[:, :-1]],
                         ids=["rows-missing", "attribute-missing"])
def test_malformed_predicate_matrix_is_rejected(tmp_path, predicates):
    with pytest.raises((IndexError, ValueError)):
        AWA2Dataset(root=_fake_awa2(tmp_path, predicates=predicates))


@pytest.mark.parametrize("mode", ["RGB", "L", "CMYK"])
def test_getitem_serves_three_channel_images_of_image_size(tmp_path, mode):
    """AwA2 holds some greyscale and CMYK JPEGs: every image comes out RGB."""
    ds = AWA2Dataset(root=_fake_awa2(tmp_path, mode=mode), image_size=5)
    assert ds.shape == (len(EXPECTED), 3, 5, 5)
    if mode != "CMYK":  # PIL's naive CMYK->RGB does not round-trip a grey
        assert torch.allclose(ds[2]["inputs"]["x"], _grey(_level(EXPECTED[2]), 5), atol=3 / 255)


def test_concept_subset_keeps_the_named_columns(tmp_path):
    ds = AWA2Dataset(root=_fake_awa2(tmp_path), concept_subset=["class", "stripes", "black"])
    assert ds.concept_names == ["stripes", "black", "class"]  # binary first, then categorical
    for i, path in enumerate(ds.input_data):
        label = _class_of(path)
        assert ds.concepts.tensor[i].tolist() == [PREDICATES[label][10], PREDICATES[label][0], label]


def test_build_is_cached_per_image_size(tmp_path, monkeypatch):
    builds, build = [], AWA2Dataset.build
    monkeypatch.setattr(AWA2Dataset, "build", lambda self: (builds.append(self.image_size), build(self)))
    root = _fake_awa2(tmp_path)
    first, again, small = (AWA2Dataset(root=root, image_size=s) for s in (224, 224, 8))
    assert builds == [224, 8]
    assert again.processed_dir == first.processed_dir != small.processed_dir
    assert again.input_data == first.input_data == small.input_data
    assert small[0]["inputs"]["x"].shape == (3, 8, 8)


def test_default_root_is_under_the_data_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(awa2, "DATA_ROOT", str(tmp_path))
    _fake_awa2(tmp_path / "awa2")
    ds = AWA2Dataset()
    assert ds.processed_dir.startswith(str(tmp_path / "awa2"))
    assert len(ds) == len(EXPECTED)


def test_root_with_tilde(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")  # a literal "~" folder would land here
    _fake_awa2(tmp_path / "awa2")
    assert len(AWA2Dataset(root="~/awa2")) == len(EXPECTED)


def test_getitem_without_torchvision_says_how_to_install_it(tmp_path, monkeypatch):
    ds = AWA2Dataset(root=_fake_awa2(tmp_path))
    monkeypatch.setitem(sys.modules, "torchvision", None)
    with pytest.raises(ImportError, match="pip install torchvision"):
        ds[0]


# Download --------------------------------------------------------------------------

def _zip(path, folder, members):
    """Zip ``members`` of ``folder`` (directories with their content, empty ones
    included) under the archive's top folder ``Animals_with_Attributes2/``."""
    with zipfile.ZipFile(path, "w") as zf:
        for member in members:
            top = os.path.join(folder, member)
            if os.path.isfile(top):
                zf.write(top, f"Animals_with_Attributes2/{member}")
                continue
            for directory, _, files in os.walk(top):
                rel = os.path.relpath(directory, folder)
                zf.write(directory, f"Animals_with_Attributes2/{rel}")
                for name in files:
                    zf.write(os.path.join(directory, name), f"Animals_with_Attributes2/{rel}/{name}")


@pytest.fixture
def server(tmp_path):
    """The four official archives: AwA2-base (annotations), AwA2-features,
    xlsa17 (its own top folder) and AwA2-data (JPEGImages)."""
    folder = _fake_awa2(tmp_path / "staging")
    archives = tmp_path / "server"
    archives.mkdir()
    _zip(archives / "AwA2-base.zip", folder, BASE_FILES)
    _zip(archives / "AwA2-features.zip", folder, ["Features"])
    _zip(archives / "AwA2-data.zip", folder, ["JPEGImages", "README-images.txt"])
    with zipfile.ZipFile(archives / "xlsa17.zip", "w") as zf:
        zf.writestr("xlsa17/data/AWA2/att_splits.mat", b"unused")
    return archives


def _fake_wget(monkeypatch, server, corrupt=()):
    """Serve the archives; the n-th request for a name in ``corrupt`` (a list of
    names, one per corrupted request) gets garbage. Returns the requests made."""
    corrupt, requests = list(corrupt), []

    def download_url_wget(url, dest):
        name = url.rsplit("/", 1)[1]
        requests.append(name)
        with open(dest, "wb") as f:
            if name in corrupt:
                corrupt.remove(name)
                f.write(b"not a zip")
            else:
                f.write((server / name).read_bytes())

    monkeypatch.setattr(awa2, "download_url_wget", download_url_wget)
    return requests


def test_download_unpacks_every_archive_into_root(tmp_path, monkeypatch, server):
    requests = _fake_wget(monkeypatch, server, corrupt=["AwA2-data.zip"])  # one bad CRC: retried
    root = tmp_path / "awa2"
    (root / "JPEGImages" / "antelope").mkdir(parents=True)
    (root / "JPEGImages" / "antelope" / "stale.jpg").write_bytes(b"left by an older copy")
    (root / "classes.txt").write_text("stale")
    ds = AWA2Dataset(root=str(root), image_size=4)

    assert requests == ["AwA2-base.zip", "AwA2-features.zip", "xlsa17.zip", "AwA2-data.zip", "AwA2-data.zip"]
    assert files_exist(ds.raw_paths)
    assert not (root / "Animals_with_Attributes2").exists()
    assert not any(name.endswith(".zip") for name in os.listdir(root))
    assert (root / "xlsa17" / "data" / "AWA2" / "att_splits.mat").exists()
    assert [_rel(p) for p in ds.input_data] == EXPECTED  # the stale image is gone
    assert torch.allclose(ds[0]["inputs"]["x"], _grey(_level(EXPECTED[0]), 4), atol=3 / 255)


def test_download_gives_up_after_three_corrupt_archives(tmp_path, monkeypatch, server):
    requests = _fake_wget(monkeypatch, server, corrupt=["AwA2-base.zip"] * 3)
    with pytest.raises(RuntimeError, match="valid 'AwA2-base.zip' after 3 attempts"):
        AWA2Dataset(root=str(tmp_path / "awa2"))
    assert requests == ["AwA2-base.zip"] * 3
    assert not (tmp_path / "awa2" / "AwA2-base.zip").exists()  # no corrupt file left behind


# DataModule ------------------------------------------------------------------------

def test_datamodule_split_is_a_seeded_partition(tmp_path):
    root = _fake_awa2(tmp_path)
    splits = {}
    for seed in (0, 0, 1):
        dm = AWA2DataModule(root=root, seed=seed, val_size=2, test_size=2, image_size=6, batch_size=2)
        dm.setup()
        split = (dm.trainset.indices, dm.valset.indices, dm.testset.indices)
        assert sorted(sum(split, [])) == list(range(len(EXPECTED)))
        assert splits.setdefault(seed, split) == split  # the same seed, the same split
    assert splits[0] != splits[1]

    batch = next(iter(dm.test_dataloader()))
    assert batch["inputs"]["x"].shape == (2, 3, 6, 6)
    labels = [_class_of(dm.dataset.input_data[i]) for i in dm.testset.indices]
    assert batch["concepts"]["c"].tensor[:, -1].tolist() == labels

    levels = [_level(_rel(dm.dataset.input_data[i])) for i in dm.testset.indices]
    dm.precompute_embeddings(MeanStd())  # images are uniform: their mean, little spread
    x = next(iter(dm.test_dataloader()))["inputs"]["x"]
    assert torch.allclose(x[:, 0], torch.tensor(levels) / 255, atol=3 / 255)


def test_max_samples_keeps_images_and_attributes_together(tmp_path):
    root = _fake_awa2(tmp_path)
    dm, again = (AWA2DataModule(root=root, seed=2, max_samples=4, val_size=1, test_size=1,
                                image_size=4) for _ in range(2))
    dm.setup()
    assert (dm.train_len, dm.val_len, dm.test_len) == (2, 1, 1)
    ds = dm.dataset
    assert again.dataset.input_data == ds.input_data
    for i, path in enumerate(ds.input_data):
        label = _class_of(path)
        assert ds.concepts.tensor[i].tolist() == PREDICATES[label].tolist() + [label]
        assert torch.allclose(ds[i]["inputs"]["x"], _grey(_level(_rel(path)), 4), atol=3 / 255)
