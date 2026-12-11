"""Tests for CelebADataset and CelebADataModule, offline.

A tiny CelebA is written in the real layout (``raw/img_align_celeba.zip``,
``raw/list_attr_celeba.txt``, ``raw/list_eval_partition.txt``); the Google Drive
download is replaced by a fake that copies those files.
"""
import inspect
import io
import json
import os
import pickle
import shutil
import sys
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from torch_concepts.data.datamodules.celeba import CelebADataModule
from torch_concepts.data.datasets import celeba
from torch_concepts.data.datasets.celeba import CelebADataset
from torch_concepts.data.splitters import NativeSplitter

ATTRS = ["Bald", "Smiling", "Young"]
ROWS = {  # filename: (partition code 0/1/2 = train/valid/test, attributes as in the file)
    "000001.jpg": (0, (1, -1, 1)),
    "000002.jpg": (0, (-1, 1, 1)),
    "000003.jpg": (1, (-1, -1, -1)),
    "000004.jpg": (2, (1, 1, -1)),
    "000005.jpg": (0, (-1, 1, -1)),
    "000006.jpg": (2, (1, -1, -1)),
}
H, W = 14, 10  # portrait, like CelebA's 218x178


def _png(array):
    """Lossless image bytes, so pixels can be checked exactly; they go under the
    real ``.jpg`` names, as PIL reads images by content."""
    buf = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _shade(i):
    """Image ``i`` of ROWS is uniformly grey level 30 * i."""
    return np.full((H, W, 3), 30 * i, dtype=np.uint8)


def _write_attr(path, rows=ROWS, sep=" "):
    """The real file: a count, the names (with a trailing space), then each value
    right-aligned on two characters, e.g. ``000001.jpg  1 -1  1``."""
    with open(path, "w") as f:
        f.write(f"{len(rows)}\n" + " ".join(ATTRS) + " \n")
        for name, (_, signs) in rows.items():
            f.write(name + sep + sep.join(f"{s:2d}" for s in signs) + " \n")


def _write_partition(path, rows=ROWS):
    with open(path, "w") as f:
        f.writelines(f"{name} {code}\n" for name, (code, _) in rows.items())


def _fake_celeba(root, rows=ROWS, images=None):
    raw = os.path.join(root, "raw")
    os.makedirs(raw, exist_ok=True)
    images = images or {name: _shade(i) for i, name in enumerate(rows)}
    with zipfile.ZipFile(os.path.join(raw, "img_align_celeba.zip"), "w") as zf:
        for name, array in images.items():
            zf.writestr(f"img_align_celeba/{name}", _png(array))
    _write_attr(os.path.join(raw, "list_attr_celeba.txt"), rows)
    _write_partition(os.path.join(raw, "list_eval_partition.txt"), rows)
    return str(root)


def _present(signs):
    return [float(s == 1) for s in signs]


class MeanStd(torch.nn.Module):
    """A deterministic stand-in backbone: the mean and spread of each image."""
    filename = "mean_std.pt"

    def forward(self, x):
        x = x.flatten(1)
        return torch.stack([x.mean(1), x.std(1)], 1)


@pytest.fixture(autouse=True)
def _reset_default_splitter():
    """CelebADataModule's default NativeSplitter() is a single shared instance (see
    test_each_datamodule_gets_its_own_native_split): keep tests independent."""
    default = inspect.signature(CelebADataModule.__init__).parameters["splitter"].default
    default.reset()
    yield
    default.reset()


# Build ------------------------------------------------------------------------------

@pytest.mark.parametrize("sep", [" ", "  "], ids=["aligned", "extra-spaces"])
def test_build_reads_attributes_and_native_partition(tmp_path, sep):
    root = _fake_celeba(tmp_path)
    _write_attr(tmp_path / "raw" / "list_attr_celeba.txt", sep=sep)
    ds = CelebADataset(root=root)

    assert ds.input_data == list(ROWS)
    assert ds.concept_names == ATTRS
    assert ds.concepts.tensor.tolist() == [_present(signs) for _, signs in ROWS.values()]
    splitter = NativeSplitter()
    splitter.fit(ds)  # 0/1/2 -> train/valid/test, read back as train/val/test
    assert (splitter.train_idxs, splitter.val_idxs, splitter.test_idxs) == ([0, 1, 4], [2], [3, 5])


@pytest.mark.parametrize("filename, bad_line", [
    ("list_eval_partition.txt", "000003.jpg 3"),      # partition code outside 0/1/2
    ("list_attr_celeba.txt", "000003.jpg -1  x -1"),  # attribute that is no number
    ("list_attr_celeba.txt", "000003.jpg -1 -1"),     # attribute missing from the row
], ids=["partition-code", "not-a-number", "short-row"])
def test_malformed_annotation_fails_and_is_rebuilt_once_fixed(tmp_path, filename, bad_line):
    root = _fake_celeba(tmp_path)
    path = tmp_path / "raw" / filename
    good = path.read_text()
    path.write_text("".join(bad_line + "\n" if line.startswith("000003.jpg") else line
                            for line in good.splitlines(keepends=True)))
    with pytest.raises((KeyError, ValueError)):
        CelebADataset(root=root)
    path.write_text(good)
    ds = CelebADataset(root=root)  # the failed build is not taken for a finished one
    assert ds.concepts.tensor[2].tolist() == [0.0, 0.0, 0.0]


def test_attribute_file_missing_an_image_is_rejected(tmp_path):
    root = _fake_celeba(tmp_path)
    _write_attr(tmp_path / "raw" / "list_attr_celeba.txt", dict(list(ROWS.items())[:-1]))
    with pytest.raises(RuntimeError, match="samples"):
        CelebADataset(root=root)


def test_attributes_are_paired_with_images_by_filename(tmp_path):
    root = _fake_celeba(tmp_path)
    _write_attr(tmp_path / "raw" / "list_attr_celeba.txt", dict(reversed(ROWS.items())))
    ds = CelebADataset(root=root)
    for i, name in enumerate(ds.input_data):
        assert ds.concepts.tensor[i].tolist() == _present(ROWS[name][1]), name


def test_concept_subset_keeps_the_named_columns(tmp_path):
    ds = CelebADataset(root=_fake_celeba(tmp_path), concept_subset=["Young", "Bald"])
    assert ds.concept_names == ["Young", "Bald"]
    for i, (_, (bald, _, young)) in enumerate(ROWS.values()):
        assert ds[i]["concepts"]["c"].tolist() == _present((young, bald))


def test_build_is_cached_per_image_size(tmp_path, monkeypatch):
    builds, build = [], CelebADataset.build
    monkeypatch.setattr(CelebADataset, "build", lambda self: (builds.append(self.image_size), build(self)))
    root = _fake_celeba(tmp_path)
    first, again, resized = (CelebADataset(root=root, image_size=s) for s in (None, None, 8))
    assert builds == [None, 8]
    assert again.processed_dir == first.processed_dir != resized.processed_dir
    with open(os.path.join(resized.processed_dir, "config.json")) as f:
        assert json.load(f)["args"] == {"image_size": 8}
    assert again.input_data == first.input_data == resized.input_data


def test_default_root_is_under_the_data_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(celeba, "DATA_ROOT", str(tmp_path))
    _fake_celeba(tmp_path / "celeba")
    ds = CelebADataset()
    assert ds.processed_dir.startswith(str(tmp_path / "celeba"))
    assert len(ds) == len(ROWS)


def test_root_with_tilde(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")  # a literal "~" folder would land here
    _fake_celeba(tmp_path / "celeba")
    ds = CelebADataset(root="~/celeba")
    assert ds[0]["inputs"]["x"].shape == (3, H, W)


# Images ----------------------------------------------------------------------------

@pytest.mark.parametrize("extracted", [False, True], ids=["zip", "extracted-folder"])
def test_getitem_serves_each_listed_image(tmp_path, extracted):
    root = _fake_celeba(tmp_path)
    if extracted:  # an extracted folder, when there is one, is read instead of the zip
        folder = tmp_path / "raw" / "img_align_celeba"
        folder.mkdir()
        for i, name in enumerate(ROWS):
            (folder / name).write_bytes(_png(255 - _shade(i)))
    ds = CelebADataset(root=root)
    for i, (_, signs) in enumerate(ROWS.values()):
        sample = ds[i]
        level = (255 - 30 * i) if extracted else 30 * i
        assert torch.equal(sample["inputs"]["x"], torch.full((3, H, W), level / 255))
        assert sample["concepts"]["c"].tolist() == _present(signs)
    assert ds.shape == (len(ROWS), 3, H, W)


@pytest.mark.parametrize("height, width, size", [(14, 10, 4), (10, 14, 20)],
                         ids=["portrait-down", "landscape-up"])
def test_image_size_centre_crops_before_resizing(tmp_path, height, width, size):
    """Red bands lie outside the centred square: a plain resize (squashing the
    face) or an off-centre crop would bring red into the output."""
    image = np.zeros((height, width, 3), np.uint8)
    image[...] = (0, 0, 255)
    band = abs(height - width) // 2
    if height > width:
        image[:band], image[height - band:] = (255, 0, 0), (255, 0, 0)
    else:
        image[:, :band], image[:, width - band:] = (255, 0, 0), (255, 0, 0)
    ds = CelebADataset(root=_fake_celeba(tmp_path, images={n: image for n in ROWS}), image_size=size)
    blue = torch.zeros(3, size, size)
    blue[2] = 1.0
    assert torch.equal(ds[0]["inputs"]["x"], blue)
    assert ds.shape == (len(ROWS), 3, size, size)


def test_image_missing_from_zip_raises(tmp_path):
    images = {name: _shade(i) for i, name in enumerate(ROWS) if name != "000004.jpg"}
    ds = CelebADataset(root=_fake_celeba(tmp_path, images=images))
    assert ds[2]["inputs"]["x"].shape == (3, H, W)
    with pytest.raises(KeyError, match="000004.jpg"):
        ds[3]


def test_zip_entry_handle_is_closed(tmp_path, monkeypatch):
    """The per-item zip entry handle is closed after __getitem__ (no FD leak)."""
    ds = CelebADataset(root=_fake_celeba(tmp_path))
    opened, open_entry = [], zipfile.ZipFile.open

    def tracking_open(self, name, *args, **kwargs):
        opened.append(open_entry(self, name, *args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(zipfile.ZipFile, "open", tracking_open)
    ds[0], ds[1]
    assert len(opened) == 2 and all(fh.closed for fh in opened)


def test_pickled_dataset_reopens_the_zip(tmp_path):
    """Spawned DataLoader workers receive a pickled dataset: the open zip must not travel."""
    ds = CelebADataset(root=_fake_celeba(tmp_path))
    ds[0]  # opens the zip
    clone = pickle.loads(pickle.dumps(ds))
    assert torch.equal(clone[4]["inputs"]["x"], ds[4]["inputs"]["x"])


# Download --------------------------------------------------------------------------

def test_download_fetches_only_missing_files(tmp_path, monkeypatch):
    tv = pytest.importorskip("torchvision")
    drive = tmp_path / "drive"
    _fake_celeba(drive)
    calls = []

    def fake_download(file_id, folder, filename, md5):
        calls.append((file_id, filename, md5))
        shutil.copy(drive / "raw" / filename, os.path.join(folder, filename))

    monkeypatch.setattr(tv.datasets.utils, "download_file_from_google_drive", fake_download)
    root = tmp_path / "celeba"
    (root / "raw").mkdir(parents=True)
    shutil.copy(drive / "raw" / "list_attr_celeba.txt", root / "raw")  # already there
    ds = CelebADataset(root=str(root))

    listed = {filename: (file_id, filename, md5) for file_id, md5, filename in celeba.CELEBA_FILE_LIST}
    assert calls == [listed["img_align_celeba.zip"], listed["list_eval_partition.txt"]]
    assert torch.equal(ds[5]["inputs"]["x"], torch.full((3, H, W), 150 / 255))


def test_download_without_torchvision_says_how_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torchvision", None)
    with pytest.raises(ImportError, match="pip install torchvision"):
        CelebADataset(root=str(tmp_path))


# DataModule ------------------------------------------------------------------------

def test_datamodule_serves_the_native_partition(tmp_path):
    dm = CelebADataModule(root=_fake_celeba(tmp_path), image_size=6, batch_size=2,
                          concept_subset=["Smiling"])
    dm.setup()
    assert (dm.trainset.indices, dm.valset.indices, dm.testset.indices) == ([0, 1, 4], [2], [3, 5])
    batch = next(iter(dm.test_dataloader()))
    assert batch["inputs"]["x"].shape == (2, 3, 6, 6)
    assert batch["concepts"]["c"].tensor.tolist() == [[1.0], [0.0]]  # Smiling of 000004, 000006

    dm.precompute_embeddings(MeanStd())  # images are uniform: their mean, no spread
    batch = next(iter(dm.test_dataloader()))
    assert torch.allclose(batch["inputs"]["x"], torch.tensor([[90 / 255, 0.0], [150 / 255, 0.0]]))


def test_max_samples_needs_a_splitter_without_native_indices(tmp_path):
    with pytest.raises(ValueError, match="NativeSplitter"):
        CelebADataModule(root=_fake_celeba(tmp_path), max_samples=3)


def test_max_samples_keeps_images_and_attributes_together(tmp_path):
    root = _fake_celeba(tmp_path)
    dm, again = (CelebADataModule(root=root, splitter=None, max_samples=4, val_size=1,
                                  test_size=1, seed=3) for _ in range(2))
    dm.setup()
    assert (dm.train_len, dm.val_len, dm.test_len) == (2, 1, 1)
    assert again.dataset.input_data == dm.dataset.input_data  # seeded draw
    for i, name in enumerate(dm.dataset.input_data):
        sample, k = dm.dataset[i], list(ROWS).index(name)
        assert torch.equal(sample["inputs"]["x"], torch.full((3, H, W), 30 * k / 255))
        assert sample["concepts"]["c"].tolist() == _present(ROWS[name][1])


def test_each_datamodule_gets_its_own_native_split(tmp_path):
    CelebADataModule(root=_fake_celeba(tmp_path / "a")).setup()
    all_test = {name: (2, signs) for name, (_, signs) in ROWS.items()}
    dm = CelebADataModule(root=_fake_celeba(tmp_path / "b", rows=all_test))
    dm.setup()
    assert (dm.train_len, dm.val_len, dm.test_len) == (None, None, len(ROWS))
