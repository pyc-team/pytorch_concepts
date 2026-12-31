"""HAM10000 dataset and datamodule, offline: tiny JPEG archives and a metadata CSV
in the layout of the Dataverse release, and a fake Dataverse for ``download()``."""
import io
import json
import math
import os
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from torch_concepts.data.datamodules.ham10000 import HAM10000DataModule
from torch_concepts.data.datasets import ham10000
from torch_concepts.data.datasets.ham10000 import HAM10000Dataset
from torch_concepts.data.splitters import RandomSplitter

DX = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
DX_TYPES = ["histo", "follow_up", "consensus", "confocal"]


def _metadata(n_lesions=8):
    """1-3 images per lesion; some age, sex and localization missing, as in the source."""
    rows = []
    for lesion in range(n_lesions):
        for _ in range(lesion % 3 + 1):
            i = len(rows)
            rows.append({
                # image ids descend, as the source is not sorted by image
                "lesion_id": f"HAM_{lesion:07d}", "image_id": f"ISIC_{1000 - i:07d}",
                "dx": DX[lesion % 7], "dx_type": DX_TYPES[lesion % 4],
                "age": np.nan if i == 3 else 5.0 * i,
                "sex": ["male", "female", "unknown", None][i % 4],
                "localization": ["back", "face", None][i % 3],
            })
    return pd.DataFrame(rows)


def _color(image_id):
    i = int(image_id.split("_")[1])
    return (20 * i % 256, 255 - 15 * i % 256, 100)


def _jpeg(color, size=(8, 6)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG", quality=100)
    return buffer.getvalue()


def _archives(image_ids):
    """The two image archives: part 1 flat, part 2 inside a folder (both occur)."""
    half = len(image_ids) // 2
    parts = {}
    for name, ids, prefix in (("HAM10000_images_part_1.zip", image_ids[:half], ""),
                              ("HAM10000_images_part_2.zip", image_ids[half:],
                               "HAM10000_images_part_2/")):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for image_id in ids:
                archive.writestr(f"{prefix}{image_id}.jpg", _jpeg(_color(image_id)))
        parts[name] = buffer.getvalue()
    return parts


def _fake_ham(root, metadata=None, image_ids=None):
    """Write root/raw as the dataset expects it; returns the metadata written."""
    metadata = _metadata() if metadata is None else metadata
    image_ids = list(metadata["image_id"]) if image_ids is None else image_ids
    raw = os.path.join(root, "raw")
    os.makedirs(raw, exist_ok=True)
    for name, data in _archives(image_ids).items():
        with open(os.path.join(raw, name), "wb") as f:
            f.write(data)
    metadata.to_csv(os.path.join(raw, "HAM10000_metadata.csv"), index=False)
    return metadata


@pytest.fixture
def root(tmp_path):
    _fake_ham(str(tmp_path))
    return str(tmp_path)


@pytest.fixture(autouse=True)
def _no_download(monkeypatch):
    """Any test that reaches the network fails loudly instead."""
    def refuse(*args, **kwargs):
        raise AssertionError("download attempted")
    monkeypatch.setattr(ham10000, "urlopen", refuse)


def _value(dataset, row, label):
    return dataset.concepts.tensor[row, dataset.annotations.get_index(label)].item()


def _state(dataset, row, label):
    value = _value(dataset, row, label)
    return None if math.isnan(value) else dataset.annotations.get_label_state(label, int(value))


# Build and serve ---------------------------------------------------------------------

def test_concepts_decode_back_to_the_metadata(root):
    dataset = HAM10000Dataset(root=root, image_size=4)
    source = _metadata()
    assert len(dataset) == len(source)
    assert list(dataset.metadata["image_id"]) == list(source["image_id"])
    for row, record in source.iterrows():
        assert _state(dataset, row, "diagnosis") == record["dx"]
        assert _state(dataset, row, "sex") == (record["sex"] if isinstance(record["sex"], str) else None)
        assert _state(dataset, row, "localization") == (
            record["localization"] if isinstance(record["localization"], str) else None)
        age = _value(dataset, row, "age")
        assert math.isnan(age) if math.isnan(record["age"]) else age == record["age"]
    # "unknown" is a recorded value, unlike a missing one
    assert "unknown" in dataset.annotations.get_label_states("sex")
    # identifiers and dx_type stay out of the concepts
    assert set(dataset.concept_names) == {"diagnosis", "age", "sex", "localization"}
    assert {"lesion_id", "dx_type"} <= set(dataset.metadata.columns)


@pytest.mark.parametrize("image_size", [3, 10])
def test_items_are_the_right_image_resized(root, image_size):
    dataset = HAM10000Dataset(root=root, image_size=image_size)
    assert dataset.shape == (len(dataset), 3, image_size, image_size)
    for row in (0, len(dataset) - 1):  # one image from each archive
        x = dataset[row]["inputs"]["x"]
        assert x.dtype == torch.float32
        assert 0.0 <= x.min() and x.max() <= 1.0
        expected = np.array(_color(dataset.metadata["image_id"][row])) / 255
        np.testing.assert_allclose(x.mean(dim=(1, 2)).numpy(), expected, atol=3 / 255)
    # paths are stored relative to the root, so a moved root keeps working
    assert not os.path.isabs(dataset.input_data[0])


def test_concept_subset_keeps_values_of_the_full_dataset(root):
    full = HAM10000Dataset(root=root, image_size=4)
    subset = HAM10000Dataset(root=root, image_size=4, concept_subset=["sex", "diagnosis"])
    assert subset.concept_names == ["sex", "diagnosis"]
    for label in ("sex", "diagnosis"):
        np.testing.assert_array_equal(
            subset.concepts.tensor[:, subset.annotations.get_index(label)].numpy(),
            full.concepts.tensor[:, full.annotations.get_index(label)].numpy())


def test_extra_images_on_disk_are_ignored(tmp_path):
    metadata = _metadata()
    _fake_ham(str(tmp_path), metadata, list(metadata["image_id"]) + ["ISIC_0009999"])
    dataset = HAM10000Dataset(root=str(tmp_path), image_size=4)
    assert len(dataset) == len(metadata)


def _drop_column(m):
    return m.drop(columns=["dx_type"])


def _duplicate_row(m):
    return pd.concat([m, m.iloc[[0]]], ignore_index=True)


def _unknown_dx(m):
    return m.assign(dx=["mel"] * (len(m) - 1) + ["xyz"])


def _text_age(m):
    return m.assign(age=m["age"].astype(object).where(m.index != 0, "eighty"))


@pytest.mark.parametrize("corrupt, match", [
    (_drop_column, r"missing columns: \['dx_type'\]"),
    (_duplicate_row, "duplicate image_id"),
    (_unknown_dx, r"Unknown HAM10000 diagnoses: \['xyz'\]"),
    (_text_age, "eighty"),
])
def test_malformed_metadata_is_refused(tmp_path, corrupt, match):
    _fake_ham(str(tmp_path), corrupt(_metadata()), list(_metadata()["image_id"]))
    with pytest.raises(ValueError, match=match):
        HAM10000Dataset(root=str(tmp_path), image_size=4)


def test_rows_without_an_image_are_refused(tmp_path):
    metadata = _metadata()
    _fake_ham(str(tmp_path), metadata, list(metadata["image_id"][1:]))
    with pytest.raises(ValueError, match=r"1 HAM10000 metadata rows do not resolve.*ISIC_0001000"):
        HAM10000Dataset(root=str(tmp_path), image_size=4)


def test_an_image_in_two_places_is_ambiguous(tmp_path):
    _fake_ham(str(tmp_path))
    with zipfile.ZipFile(tmp_path / "raw" / "HAM10000_images_part_1.zip", "a") as archive:
        archive.writestr("elsewhere/ISIC_0001000.jpg", _jpeg((0, 0, 0)))
    with pytest.raises(ValueError, match=r"duplicate image IDs.*ISIC_0001000"):
        HAM10000Dataset(root=str(tmp_path), image_size=4)


def test_a_failed_build_is_redone_once_the_data_is_fixed(tmp_path):
    _fake_ham(str(tmp_path), _unknown_dx(_metadata()), list(_metadata()["image_id"]))
    with pytest.raises(ValueError):
        HAM10000Dataset(root=str(tmp_path), image_size=4)
    _fake_ham(str(tmp_path))
    assert len(HAM10000Dataset(root=str(tmp_path), image_size=4)) == len(_metadata())


# Cache ----------------------------------------------------------------------------------

def test_cache_is_reused_and_keyed_by_image_size(root, monkeypatch):
    first = HAM10000Dataset(root=root, image_size=4)
    with monkeypatch.context() as patch:
        patch.setattr(HAM10000Dataset, "build", lambda self: pytest.fail("rebuilt"))
        again = HAM10000Dataset(root=root, image_size=4)
    other = HAM10000Dataset(root=root, image_size=6)
    assert again.processed_dir == first.processed_dir != other.processed_dir
    with open(os.path.join(other.processed_dir, "config.json")) as f:
        assert json.load(f)["args"] == {"image_size": 6}
    assert other[0]["inputs"]["x"].shape == (3, 6, 6)


def test_cache_does_not_need_the_raw_archives(root):
    first = HAM10000Dataset(root=root, image_size=4)
    for name in os.listdir(os.path.join(root, "raw")):
        os.remove(os.path.join(root, "raw", name))
    again = HAM10000Dataset(root=root, image_size=4)  # the autouse fixture forbids a download
    assert again[2]["inputs"]["x"].equal(first[2]["inputs"]["x"])


def test_default_root_is_under_the_data_root(tmp_path, monkeypatch):
    monkeypatch.setattr(ham10000, "DATA_ROOT", str(tmp_path))
    _fake_ham(str(tmp_path / "ham10000"))
    assert HAM10000Dataset(image_size=4).root_dir == str(tmp_path / "ham10000")


class MeanColor(torch.nn.Module):
    filename = "mean_color.pt"

    def forward(self, x):
        return x.mean(dim=(2, 3))


def test_precomputed_embeddings_are_served_without_reading_images(root):
    dataset = HAM10000Dataset(root=root, image_size=4)
    expected = dataset[5]["inputs"]["x"].mean(dim=(1, 2))
    dataset.precompute_embeddings(MeanColor(), batch_size=4)
    shutil.rmtree(os.path.join(root, "images"))
    sample = dataset[5]
    assert torch.allclose(sample["inputs"]["x"], expected)
    torch.testing.assert_close(sample["concepts"]["c"], dataset.concepts.tensor[5], equal_nan=True)


def test_descriptions_cover_every_code_of_the_metadata():
    for code in DX + DX_TYPES:
        assert HAM10000Dataset.description(code)
    with pytest.raises(ValueError, match="Unknown HAM10000 code"):
        HAM10000Dataset.description("nevus")


# Download ---------------------------------------------------------------------------------

def _dataverse(monkeypatch, listing):
    """Serve `listing` (filename -> file id) as the Dataverse API, and each id's bytes
    through the download helpers; returns {local filename: id} of every file fetched."""
    files = {**_archives(list(_metadata()["image_id"])),
             "HAM10000_metadata.tab": _metadata().to_csv(index=False).encode()}
    by_id = {file_id: files.get(name, b"unrelated") for name, file_id in listing}
    fetched = {}

    def api(request):
        assert request.get_header("User-agent")
        entries = [{"dataFile": {"filename": name, "id": file_id}} for name, file_id in listing]
        return io.BytesIO(json.dumps({"data": {"latestVersion": {"files": entries}}}).encode())

    def save(url, path):
        file_id = int(url.split("/datafile/")[1].split("?")[0])
        fetched[os.path.basename(path)] = file_id
        with open(path, "wb") as f:
            f.write(by_id[file_id])

    monkeypatch.setattr(ham10000, "urlopen", api)
    monkeypatch.setattr(ham10000, "download_url_wget",
                        lambda url, dest, headers=None: save(url, dest))
    monkeypatch.setattr(ham10000, "download_url",
                        lambda url, folder, filename=None, headers=None: save(
                            url, os.path.join(folder, filename)))
    return fetched


LISTING = [("HAM10000_segmentations_lesion_tschandl.zip", 7),
           ("HAM10000_metadata.tab", 11),
           ("HAM10000_images_part_2.zip", 12),
           ("HAM10000_images_part_1.zip", 13)]


def test_download_places_the_release_where_the_build_reads_it(tmp_path, monkeypatch):
    fetched = _dataverse(monkeypatch, LISTING)
    dataset = HAM10000Dataset(root=str(tmp_path), image_size=4)
    assert fetched == {"HAM10000_metadata.csv": 11, "HAM10000_images_part_2.zip": 12,
                       "HAM10000_images_part_1.zip": 13}
    assert all(os.path.isfile(path) for path in dataset.raw_paths)
    assert len(dataset) == len(_metadata())
    expected = np.array(_color(_metadata()["image_id"][4])) / 255
    np.testing.assert_allclose(dataset[4]["inputs"]["x"].mean(dim=(1, 2)).numpy(), expected,
                               atol=3 / 255)


@pytest.mark.parametrize("listing, match", [
    (LISTING[:2] + LISTING[3:], r"missing required files: \['HAM10000_images_part_2.zip'\]"),
    (LISTING + [("HAM10000_metadata.tab", 99)], "multiple files named 'HAM10000_metadata.tab'"),
])
def test_download_refuses_an_unexpected_release(tmp_path, monkeypatch, listing, match):
    fetched = _dataverse(monkeypatch, listing)
    with pytest.raises(RuntimeError, match=match):
        HAM10000Dataset(root=str(tmp_path), image_size=4)
    assert not fetched


# DataModule -------------------------------------------------------------------------------

def _lesions(dm, split):
    return set(dm.dataset.metadata["lesion_id"].iloc[list(getattr(dm, f"{split}set").indices)])


@pytest.mark.parametrize("val_size, test_size, n_val, n_test", [(0.25, 0.25, 2, 2), (1, 3, 1, 3)])
def test_default_split_keeps_each_lesion_in_one_split(root, val_size, test_size, n_val, n_test):
    dm = HAM10000DataModule(root=root, image_size=4, val_size=val_size, test_size=test_size,
                            batch_size=2, seed=0)
    dm.setup()
    train, val, test = (_lesions(dm, split) for split in ("train", "val", "test"))
    assert (len(val), len(test)) == (n_val, n_test)  # sizes count lesions
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(dm.dataset.metadata["lesion_id"])
    sizes = [len(getattr(dm, f"{split}set")) for split in ("train", "val", "test")]
    assert sum(sizes) == len(dm.dataset)


def test_split_is_reproducible_from_the_seed(root):
    splits = []
    for _ in range(2):
        dm = HAM10000DataModule(root=root, image_size=4, val_size=0.25, test_size=0.25, seed=3)
        dm.setup()
        splits.append([list(getattr(dm, f"{s}set").indices) for s in ("train", "val", "test")])
    assert splits[0] == splits[1]


def test_explicit_splitter_opts_out_of_lesion_grouping(root):
    splitter = RandomSplitter(val_size=0.2, test_size=0.2, seed=0)
    dm = HAM10000DataModule(root=root, image_size=4, splitter=splitter)
    dm.setup()
    assert dm.splitter is splitter
    assert (dm.val_len, dm.test_len) == (3, 3)  # sizes count images, not lesions


def test_max_samples_keeps_metadata_aligned_and_lesions_grouped(root):
    dm = HAM10000DataModule(root=root, image_size=4, max_samples=9, val_size=0.25,
                            test_size=0.25, batch_size=2, seed=1)
    dm.setup()
    data = dm.dataset
    assert len(data) == len(data.metadata) == 9
    stems = [os.path.splitext(os.path.basename(path))[0] for path in data.input_data]
    assert stems == list(data.metadata["image_id"])
    lesions = [_lesions(dm, split) for split in ("train", "val", "test")]
    assert sum(map(len, lesions)) == len(set().union(*lesions))
    batch = next(iter(dm.train_dataloader()))
    assert batch["inputs"]["x"].shape == (2, 3, 4, 4)
    assert batch["concepts"]["c"].shape == (2, 4)
