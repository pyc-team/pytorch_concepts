"""SIIM-ACR Pneumothorax dataset and datamodule, offline: tiny DICOMs written with
pydicom in the layouts the dataset accepts, and a fake KaggleHub for ``download()``."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from torch_concepts.data.datamodules.pneumothorax import PneumothoraxDataModule
from torch_concepts.data.datasets import pneumothorax
from torch_concepts.data.datasets.pneumothorax import PneumothoraxDataset

# SIIM-style dotted ids, in an order other than their sorted one
IDS = [f"1.2.276.0.7230010.3.1.4.8323329.{1005 - i}.1517875162.{300000 + i}" for i in range(6)]
ANNOTATIONS = [  # (image, EncodedPixels): one row per mask, "-1" for none
    (0, "-1"),
    (1, "387620 23 996 33"),
    (2, "175349 7 1013 12"), (2, "407576 2 1021 7"),
    (3, " -1"),  # padded, as in the stage-1 file
    (4, ""),     # blank cell
    (5, "-1"),
]
LABELS = [0, 1, 1, 0, 0, 0]


def _dicom(path, pixels, photometric="MONOCHROME2", **elements):
    pixels = np.asarray(pixels, dtype=np.uint16)
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID, ds.SOPInstanceUID = SecondaryCaptureImageStorage, generate_uid()
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    for name, value in elements.items():
        setattr(ds, name, value)
    ds.PixelData = pixels.tobytes()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


def _gradient(i=0):
    return np.arange(16).reshape(4, 4) * 10 + i


def _headers(i):
    headers = dict(StudyInstanceUID=f"1.2.{i}", SeriesInstanceUID=f"1.2.{i}.1",
                   PatientAge=f"0{30 + i}Y", PatientSex="MF"[i % 2], ViewPosition=["PA", "AP"][i % 2])
    if i:  # the first image has no PatientID
        headers["PatientID"] = f"patient-{i}"
    return headers


def _image_path(root, i, layout):
    if layout == "rehost":  # the Kaggle re-host: stage-1 train and test folders
        folder = "dicom-images-train" if i < 4 else "dicom-images-test"
        return os.path.join(root, "raw", folder, f"1.2.{i}", f"1.2.{i}.1", f"{IDS[i]}.dcm")
    return os.path.join(root, "raw", "my_export", f"batch{i % 2}", f"{IDS[i]}.dcm")


def _csv(path, annotations=ANNOTATIONS, header="ImageId, EncodedPixels"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join([header] + [f"{IDS[i]},{pixels}" for i, pixels in annotations]) + "\n")


def _fake_siim(root, layout="rehost", images=range(6), csv="stage_2_train.csv"):
    for i in images:
        _dicom(_image_path(root, i, layout), _gradient(i), **_headers(i))
    if csv:
        _csv(os.path.join(root, "raw", csv))


@pytest.fixture
def root(tmp_path):
    _fake_siim(str(tmp_path))
    return str(tmp_path)


@pytest.fixture(autouse=True)
def _no_download(monkeypatch):
    """KaggleHub, installed or not, is a fake that fails any test reaching it."""
    def refuse(*args, **kwargs):
        raise AssertionError("download attempted")
    hub = SimpleNamespace(competition_download=refuse, dataset_download=refuse)
    monkeypatch.setitem(sys.modules, "kagglehub", hub)


def _labels(dataset):
    return dataset.concepts.tensor[:, 0].tolist()


# Build ------------------------------------------------------------------------------------

@pytest.mark.parametrize("layout, csv", [
    ("rehost", "stage_2_train.csv"),
    ("manual", "stage_2_train.csv"),
    ("manual", os.path.join("competition", "stage_2_train.csv")),  # found below raw
])
def test_labels_follow_the_masks_in_each_layout(tmp_path, layout, csv):
    _fake_siim(str(tmp_path), layout, csv=csv)
    dataset = PneumothoraxDataset(root=str(tmp_path), image_size=4)
    order = sorted(range(6), key=lambda i: IDS[i])
    assert list(dataset.metadata["image_id"]) == [IDS[i] for i in order]
    assert _labels(dataset) == [LABELS[i] for i in order]
    stems = [os.path.basename(path)[:-len(".dcm")] for path in dataset.input_data]
    assert stems == list(dataset.metadata["image_id"])  # dotted ids keep their dots


def test_metadata_comes_from_the_dicom_headers(root):
    metadata = PneumothoraxDataset(root=root, image_size=4).metadata.set_index("image_id")
    assert metadata.loc[IDS[0], "patient_id"] == IDS[0]  # no PatientID: the image is the patient
    assert metadata.loc[IDS[3]].to_dict() == {
        "patient_id": "patient-3", "study_id": "1.2.3", "series_id": "1.2.3.1",
        "patient_age": "033Y", "patient_sex": "F", "view_position": "AP"}


def test_unlabeled_images_are_left_out(tmp_path):
    _fake_siim(str(tmp_path))
    _csv(tmp_path / "raw" / "stage_2_train.csv", [a for a in ANNOTATIONS if a[0] != 1])
    dataset = PneumothoraxDataset(root=str(tmp_path), image_size=4)
    assert len(dataset) == 5 and IDS[1] not in set(dataset.metadata["image_id"])


def test_train_folder_alone_is_enough(tmp_path):
    _fake_siim(str(tmp_path), images=range(4))
    _csv(tmp_path / "raw" / "stage_2_train.csv", [a for a in ANNOTATIONS if a[0] < 4])
    assert len(PneumothoraxDataset(root=str(tmp_path), image_size=4)) == 4


@pytest.mark.parametrize("layout, copy_to, duplicated", [
    ("rehost", ("dicom-images-test", "x"), True),
    ("rehost", ("unrelated", "x"), False),  # outside the re-host folders: not read
    ("manual", ("unrelated", "x"), True),
])
def test_a_second_copy_of_an_image(tmp_path, layout, copy_to, duplicated):
    _fake_siim(str(tmp_path), layout)
    _dicom(os.path.join(tmp_path, "raw", *copy_to, f"{IDS[2]}.dcm"), _gradient(), **_headers(2))
    if duplicated:
        with pytest.raises(ValueError, match=f"duplicate image IDs.*{IDS[2]}"):
            PneumothoraxDataset(root=str(tmp_path), image_size=4)
    else:
        assert len(PneumothoraxDataset(root=str(tmp_path), image_size=4)) == 6


def test_annotation_file_must_be_unambiguous(tmp_path):
    _fake_siim(str(tmp_path), csv=os.path.join("a", "stage_2_train.csv"))
    _csv(tmp_path / "raw" / "b" / "stage_2_train.csv")
    with pytest.raises(ValueError, match="multiple Stage 2 annotation files"):
        PneumothoraxDataset(root=str(tmp_path), image_size=4)
    _csv(tmp_path / "raw" / "stage_2_train.csv", ANNOTATIONS[:1])  # the expected place wins
    assert len(PneumothoraxDataset(root=str(tmp_path), image_size=4)) == 1


@pytest.mark.parametrize("annotations, header, match", [
    (ANNOTATIONS, "ImageId,Pixels", r"missing columns: \['EncodedPixels'\]"),
    ([], "ImageId,EncodedPixels", "No annotated Pneumothorax image IDs"),
])
def test_malformed_annotations_are_refused(tmp_path, annotations, header, match):
    _fake_siim(str(tmp_path), csv=None)
    _csv(tmp_path / "raw" / "stage_2_train.csv", annotations, header)
    with pytest.raises(ValueError, match=match):
        PneumothoraxDataset(root=str(tmp_path), image_size=4)


def test_annotated_images_without_a_dicom_are_refused(tmp_path):
    _fake_siim(str(tmp_path), images=[0, 1, 2, 3, 5])
    with pytest.raises(ValueError, match=f"1 annotated SIIM-ACR images are missing DICOMs.*{IDS[4]}"):
        PneumothoraxDataset(root=str(tmp_path), image_size=4)


def test_missing_pydicom_is_explained(root, monkeypatch):
    monkeypatch.setitem(sys.modules, "pydicom", None)
    with pytest.raises(ImportError, match="pip install pydicom"):
        PneumothoraxDataset(root=root, image_size=4)


# Pixels -----------------------------------------------------------------------------------

def _single(root, pixels, photometric="MONOCHROME2", **elements):
    _dicom(_image_path(root, 0, "manual"), pixels, photometric, **elements)
    _csv(os.path.join(root, "raw", "stage_2_train.csv"), ANNOTATIONS[:1])
    return PneumothoraxDataset(root=root, image_size=4)[0]["inputs"]["x"]


@pytest.mark.parametrize("photometric, elements, increasing", [
    ("MONOCHROME2", {}, True),
    ("MONOCHROME1", {}, False),  # inverted: high values are dark
    ("MONOCHROME2", {"RescaleSlope": -1, "RescaleIntercept": 4000}, False),
])
def test_pixels_are_rescaled_to_the_unit_range(tmp_path, photometric, elements, increasing):
    x = _single(str(tmp_path), _gradient(), photometric, **elements)
    assert x.shape == (3, 4, 4) and x.dtype == torch.float32
    assert torch.equal(x[0], x[1]) and torch.equal(x[0], x[2])
    flat = x[0].flatten()  # the stored gradient grows along the flattened image
    assert flat.min() == 0 and flat.max() == 1
    assert torch.all(flat.diff() > 0) if increasing else torch.all(flat.diff() < 0)


@pytest.mark.parametrize("photometric, value", [("MONOCHROME2", 0.0), ("MONOCHROME1", 1.0)])
def test_constant_image_has_no_contrast_to_stretch(tmp_path, photometric, value):
    x = _single(str(tmp_path), np.full((4, 4), 700), photometric)
    assert torch.all(x == value)


@pytest.mark.parametrize("image_size", [2, 9])
def test_items_are_resized(root, image_size):
    dataset = PneumothoraxDataset(root=root, image_size=image_size)
    assert dataset.shape == (6, 3, image_size, image_size)


class MeanPixel(torch.nn.Module):
    filename = "mean_pixel.pt"

    def forward(self, x):
        return x.mean(dim=(1, 2, 3)).unsqueeze(1)


def test_precomputed_embeddings_are_served_without_reading_dicoms(root, monkeypatch):
    dataset = PneumothoraxDataset(root=root, image_size=4)
    expected = dataset[2]["inputs"]["x"].mean()
    dataset.precompute_embeddings(MeanPixel(), batch_size=4)
    monkeypatch.setitem(sys.modules, "pydicom", None)
    assert torch.allclose(dataset[2]["inputs"]["x"], expected.reshape(1))


# Cache ------------------------------------------------------------------------------------

def test_cache_is_reused_and_keyed_by_image_size(root, monkeypatch):
    first = PneumothoraxDataset(root=root, image_size=4)
    with monkeypatch.context() as patch:  # no rebuild, so no DICOM header is read again
        patch.setattr(PneumothoraxDataset, "_read_metadata", lambda *a: pytest.fail("rebuilt"))
        again = PneumothoraxDataset(root=root, image_size=4)
    other = PneumothoraxDataset(root=root, image_size=8)
    assert again.processed_dir == first.processed_dir != other.processed_dir
    assert again.metadata.equals(first.metadata)
    assert other[0]["inputs"]["x"].shape == (3, 8, 8)


def test_default_root_is_under_the_data_root(tmp_path, monkeypatch):
    monkeypatch.setattr(pneumothorax, "DATA_ROOT", str(tmp_path))
    _fake_siim(str(tmp_path / "pneumothorax"))
    assert PneumothoraxDataset(image_size=4).root_dir == str(tmp_path / "pneumothorax")


# Download ---------------------------------------------------------------------------------

def _kaggle(monkeypatch, competition=True, dataset=True, fail=None):
    """A KaggleHub, with the real signatures, whose downloads write the files the real
    ones hold; returns its calls."""
    calls = []

    def competition_download(handle, path=None, *, force_download=False, output_dir=None):
        calls.append(("competition", handle, path, output_dir))
        if fail == "competition":
            raise PermissionError("403: rules not accepted")
        if competition:
            _csv(os.path.join(output_dir, path))

    def dataset_download(handle, path=None, *, force_download=False, output_dir=None):
        calls.append(("dataset", handle, output_dir))
        if dataset:
            _fake_siim(os.path.dirname(output_dir), csv=None)
            _csv(os.path.join(output_dir, "train-rle.csv"))  # the re-host's own stage-1 labels

    hub = SimpleNamespace(competition_download=competition_download, dataset_download=dataset_download)
    monkeypatch.setitem(sys.modules, "kagglehub", hub)
    return calls


def test_download_fetches_labels_then_images_into_raw(tmp_path, monkeypatch):
    calls = _kaggle(monkeypatch)
    dataset = PneumothoraxDataset(root=str(tmp_path), image_size=4)
    raw = str(tmp_path / "raw")
    assert [call[0] for call in calls] == ["competition", "dataset"]
    assert calls[0][2:] == ("stage_2_train.csv", raw) and calls[1][2] == raw
    assert os.path.isfile(dataset.raw_paths[0])
    assert sorted(_labels(dataset)) == sorted(LABELS)


def test_download_keeps_manually_placed_labels(tmp_path, monkeypatch):
    calls = _kaggle(monkeypatch)
    _csv(tmp_path / "raw" / "stage_2_train.csv", ANNOTATIONS[:2])
    assert len(PneumothoraxDataset(root=str(tmp_path), image_size=4)) == 2
    assert [call[0] for call in calls] == ["dataset"]


def test_failed_download_explains_the_manual_route(tmp_path, monkeypatch):
    calls = _kaggle(monkeypatch, fail="competition")
    with pytest.raises(RuntimeError, match="accept the competition rules") as error:
        PneumothoraxDataset(root=str(tmp_path), image_size=4)
    assert isinstance(error.value.__cause__, PermissionError)
    assert str(tmp_path / "raw") in str(error.value)
    assert [call[0] for call in calls] == ["competition"]  # the large archive is not fetched


def test_incomplete_download_is_refused(tmp_path, monkeypatch):
    _kaggle(monkeypatch, dataset=False)
    with pytest.raises(RuntimeError, match="do not contain both"):
        PneumothoraxDataset(root=str(tmp_path), image_size=4)


def test_missing_kagglehub_is_explained(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "kagglehub", None)
    with pytest.raises(ImportError, match="pip install kagglehub"):
        PneumothoraxDataset(root=str(tmp_path), image_size=4)


# DataModule -------------------------------------------------------------------------------

def test_datamodule_splits_every_image_once_and_batches(root):
    dm = PneumothoraxDataModule(root=root, image_size=4, val_size=1, test_size=2, batch_size=2, seed=0)
    dm.setup()
    splits = [list(getattr(dm, f"{s}set").indices) for s in ("train", "val", "test")]
    assert [len(s) for s in splits] == [3, 1, 2]
    assert sorted(sum(splits, [])) == list(range(6))
    batch = next(iter(dm.train_dataloader()))
    assert batch["inputs"]["x"].shape == (2, 3, 4, 4)
    assert batch["concepts"]["c"].shape == (2, 1)


def test_datamodule_max_samples_keeps_metadata_aligned(root):
    dm = PneumothoraxDataModule(root=root, image_size=4, max_samples=4, seed=0)
    data = dm.dataset
    assert len(data) == len(data.metadata) == 4
    stems = [os.path.basename(path)[:-len(".dcm")] for path in data.input_data]
    assert stems == list(data.metadata["image_id"])
    assert _labels(data) == [LABELS[IDS.index(i)] for i in stems]
