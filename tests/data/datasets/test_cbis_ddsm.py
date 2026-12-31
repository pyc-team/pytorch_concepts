"""CBIS-DDSM dataset and datamodule, offline: case-description CSVs with the
source's headers and quirks, tiny DICOMs written with pydicom, and a fake
TCIA/NBIA server for ``download()``."""
import io
import math
import os
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest
import torch
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from torch_concepts.data.datamodules.cbis_ddsm import CBISDDSMDataModule
from torch_concepts.data.datasets import cbis_ddsm
from torch_concepts.data.datasets.cbis_ddsm import CBISDDSMDataset
from torch_concepts.data.splitters import RandomSplitter

HEADER = {  # as in the official CSVs, density spelled differently in each
    "mass": ["patient_id", "breast_density", "left or right breast", "image view",
             "abnormality id", "abnormality type", "mass shape", "mass margins", "assessment",
             "pathology", "subtlety", "image file path", "cropped image file path",
             "ROI mask file path"],
    "calcification": ["patient_id", "breast density", "left or right breast", "image view",
                      "abnormality id", "abnormality type", "calc type", "calc distribution",
                      "assessment", "pathology", "subtlety", "image file path",
                      "cropped image file path", "ROI mask file path"],
}
ROWS = {  # patient, density, side, view, abnormality, 2 descriptors, assessment, pathology, subtlety
    ("mass", "train"): [
        ("P_00001", "3", "LEFT", "CC", "1", "IRREGULAR-ARCHITECTURAL_DISTORTION", "SPICULATED", "4", "MALIGNANT", "4"),
        ("P_00001", "3", "LEFT", "CC", "2", "OVAL", "CIRCUMSCRIBED", "3", "BENIGN", "2"),
        ("P_00004", "0", "RIGHT", "MLO", "1", "N/A", "", "0", "BENIGN_WITHOUT_CALLBACK", "5"),
        ("P_00009", "", "LEFT", "MLO", "1", "LOBULATED", "ILL_DEFINED-OBSCURED", "5", "MALIGNANT", "1"),
        ("P_00009", "2", "LEFT", "MLO", "1", "ROUND", " OBSCURED ", "4", "BENIGN", "3"),  # same identity
        ("P_00010", "1", "RIGHT", "CC", "1", "OVAL", "OBSCURED", "2", "BENIGN", "2"),
    ],
    ("mass", "test"): [
        ("P_00016", "4", "LEFT", "CC", "1", "OVAL", "MICROLOBULATED", "4", "BENIGN", "3"),
        ("P_00017", "2", "RIGHT", "CC", "1", "IRREGULAR", "SPICULATED", "5", "MALIGNANT", "5"),
    ],
    ("calcification", "train"): [
        ("P_00005", "3", "RIGHT", "CC", "1", "AMORPHOUS-PLEOMORPHIC", "CLUSTERED", "3", "MALIGNANT", "3"),
        ("P_00007", "4", "LEFT", "MLO", "1", "LUCENT_CENTER", "N/A", "2", "BENIGN_WITHOUT_CALLBACK", "4"),
        ("P_00008", "1", "LEFT", "CC", "2", "", "SEGMENTAL", "4", "BENIGN", "2"),
    ],
    ("calcification", "test"): [
        ("P_00038", "2", "LEFT", "CC", "1", "PUNCTATE-ROUND_AND_REGULAR", "CLUSTERED", "4", "BENIGN", "3"),
    ],
}
SELECTIONS = {("mass", "train"): 1, ("mass", "test"): 2, ("calcification", "train"): 3,
              ("calcification", "test"): 4}
DESCRIPTIONS = {"full": "full mammogram images", "cropped": "cropped images", "mask": "ROI mask images"}
SHAPES = {"full": (6, 5), "cropped": (3, 4), "mask": (3, 4)}


def _dicom(pixels, photometric="MONOCHROME2", bits=16, signed=False, **elements):
    pixels = np.asarray(pixels)
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID, ds.SOPInstanceUID = SecondaryCaptureImageStorage, generate_uid()
    ds.Rows, ds.Columns = pixels.shape[-2:]
    if pixels.ndim == 3:
        ds.NumberOfFrames = pixels.shape[0]
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, bits, bits - 1, int(signed)
    for name, value in elements.items():
        if value is not None:
            setattr(ds, name, value)
    ds.PixelData = pixels.astype(np.int16 if signed else np.uint16).tobytes()
    buffer = io.BytesIO()
    ds.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()


def _image(suffix, image_type, value, **elements):
    """A DICOM of one product, filled with `value`, with the header of its series."""
    headers = dict(StudyInstanceUID=suffix[0], SeriesInstanceUID=suffix[1],
                   SeriesDescription=DESCRIPTIONS[image_type])
    headers.update(elements)
    return _dicom(np.full(SHAPES[image_type], value), **headers)


def _source(kind="mass", split="train", rows=None):
    """A selection's CSV and the DICOMs it references: (table, images, values), with
    images {(study, series, filename): (image type, fill value)} and values the fill
    value of each row's full, cropped and mask image."""
    rows = ROWS[kind, split] if rows is None else rows
    selection = SELECTIONS[kind, split]
    fulls, records, images, values = {}, [], {}, []
    for r, (patient, density, side, view, abnormality, *rest) in enumerate(rows):
        k = fulls.setdefault((patient, side, view), len(fulls))
        case = f"{'Mass' if kind == 'mass' else 'Calc'}-{split.title()}_{patient}_{side}_{view}"
        roi = (f"1.{selection}.2.{r}", f"1.{selection}.2.{r}.1")
        suffixes = {"full": (f"1.{selection}.1.{k}", f"1.{selection}.1.{k}.1", "000000.dcm"),
                    "cropped": (*roi, "000000.dcm"), "mask": (*roi, "000001.dcm")}
        value = {t: 1000 * selection + 100 * n + (k if t == "full" else r)
                 for n, t in enumerate(suffixes)}
        images.update({s: (t, value[t]) for t, s in suffixes.items()})
        values.append(value)
        references = [(case if t == "full" else f"{case}_{abnormality}") + "/" + "/".join(s)
                      for t, s in suffixes.items()]
        descriptors, (assessment, pathology, subtlety) = rest[:2], rest[2:]
        records.append([patient, density, side, view, abnormality, kind, *descriptors,
                        assessment, pathology, subtlety, *references])
    table = pd.DataFrame(records, columns=HEADER[kind])
    # Quirks of the source: a trailing newline in a cell, and Windows separators
    table.iloc[0, 12] += "\n"
    if len(table) > 1:
        table.iloc[1, 13] = table.iloc[1, 13].replace("/", "\\")
    return table, images, pd.DataFrame(values)


def _csv_name(kind, split):
    return f"{'mass' if kind == 'mass' else 'calc'}_case_description_{split}_set.csv"


def _write_csv(root, table, kind="mass", split="train"):
    os.makedirs(os.path.join(root, "raw"), exist_ok=True)
    table.to_csv(os.path.join(root, "raw", _csv_name(kind, split)), index=False)


def _write_images(root, images, prefix="CBIS-DDSM"):
    for suffix, (image_type, value) in images.items():
        path = os.path.join(root, prefix, *suffix)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(_image(suffix, image_type, value))


def _fake_cbis(root, kind="mass", split="train", rows=None):
    table, images, values = _source(kind, split, rows)
    _write_csv(root, table, kind, split)
    _write_images(root, images)
    return values


@pytest.fixture
def root(tmp_path):
    _fake_cbis(str(tmp_path))
    return str(tmp_path)


def _refuse(*args, **kwargs):
    raise AssertionError("download attempted")


@pytest.fixture(autouse=True)
def _no_download(monkeypatch):
    monkeypatch.setattr(cbis_ddsm, "urlopen", _refuse)


def _state(dataset, row, label):
    value = dataset.concepts.tensor[row, dataset.annotations.get_index(label)].item()
    return None if math.isnan(value) else dataset.annotations.get_label_state(label, int(value))


def _family(dataset, row, family):
    """{state: indicator} of a descriptor family, with None for unknown."""
    values = {}
    for label in dataset.concept_names:
        if label.startswith(family + "."):
            value = dataset.concepts.tensor[row, dataset.annotations.get_index(label)].item()
            values[label[len(family) + 1:]] = None if math.isnan(value) else value
    return values


def _only(states, family_values, rest=0.0):
    return {state: 1.0 if state in states else rest for state in family_values}


# Concepts and metadata ----------------------------------------------------------------------

def test_mass_concepts_follow_the_csv(root):
    dataset = CBISDDSMDataset(root=root)
    assert len(dataset) == 6
    assert [_state(dataset, 2, label) for label in ("breast_density", "assessment", "pathology")] == [
        "0", "0", "BENIGN_WITHOUT_CALLBACK"]
    assert _state(dataset, 3, "breast_density") is None  # blank cell: unknown
    assert _state(dataset, 0, "subtlety") == "4"
    shape = _family(dataset, 0, "mass_shape")
    assert shape == _only({"IRREGULAR", "ARCHITECTURAL_DISTORTION"}, shape)
    # explicit N/A has its own indicator, and leaves the others unknown
    shape = _family(dataset, 2, "mass_shape")
    assert shape == _only({"N/A"}, shape, rest=None)
    margin = _family(dataset, 2, "mass_margin")
    assert set(margin.values()) == {None}  # blank: all unknown
    margin = _family(dataset, 3, "mass_margin")
    assert margin == _only({"ILL_DEFINED", "OBSCURED"}, margin)
    margin = _family(dataset, 4, "mass_margin")
    assert margin == _only({"OBSCURED"}, margin)  # padding ignored
    assert not any(label.startswith("calcification") for label in dataset.concept_names)


def test_calcification_concepts_follow_the_csv(tmp_path):
    _fake_cbis(str(tmp_path), "calcification")
    dataset = CBISDDSMDataset(root=str(tmp_path), abnormality_type="calcification")
    assert _state(dataset, 1, "breast_density") == "4"  # read from the "breast density" header
    kind = _family(dataset, 0, "calcification_type")
    assert kind == _only({"AMORPHOUS", "PLEOMORPHIC"}, kind)
    kind = _family(dataset, 1, "calcification_type")
    assert kind == _only({"LUCENT_CENTER"}, kind)  # not the other legacy spelling
    distribution = _family(dataset, 1, "calcification_distribution")
    assert distribution == _only({"N/A"}, distribution, rest=None)
    assert set(_family(dataset, 2, "calcification_type").values()) == {None}


def test_metadata_keeps_the_source_and_identifies_samples(root):
    dataset = CBISDDSMDataset(root=root)
    metadata, (table, _, _) = dataset.metadata, _source()
    assert list(metadata["source_row"]) == list(range(6))
    assert set(metadata["split"]) == {"train"}
    assert metadata["cropped_image_file_path"][0] == table.iloc[0, 12]  # raw, trailing newline kept
    assert metadata["mass_margins"][4] == " OBSCURED "
    assert metadata["sample_id"][3] == "mass/train/P_00009/LEFT/MLO/1/0"
    assert metadata["sample_id"][4] == "mass/train/P_00009/LEFT/MLO/1/1"
    assert metadata["sample_id"].is_unique


@pytest.mark.parametrize("image_type", ["full", "cropped", "mask"])
def test_items_are_the_selected_product_at_native_size(tmp_path, image_type):
    values = _fake_cbis(str(tmp_path))
    dataset = CBISDDSMDataset(root=str(tmp_path), image_type=image_type)
    assert dataset.shape == (6, 1, *SHAPES[image_type])
    for row in range(6):
        x = dataset[row]["inputs"]["x"]
        assert x.dtype == torch.float32
        assert torch.all(x == values[image_type][row])
        path = Path(dataset.input_data[row])
        assert not path.is_absolute() and path.parts[0] == "CBIS-DDSM"


@pytest.mark.parametrize("subset, expected", [
    (["density", "pathology"], ["breast_density", "pathology"]),
    (["mass_margin"], [f"mass_margin.{s}" for s in cbis_ddsm.DESCRIPTOR_STATES["mass_margin"]]),
])
def test_concept_subset_accepts_groups(root, subset, expected):
    full = CBISDDSMDataset(root=root)
    dataset = CBISDDSMDataset(root=root, concept_subset=subset)
    assert dataset.concept_names == expected
    columns = [full.annotations.get_index(label) for label in expected]
    torch.testing.assert_close(dataset.concepts.tensor, full.concepts.tensor[:, columns], equal_nan=True)


def test_radiological_group_leaves_out_the_pathology(root):
    names = CBISDDSMDataset(root=root, concept_subset=["radiological"]).concept_names
    assert "pathology" not in names and "breast_density" in names and "mass_shape.OVAL" in names


# Malformed sources ---------------------------------------------------------------------------

def _set(column, row, value):
    def corrupt(table):
        table.loc[row, column] = value
        return table
    return corrupt


@pytest.mark.parametrize("corrupt, match", [
    (lambda t: t.drop(columns=["mass margins"]), r"missing columns: \['mass_margins'\]"),
    (lambda t: t.assign(**{"Patient ID": "x"}), "Duplicate normalized columns"),
    (_set("abnormality id", 2, " "), "Blank CBIS-DDSM sample identifiers"),
    (_set("abnormality type", 0, "calcification"), "Unexpected abnormality_type"),
    (_set("assessment", 1, "6"), r"Unknown CBIS-DDSM assessment values: \['6'\]"),
    (_set("mass shape", 1, "OVAL-STAR"), "Unknown or mixed CBIS-DDSM mass_shape: 'OVAL-STAR'"),
    (_set("mass margins", 1, "N/A-OBSCURED"), "Unknown or mixed CBIS-DDSM mass_margins"),
])
def test_malformed_csv_is_refused(tmp_path, corrupt, match):
    table, images, _ = _source()
    _write_csv(str(tmp_path), corrupt(table))
    _write_images(str(tmp_path), images)
    with pytest.raises(ValueError, match=match):
        CBISDDSMDataset(root=str(tmp_path))


def test_two_local_copies_of_an_image_are_ambiguous(root):
    _, images, _ = _source()
    _write_images(root, images, prefix="second_export")
    with pytest.raises(ValueError, match="Ambiguous DICOM reference"):
        CBISDDSMDataset(root=root)


@pytest.mark.parametrize("argument", [{"abnormality_type": "masses"}, {"split": "val"},
                                      {"image_type": "roi"}])
def test_unknown_selection_is_refused(tmp_path, argument):
    with pytest.raises(ValueError, match="must be"):
        CBISDDSMDataset(root=str(tmp_path), **argument)


# Pixels ----------------------------------------------------------------------------------------

def _one_image(root, data):
    """A one-row selection whose cropped image is the DICOM `data`."""
    table, images, _ = _source(rows=ROWS["mass", "train"][:1])
    _write_csv(root, table)
    _write_images(root, images)
    crop = next(suffix for suffix, (kind, _) in images.items() if kind == "cropped")
    with open(os.path.join(root, "CBIS-DDSM", *crop), "wb") as f:
        f.write(data)
    return CBISDDSMDataset(root=root)


@pytest.mark.parametrize("pixels, photometric, bits, signed, expected", [
    ([[10, 20]], "MONOCHROME2", 12, False, [[10, 20]]),
    ([[10, 20]], "MONOCHROME1", 12, False, [[4085, 4075]]),  # the declared range, not the extrema
    ([[-5, 3]], "MONOCHROME1", 8, True, [[4, -4]]),
])
def test_pixels_keep_the_stored_range(tmp_path, pixels, photometric, bits, signed, expected):
    dataset = _one_image(str(tmp_path), _dicom(pixels, photometric, bits, signed))
    assert dataset[0]["inputs"]["x"].tolist() == [expected]


@pytest.mark.parametrize("data, match", [
    (_dicom([[1, 2]], "RGB"), "Expected monochrome"),
    (_dicom(np.zeros((2, 3, 4))), "single grayscale frame"),
], ids=["rgb", "volume"])
def test_unexpected_images_are_refused(tmp_path, data, match):
    dataset = _one_image(str(tmp_path), data)
    with pytest.raises(ValueError, match=match):
        dataset[0]


def test_missing_pydicom_is_explained(root, monkeypatch):
    dataset = CBISDDSMDataset(root=root)
    monkeypatch.setitem(sys.modules, "pydicom", None)
    with pytest.raises(ImportError, match="pip install pydicom"):
        dataset[0]


class Scale:
    """A transform with a stable text form, as the cache key needs."""

    def __init__(self, factor):
        self.factor = factor

    def __call__(self, x):
        return x * self.factor

    def __repr__(self):
        return f"Scale({self.factor})"


def test_transform_is_applied_and_keys_the_cache(root, monkeypatch):
    plain = CBISDDSMDataset(root=root)
    scaled = CBISDDSMDataset(root=root, transform=Scale(2))
    assert torch.equal(scaled[1]["inputs"]["x"], 2 * plain[1]["inputs"]["x"])
    assert scaled.processed_dir != plain.processed_dir
    monkeypatch.setattr(CBISDDSMDataset, "build", lambda self: pytest.fail("rebuilt"))
    assert CBISDDSMDataset(root=root, transform=Scale(2)).processed_dir == scaled.processed_dir


def test_plain_function_transform_is_accepted(root):
    def preprocess(image):
        return image * 2
    assert CBISDDSMDataset(root=root, transform=preprocess)[0]["inputs"]["x"].shape == (1, 3, 4)


def test_function_transform_is_keyed_by_the_values_it_uses(root):
    def scale(k):
        return lambda image: image * k

    def scale_default(k):
        def transform(image, k=k):
            return image * k
        return transform
    for make in (scale, scale_default):
        two, again, three = [CBISDDSMDataset(root=root, transform=make(k)).config_id for k in (2, 2, 3)]
        assert two == again != three


def test_lambda_transform_is_refused(root):
    transforms = pytest.importorskip("torchvision.transforms")
    transform = transforms.Compose([transforms.Lambda(lambda image: image * 2)])
    with pytest.raises(TypeError, match="Lambda transform does not show its function"):
        CBISDDSMDataset(root=root, transform=transform)


class MeanPixel(torch.nn.Module):
    filename = "mean_pixel.pt"

    def forward(self, x):
        return x.mean(dim=(1, 2, 3)).unsqueeze(1)


def test_precomputed_embeddings_are_served_without_reading_dicoms(root):
    dataset = CBISDDSMDataset(root=root)
    expected = dataset[3]["inputs"]["x"].mean()
    dataset.precompute_embeddings(MeanPixel(), batch_size=4)
    shutil.rmtree(os.path.join(root, "CBIS-DDSM"))
    assert torch.allclose(dataset[3]["inputs"]["x"], expected.reshape(1))


# Cache -------------------------------------------------------------------------------------------

def test_each_selection_has_its_own_cache(tmp_path, monkeypatch):
    for kind, split in SELECTIONS:
        _fake_cbis(str(tmp_path), kind, split)
    selections = [dict(abnormality_type=kind, split=split, image_type=image_type)
                  for kind, split in SELECTIONS for image_type in ("full", "mask")]
    datasets = [CBISDDSMDataset(root=str(tmp_path), **s) for s in selections]
    assert len({d.processed_dir for d in datasets}) == len(selections)
    assert [len(d) for d in datasets[::2]] == [len(ROWS[key]) for key in SELECTIONS]
    monkeypatch.setattr(CBISDDSMDataset, "build", lambda self: pytest.fail("rebuilt"))
    again = CBISDDSMDataset(root=str(tmp_path), **selections[3])
    assert again.processed_dir == datasets[3].processed_dir
    assert again.metadata.equals(datasets[3].metadata)


def test_cache_survives_moving_the_root_but_not_losing_an_image(tmp_path):
    root, moved = str(tmp_path / "before"), str(tmp_path / "after")
    _fake_cbis(root)
    expected = CBISDDSMDataset(root=root)[5]["inputs"]["x"]
    shutil.move(root, moved)
    dataset = CBISDDSMDataset(root=moved)  # the cache is reused: nothing to download
    assert torch.equal(dataset[5]["inputs"]["x"], expected)
    os.remove(os.path.join(moved, dataset.input_data[5]))
    with pytest.raises(FileNotFoundError, match="Cached CBIS-DDSM DICOM paths no longer exist"):
        CBISDDSMDataset(root=moved)


def test_default_root_is_under_the_data_root(tmp_path, monkeypatch):
    monkeypatch.setattr(cbis_ddsm, "DATA_ROOT", str(tmp_path))
    _fake_cbis(str(tmp_path / "cbis_ddsm"))
    assert CBISDDSMDataset().root_dir == str(tmp_path / "cbis_ddsm")


# Download ------------------------------------------------------------------------------------------

def _zip(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


class FakeTCIA:
    """TCIA's CSV folder and NBIA's getImage, served from memory."""

    def __init__(self, monkeypatch):
        self.csvs, self.series, self.requests, self.short = {}, {}, [], False
        monkeypatch.setattr(cbis_ddsm, "urlopen", self.urlopen)

    def urlopen(self, url, timeout):
        self.requests.append(url)
        if url.startswith(cbis_ddsm.NBIA_URL):
            body = self.series.get(parse_qs(urlparse(url).query)["SeriesInstanceUID"][0])
        else:
            body = self.csvs.get(url.rpartition("/")[2])
        if body is None:
            raise HTTPError(url, 404, "Not Found", None, None)
        response = io.BytesIO(body)
        response.headers = {"Content-Length": str(len(body) + self.short)}
        return response

    def publish(self, table, images, kind="mass", split="train"):
        """Serve the CSV and every series, each instance under its own name."""
        self.csvs[_csv_name(kind, split)] = table.to_csv(index=False).encode()
        by_series = {}
        for (study, series, name), (image_type, value) in images.items():
            by_series.setdefault(series, {})[name] = _image((study, series), image_type, value)
        for series, members in by_series.items():
            self.series[series] = _zip({**members, "LICENSE": b"CC BY 3.0"})


def _series_requested(server):
    return sorted(parse_qs(urlparse(url).query)["SeriesInstanceUID"][0]
                  for url in server.requests if url.startswith(cbis_ddsm.NBIA_URL))


def test_download_fetches_the_csv_and_only_the_selected_images(tmp_path, monkeypatch):
    server = FakeTCIA(monkeypatch)
    table, images, values = _source()
    server.publish(table, images)
    dataset = CBISDDSMDataset(root=str(tmp_path), image_type="cropped")
    assert _series_requested(server) == [f"1.1.2.{r}.1" for r in range(6)]  # no full mammograms
    assert [dataset[row]["inputs"]["x"][0, 0, 0].item() for row in range(6)] == list(values["cropped"])
    assert all(Path(path).parts[0] == "images" for path in dataset.input_data)
    assert os.path.isfile(dataset.raw_paths[0])
    assert (tmp_path / "raw" / "TCIA_LICENSE").read_bytes() == b"CC BY 3.0"
    # only the requested instance of each series is kept, and no temporary file
    assert sorted(p.name for p in (tmp_path / "images").rglob("*") if p.is_file()) == ["000000.dcm"] * 6
    requests = len(server.requests)
    CBISDDSMDataset(root=str(tmp_path), image_type="cropped")
    assert len(server.requests) == requests


def test_download_fetches_only_missing_images(tmp_path, monkeypatch):
    server = FakeTCIA(monkeypatch)
    table, images, _ = _source()
    server.publish(table, images)
    _write_csv(str(tmp_path), table)
    _write_images(str(tmp_path), {s: v for s, v in images.items() if s[0] != "1.1.2.3"})
    dataset = CBISDDSMDataset(root=str(tmp_path), image_type="mask")
    assert _series_requested(server) == ["1.1.2.3.1"]
    assert Path(dataset.input_data[3]).parts[0] == "images"


ROI = ("1.1.2.0", "1.1.2.0.1")


def _crop(**elements):
    return _image(ROI, "cropped", 7, **elements)


def _mask(**elements):
    return _image(ROI, "mask", 9, **elements)


@pytest.mark.parametrize("image_type, members, value", [
    ("cropped", lambda: {"000000.dcm": _crop(), "000001.dcm": _mask()}, 7),
    ("mask", lambda: {"000000.dcm": _crop(), "000001.dcm": _mask()}, 9),
    # NBIA renamed the only instance: it is the one requested
    ("cropped", lambda: {"sub/1-1.dcm": _crop()}, 7),
    # NBIA renamed both: the product label decides, whatever the order
    ("cropped", lambda: {"00000001.dcm": _mask(SeriesDescription=" ROI  Mask images"),
                         "00000002.dcm": _crop(SeriesDescription="Cropped Images")}, 7),
    ("mask", lambda: {"00000001.dcm": _crop(), "00000002.dcm": _mask()}, 9),
])
def test_download_maps_series_instances_to_the_csv(tmp_path, monkeypatch, image_type, members, value):
    server = FakeTCIA(monkeypatch)
    table, images, _ = _source(rows=ROWS["mass", "train"][:1])
    server.publish(table, images)
    server.series[ROI[1]] = _zip(members())
    dataset = CBISDDSMDataset(root=str(tmp_path), image_type=image_type)
    assert torch.all(dataset[0]["inputs"]["x"] == value)
    expected = table.iloc[0, 12 if image_type == "cropped" else 13].strip().rpartition("/")[2]
    assert Path(dataset.input_data[0]).name == expected  # saved under the CSV's name


@pytest.mark.parametrize("serve", [
    pytest.param(lambda s: s.series.update({ROI[1]: _zip({"00000001.dcm": _crop(SeriesDescription=None),
                                                         "00000002.dcm": _mask(SeriesDescription=None)})}),
                 id="renamed-unlabelled"),
    pytest.param(lambda s: s.series.update({ROI[1]: _zip({"00000001.dcm": _crop(),
                                                         "00000002.dcm": _crop()})}),
                 id="renamed-labelled-twice"),
    pytest.param(lambda s: s.series.update({ROI[1]: _zip({"000000.dcm": _crop(SeriesInstanceUID="9.9")})}),
                 id="other-series"),
    pytest.param(lambda s: s.series.update({ROI[1]: _zip({"000000.dcm": b"not a dicom"})}),
                 id="not-dicom"),
    pytest.param(lambda s: s.series.update({ROI[1]: b"<html>maintenance</html>"}), id="not-zip"),
    pytest.param(lambda s: s.series.pop(ROI[1]), id="not-found"),
    pytest.param(lambda s: setattr(s, "short", True), id="truncated"),
])
def test_failed_image_download_asks_for_manual_acquisition(tmp_path, monkeypatch, serve):
    server = FakeTCIA(monkeypatch)
    table, images, _ = _source(rows=ROWS["mass", "train"][:1])
    server.publish(table, images)
    _write_csv(str(tmp_path), table)  # the CSV is there: only the image transfer is tested
    serve(server)
    with pytest.raises(FileNotFoundError, match="Automatic CBIS-DDSM download failed.*NBIA Data Retriever"):
        CBISDDSMDataset(root=str(tmp_path))
    assert not list(tmp_path.rglob("*.dcm"))  # nothing partial is left to be mistaken for data


def test_series_with_two_requested_instances(tmp_path, monkeypatch):
    """Two rows needing two instances of one series: exact names are required."""
    server = FakeTCIA(monkeypatch)
    table, images, _ = _source(rows=ROWS["mass", "train"][:2])
    table.iloc[1, 12] = table.iloc[0, 13]  # row 1's crop is row 0's mask instance
    server.publish(table, images)
    server.series[ROI[1]] = _zip({"00000001.dcm": _crop(), "00000002.dcm": _mask()})
    with pytest.raises(FileNotFoundError, match="Cannot uniquely map"):
        CBISDDSMDataset(root=str(tmp_path))
    server.series[ROI[1]] = _zip({"000000.dcm": _crop(), "000001.dcm": _mask()})
    dataset = CBISDDSMDataset(root=str(tmp_path))
    assert [dataset[row]["inputs"]["x"][0, 0, 0].item() for row in (0, 1)] == [7, 9]


@pytest.mark.parametrize("served", [None, b"patient_id,assessment\nP_1,3\n"], ids=["missing", "malformed"])
def test_failed_csv_download_is_not_kept(tmp_path, monkeypatch, served):
    server = FakeTCIA(monkeypatch)
    if served is not None:
        server.csvs["mass_case_description_train_set.csv"] = served
    with pytest.raises(FileNotFoundError, match="mass_case_description_train_set.csv manually"):
        CBISDDSMDataset(root=str(tmp_path))
    assert os.listdir(tmp_path / "raw") == []  # a rerun downloads again


@pytest.mark.parametrize("reference", ["000000.dcm", "Mass-Training_P_1/../../000000.dcm"])
def test_reference_without_a_study_and_series_is_refused(tmp_path, monkeypatch, reference):
    server = FakeTCIA(monkeypatch)
    table, images, _ = _source(rows=ROWS["mass", "train"][:1])
    table.iloc[0, 12] = reference
    server.publish(table, images)
    with pytest.raises(ValueError, match="Invalid source DICOM reference"):
        CBISDDSMDataset(root=str(tmp_path))


# DataModule -----------------------------------------------------------------------------------

@pytest.fixture
def both_splits(tmp_path):
    for split in ("train", "test"):
        _fake_cbis(str(tmp_path), "mass", split)
    return str(tmp_path)


def _patients(dm, split):
    subset = getattr(dm, f"{split}set")
    return set(dm.dataset.metadata["patient_id"].iloc[subset.indices]) if subset else set()


def test_datamodule_keeps_the_official_test_and_groups_patients(both_splits):
    dm = CBISDDSMDataModule(root=both_splits, val_size=1, batch_size=2, seed=0, transform=Scale(2))
    dm.setup()
    n_train = len(ROWS["mass", "train"])
    assert list(dm.testset.indices) == list(range(n_train, n_train + 2))
    assert set(dm.dataset.metadata["split"].iloc[dm.testset.indices]) == {"test"}
    train, val = _patients(dm, "train"), _patients(dm, "val")
    assert len(val) == 1 and not train & val
    assert len(dm.trainset) + len(dm.valset) == n_train
    test = CBISDDSMDataset(root=both_splits, split="test", transform=Scale(2))
    torch.testing.assert_close(dm.dataset.concepts.tensor[n_train:], test.concepts.tensor, equal_nan=True)
    assert torch.equal(dm.testset[1]["inputs"]["x"], test[1]["inputs"]["x"])  # transformed too
    batch = next(iter(dm.train_dataloader()))
    assert batch["inputs"]["x"].shape == (2, 1, 3, 4)
    assert batch["concepts"]["c"].shape == (2, len(dm.dataset.concept_names))


def test_datamodule_without_validation_trains_on_the_whole_official_train(both_splits):
    dm = CBISDDSMDataModule(root=both_splits, val_size=0, concept_subset=["pathology"])
    dm.setup()
    assert dm.valset is None and len(dm.trainset) == len(ROWS["mass", "train"])
    assert dm.dataset.concept_names == ["pathology"]


@pytest.mark.parametrize("val_size", [1.0, 4])  # 4 patients in the official train CSV
def test_datamodule_refuses_to_validate_on_every_patient(both_splits, val_size):
    with pytest.raises(ValueError, match="at least one training patient"):
        CBISDDSMDataModule(root=both_splits, val_size=val_size)


def test_datamodule_custom_splitter_overrides_official_membership(both_splits):
    splitter = RandomSplitter(val_size=0.25, test_size=0.25, seed=0)
    dm = CBISDDSMDataModule(root=both_splits, splitter=splitter)
    assert dm.splitter is splitter


def test_datamodule_max_samples_keeps_rows_aligned(both_splits):
    dm = CBISDDSMDataModule(root=both_splits, val_size=1, max_samples=5, seed=2)
    dm.setup()
    data = dm.dataset
    assert len(data) == len(data.metadata) == 5
    assert list(data.input_data) == list(data.metadata["resolved_image_path"])
    rows = []
    for split, official in (("train", "train"), ("val", "train"), ("test", "test")):
        subset = getattr(dm, f"{split}set")
        indices = list(subset.indices) if subset is not None else []
        assert set(data.metadata["split"].iloc[indices]) <= {official}
        rows += indices
    assert sorted(rows) == list(range(5))
