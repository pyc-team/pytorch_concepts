"""BnLearnDataset: samples of a Bayesian network, read from a .bif file (offline)."""
import gzip
import os
import sys

import pytest
import torch

pytest.importorskip("bnlearn")

from torch_concepts.data.datasets import bnlearn as bnlearn_module  # noqa: E402
from torch_concepts.data.datasets.bnlearn import BnLearnDataset  # noqa: E402

# wet copies rain; rain is 'yes' (its first state) with probability 0.9
NETWORK = """network tiny {
}
variable rain {
  type discrete [ 2 ] { yes, no };
}
variable wet {
  type discrete [ 2 ] { yes, no };
}
variable weather {
  type discrete [ 3 ] { sun, cloud, storm };
}
probability ( rain ) {
  table 0.9, 0.1;
}
probability ( wet | rain ) {
  (yes) 1.0, 0.0;
  (no) 0.0, 1.0;
}
probability ( weather ) {
  table 0.5, 0.3, 0.2;
}
"""
AE = {"latent_dim": 2, "epochs": 1}


def _write_network(folder, name="tiny"):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"{name}.bif"), "w") as f:
        f.write(NETWORK)


@pytest.fixture
def tiny(tmp_path):
    _write_network(str(tmp_path))
    return BnLearnDataset("tiny", root=str(tmp_path), n_gen=1000, seed=0, autoencoder_kwargs=AE)


def _column(dataset, name):
    return dataset.concepts[[name]].tensor[:, 0].long()


def test_samples_follow_the_network(tiny):
    rain, weather = _column(tiny, "rain"), _column(tiny, "weather")

    assert torch.equal(_column(tiny, "wet"), rain)
    assert abs(rain.float().mean().item() - 0.9) < 0.04   # a binary concept is 1 in the first state
    for state, p in enumerate([0.5, 0.3, 0.2]):            # categorical states in network order
        assert abs((weather == state).float().mean().item() - p) < 0.05


def test_annotations_graph_and_inputs_mirror_the_network(tiny):
    concepts = {name: (tiny.annotations.concept(name).type, tiny.annotations.concept(name).cardinality)
                for name in tiny.concept_names}
    assert concepts == {"rain": ("binary", 1), "wet": ("binary", 1), "weather": ("categorical", 3)}
    assert {(s, t) for s in tiny.graph.node_names for t in tiny.graph.get_successors(s)} == {("rain", "wet")}
    assert tiny.input_data.shape == (1000, AE["latent_dim"])


def test_missing_bnlearn_is_reported_with_the_fix(monkeypatch, tmp_path):
    _write_network(str(tmp_path))
    monkeypatch.setitem(sys.modules, "bnlearn", None)
    with pytest.raises(ImportError, match="pip install bnlearn"):
        BnLearnDataset("tiny", root=str(tmp_path), n_gen=10, autoencoder_kwargs=AE)


def test_network_missing_from_the_cache_folder_is_downloaded_once(monkeypatch, tmp_path):
    urls = []

    def download(url, folder):
        urls.append(url)
        path = os.path.join(folder, os.path.basename(url))
        with gzip.open(path, "wt") as f:
            f.write(NETWORK)
        return path

    monkeypatch.setattr(bnlearn_module, "download_url", download)
    monkeypatch.setattr(bnlearn_module, "DATA_ROOT", str(tmp_path))
    dataset = BnLearnDataset("remote", n_gen=20, seed=0, autoencoder_kwargs=AE)
    BnLearnDataset("remote", n_gen=20, seed=1, autoencoder_kwargs=AE)   # another configuration, same network

    assert urls == ["https://www.bnlearn.com/bnrepository/remote/remote.bif.gz"]
    assert dataset.root_dir == os.path.join(str(tmp_path), "remote")
    assert [f for f in os.listdir(dataset.root_dir) if f.startswith("remote")] == ["remote.bif"]   # unpacked
    assert dataset.concept_names == ["rain", "wet", "weather"]


def test_builtin_network_is_handed_to_bnlearn_by_name(monkeypatch, tmp_path):
    import bnlearn
    _write_network(str(tmp_path / "files"))
    requested, import_dag = [], bnlearn.import_DAG

    def import_by_name(name, **kwargs):
        requested.append(name)
        return import_dag(str(tmp_path / "files" / "tiny.bif"), **kwargs)

    monkeypatch.setattr(bnlearn, "import_DAG", import_by_name)
    monkeypatch.setattr(bnlearn_module, "download_url", lambda *args: pytest.fail("a builtin needs no download"))
    dataset = BnLearnDataset("asia", root=str(tmp_path / "asia"), n_gen=20, autoencoder_kwargs=AE)
    assert requested == ["asia"] and len(dataset) == 20


def test_dataset_keeps_the_name_of_its_network(tiny, tmp_path):
    assert tiny.raw_paths == [os.path.join(str(tmp_path), "tiny.bif")]
