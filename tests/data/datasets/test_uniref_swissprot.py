"""Tests for UniRefSwissProtDataset and its DataModule, on tiny fake Swiss-Prot and UniRef50 files."""
import gzip
import io
import os

import numpy as np
import pytest

pytest.importorskip("Bio")  # Biopython computes the 14 properties

from torch_concepts.data import UniRefSwissProtDataModule, UniRefSwissProtDataset
from torch_concepts.data.datasets.uniref_swissprot import (
    BIOPYTHON_CONCEPTS, PROPERTY_MAX, PROPERTY_MIN, _swissprot_records)

SEQUENCE = "MKVLAAGIVGLLLAQPSTW"


def _swissprot_entry(accession, name, sequence, go_term):
    return (f"ID   {name}   Reviewed;   {len(sequence)} AA.\nAC   {accession};\nOS   Homo sapiens (Human).\n"
            f"DR   GO; GO:0005524; F:{go_term}; IEA:x.\nSQ   SEQUENCE   {len(sequence)} AA;\n"
            f"     {sequence}\n//\n")


def _uniref_member(tag, accession, sequence=None):
    sequence_xml = f'<sequence length="{len(sequence)}" checksum="x">{sequence}</sequence>' if sequence else ""
    if accession:
        reference = (f'<dbReference type="UniProtKB ID" id="{accession}_X">'
                     f'<property type="UniProtKB accession" value="{accession}"/></dbReference>')
    else:  # UniParc only
        reference = '<dbReference type="UniParc ID" id="UPI1"></dbReference>'
    return f"<{tag}>{reference}{sequence_xml}</{tag}>"


def _uniref_entry(cluster, name, taxon, *members):
    return (f'<entry id="UniRef50_{cluster}"><name>Cluster: {name}</name>'
            f'<property type="common taxon" value="{taxon}"/>{"".join(members)}</entry>')


SWISSPROT = (_swissprot_entry("P1", "A_HUMAN", SEQUENCE, "ATP binding")
             + _swissprot_entry("P2", "B_HUMAN", "W" + SEQUENCE[1:], "ATP binding")  # differs from P1 in the first residue
             + _swissprot_entry("P3", "C_HUMAN", "GGGGSSSS", "GTP binding"))  # in no cluster
UNIREF = ('<?xml version="1.0"?><UniRef50 xmlns="http://uniprot.org/uniref">'
          + _uniref_entry("A", "kinase", "Eukaryota", _uniref_member("representativeMember", "P1", SEQUENCE),
                          _uniref_member("member", "P2"))
          + _uniref_entry("B", "other", "Bacteria", _uniref_member("representativeMember", "Q9", "MMMMGGGGAAAA"))
          + _uniref_entry("C", "parc", "Bacteria", _uniref_member("representativeMember", None, "WWWWWWWW"))
          + _uniref_entry("D", "twin", "Archaea", _uniref_member("representativeMember", "Q8", SEQUENCE))
          # the first 16 residues of SEQUENCE, then something else: a duplicate once truncated to 16
          + _uniref_entry("E", "prefix", "Bacteria", _uniref_member("representativeMember", "Q7", SEQUENCE[:16] + "WWW"))
          + "</UniRef50>")


@pytest.fixture
def root(tmp_path):
    with gzip.open(tmp_path / "uniprot_sprot.dat.gz", "wt") as f:
        f.write(SWISSPROT)
    with gzip.open(tmp_path / "uniref50.xml.gz", "wb") as f:
        f.write(UNIREF.encode())
    return str(tmp_path)


def make(root, **kwargs):
    kwargs = {"max_seq_length": 16, "min_concept_count": None,
              "normalize": False, **kwargs}
    return UniRefSwissProtDataset(root=root, **kwargs)


def test_records_and_concepts(root):
    dataset = make(root)
    # P1 and P2 are in cluster A and P3 in none; Q9, Q8 and Q7 are added;
    # the UniParc-only representative has no accession and is skipped;
    # Q8 and Q7 have the same first 16 residues as P1 and are removed
    assert len(dataset) == 4
    assert dataset.annotations.labels[:14] == BIOPYTHON_CONCEPTS
    assert "cluster_name kinase" in dataset.annotations.labels  # without the XML "Cluster: " prefix
    assert not any(label.endswith("UNKNOWN") for label in dataset.annotations.labels)
    assert tuple(dataset.concepts.shape) == (4, 21)
    sequences = sorted(dataset[i]["inputs"]["x"] for i in range(4))
    assert sequences == sorted([SEQUENCE[:16], "W" + SEQUENCE[1:16], "GGGGSSSS", "MMMMGGGGAAAA"])  # truncated to max_seq_length
    assert dataset[0]["concepts"]["c"].shape == (21,)


def test_max_sequences_limits_the_total(root):
    # half from Swiss-Prot (P1) and half from UniRef50 (Q9, the first representative not in it)
    dataset = make(root, max_sequences=2)
    assert sorted(dataset[i]["inputs"]["x"] for i in range(len(dataset))) == [SEQUENCE[:16], "MMMMGGGGAAAA"]
    assert "cluster_name kinase" in dataset.annotations.labels  # P1 is found in cluster A


def test_duplicates_are_removed(root):
    # Q8 has the sequence of P1 and Q7 its first max_seq_length residues: P1 is kept
    labels = make(root).annotations.labels
    assert "cluster_name kinase" in labels
    assert "cluster_name twin" not in labels
    assert "cluster_name prefix" not in labels


def test_rare_categories_become_unknown(root):
    labels = make(root, min_concept_count=2).annotations.labels
    assert "cluster_name kinase" in labels  # in the two Swiss-Prot records of cluster A
    assert "cluster_name other" not in labels


def test_rarity_is_counted_over_swiss_prot_only(root):
    labels = make(root, min_concept_count=1).annotations.labels
    assert "cluster_name kinase" in labels
    assert "cluster_name other" not in labels  # only the UniRef50-only record Q9 has it
    assert "cluster_name other" in make(root).annotations.labels  # no filter: every category


def test_go_terms_are_in_case_insensitive_order():
    entry = ("ID   A_HUMAN   Reviewed;   3 AA.\nAC   P1;\nOS   Homo sapiens (Human).\n"
             "DR   GO; GO:0000001; F:DNA binding; IEA:x.\n"
             "DR   GO; GO:0000002; F:alkylbase activity; IEA:x.\nSQ   SEQUENCE   3 AA;\n     MKV\n//\n")
    (_, fields), = _swissprot_records(io.StringIO(entry))
    assert fields["molecular_function"] == "alkylbase activity [GO:0000002]; DNA binding [GO:0000001]"


def test_categorical_encoding(root):
    dataset = make(root, one_hot_encoding=False)
    assert dataset.annotations.labels[14:] == ["cluster_name", "biological_process", "cellular_component",
                                               "molecular_function", "organism", "taxon"]
    assert set(dataset.annotations.types[14:]) <= {"categorical", "binary"}


def test_normalization_uses_the_fixed_limits(root):
    raw = make(root).concepts.tensor[:, :14].numpy()
    normalized = make(root, normalize=True).concepts.tensor[:, :14].numpy()
    np.testing.assert_allclose(normalized, (raw - PROPERTY_MIN) / (PROPERTY_MAX - PROPERTY_MIN), rtol=1e-5)


def test_cache_is_reused(root):
    first = make(root)
    again = make(root, one_hot_encoding=False)  # another encoding of the same proteins
    assert again.processed_dir == first.processed_dir  # the SQLite file is shared
    assert os.path.exists(first.processed_paths[0])


def test_datamodule_batches(root):
    datamodule = UniRefSwissProtDataModule(
        root=root, max_seq_length=16, min_concept_count=None,
        val_size=1, test_size=1, batch_size=2)
    datamodule.setup()
    batch = next(iter(datamodule.train_dataloader()))
    assert len(batch["inputs"]["x"]) == 2 and isinstance(batch["inputs"]["x"][0], str)
    assert batch["concepts"]["c"].shape[0] == 2
