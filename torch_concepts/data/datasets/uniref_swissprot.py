"""
UniRef50 + Swiss-Prot Dataset

Adapted from Concept Bottleneck Language Models for protein design (CB-pLM), arXiv 2411.06090, Appendix B.1.
"""

import gzip
import hashlib
import logging
import os
import sqlite3
import tempfile
from contextlib import closing
from itertools import islice
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from tqdm import tqdm

from ...annotations import Annotations
from ...env import DATA_ROOT
from ..base.dataset import ConceptDataset
from ..io import download_url

logger = logging.getLogger(__name__)

SOURCE_URLS = {
    "uniprot_sprot.dat.gz": (
        "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
        "knowledgebase/complete/uniprot_sprot.dat.gz"
    ),
    "uniref50.xml.gz": (
        "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.xml.gz"
    ),
}
DESCRIPTOR_FIELDS = (
    "cluster_name", "biological_process", "cellular_component",
    "molecular_function", "organism", "taxon",
)
GO_FIELDS = {
    "P": "biological_process",
    "C": "cellular_component",
    "F": "molecular_function",
}
BIOPYTHON_CONCEPTS = [
    "molecular_weight", "aromaticity", "instability_index", "isoelectric_point",
    "gravy", "charge_at_pH6", "charge_at_pH7", "helix_fraction",
    "turn_structure_fraction", "sheet_structure_fraction",
    "molar_extinction_coefficient_reduced", "molar_extinction_coefficient_oxidized",
    "avg_hydrophilicity", "avg_surface_accessibility",
]
# Fixed minimum and maximum of Lobster's PmlmConceptTokenizerTransform, in the
# order of BIOPYTHON_CONCEPTS. Normalization is (value - min) / (max - min).
PROPERTY_MIN = np.array([260, 0, -101, 4, -4.5, -500, -510, 0, 0, 0, 0, 0, -3, 0.39], dtype="f4")
PROPERTY_MAX = np.array([83158, 1, 566, 12, 4.5, 512, 512, 1, 1, 1, 1332490, 1332490, 3, 1.55], dtype="f4")


def _swissprot_records(handle):
    """Read one Swiss-Prot protein at a time as (sequence, annotation fields)."""
    for line in handle:
        if not line.strip():
            continue
        if not line.startswith("ID   "):
            raise ValueError(f"Invalid Swiss-Prot record: {line.strip()}")
        entry_id = line.split()[1]
        sequence, organism = [], []
        accession = None
        terms = {name: set() for name in GO_FIELDS.values()}
        for line in handle:
            tag, value = line[:2], line[5:].strip()
            if tag == "//":
                break
            if tag == "AC" and not accession:
                accession = value.split(";", 1)[0].strip()
            elif tag == "OS":
                organism.append(value)
            elif tag == "DR" and value.startswith("GO;"):
                _, go_id, term, *_ = (part.strip() for part in value.split(";"))
                aspect, term = term.split(":", 1)
                if aspect in GO_FIELDS:
                    terms[GO_FIELDS[aspect]].add(f"{term} [{go_id}]")
            elif tag == "  ":
                sequence.append("".join(value.split()))
        else:
            raise ValueError("Incomplete Swiss-Prot record: missing //.")
        # UniProt lists the terms of a protein in case-insensitive order, as Lobster's vocabularies do.
        fields = {name: "; ".join(sorted(values, key=str.casefold)) for name, values in terms.items()}
        fields["organism"] = " ".join(organism).removesuffix(".")
        if not accession:
            raise ValueError(f"Swiss-Prot record {entry_id} has no accession.")
        fields["accession"] = accession
        yield "".join(sequence), fields


def _uniref_records(handle):
    """Stream XML members as (accessions, cluster fields, sequence).

    The sequence is that of the representative and None for other members.
    Release each member immediately: even a very large cluster need not fit
    in memory. UniParc-only members have no UniProtKB accession to match.
    """
    context = ElementTree.iterparse(handle, events=("start", "end"))
    _, root = next(context)
    root_name = root.tag.rsplit("}", 1)[-1]
    if root_name not in {"UniRef50", "UniRef"}:
        raise ValueError("Expected a UniRef50 XML document.")
    namespace = root.tag.removesuffix(root_name)
    entry_tag = f"{namespace}entry"
    representative_tag = f"{namespace}representativeMember"
    member_tags = {representative_tag, f"{namespace}member"}
    cluster = None
    for event, element in context:
        if event == "start" and element.tag == entry_tag:
            cluster = element
            cluster_id = cluster.attrib["id"]
            if not cluster_id.startswith("UniRef50_"):
                raise ValueError(f"Expected a UniRef50 cluster: {cluster_id}")
            cluster_fields = None

        elif event == "end" and element.tag in member_tags:
            reference = element.find(f"{namespace}dbReference")
            if reference is None:
                raise ValueError("UniRef member has no database reference.")
            accessions = tuple(
                prop.attrib["value"]
                for prop in reference.findall(f"{namespace}property")
                if prop.get("type") == "UniProtKB accession"
            )

            sequence = (element.findtext(f"{namespace}sequence")
                        if element.tag == representative_tag else None)

            # Release the member before yielding, keeping only the extracted data.
            cluster.remove(element)
            element.clear()
            if accessions:
                # Name and taxon are the same for every member of this cluster.
                if cluster_fields is None:
                    taxon = cluster.find(f"{namespace}property[@type='common taxon']")
                    cluster_fields = {
                        "uniref_cluster_id": cluster_id,
                        "cluster_name": (cluster.findtext(f"{namespace}name") or "")
                        .removeprefix("Cluster: ") or None,
                        "taxon": taxon.get("value") if taxon is not None else None,
                    }
                yield accessions, cluster_fields.copy(), sequence

        elif event == "end" and element.tag == entry_tag:
            root.remove(cluster)
            cluster.clear()


def _biopython_concepts(sequence):
    """Calculate the 14 protein properties in their original units."""
    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis, ProtParamData
    except ImportError as error:
        raise ImportError("UniRefSwissProtDataset needs `biopython` to compute the protein "
                          "properties. Install it with: pip install biopython") from error

    # Lobster substitutes nonstandard residues when calculating descriptors.
    sequence = "".join(aa if aa in ProtParamData.hw else "A" for aa in sequence)
    protein = ProteinAnalysis(sequence)
    values = [
        protein.molecular_weight(), protein.aromaticity(),
        protein.instability_index(), protein.isoelectric_point(), protein.gravy(),
        protein.charge_at_pH(6), protein.charge_at_pH(7),
        *protein.secondary_structure_fraction(),
        *protein.molar_extinction_coefficient(),
        sum(ProtParamData.hw[aa] for aa in sequence) / len(sequence),
        sum(ProtParamData.em[aa] for aa in sequence) / len(sequence),
    ]
    return np.array(values, dtype="<f4")


class UniRefSwissProtDataset(ConceptDataset):
    """Dataset class for UniRef50 + Swiss-Prot (protein sequences with concepts).

    The dataset contains protein sequences from two UniProt databases:
    Swiss-Prot, the manually curated one, and UniRef50, which groups all the
    known sequences in clusters. Each sequence is
    annotated with concepts that describe it, such as its molecular weight, its
    function or the organism it comes from. It is inspired by the dataset used
    to train the concept bottleneck protein language models of CB-pLM
    (`arXiv 2411.06090 <https://arxiv.org/abs/2411.06090>`_, Appendix B.1).

    The two databases are downloaded from UniProt and merged once; the result is
    cached:

    - every Swiss-Prot protein that belongs to a UniRef50 cluster (matched by
      UniProtKB accession) gets the name and the taxon of its cluster, in
      addition to its own GO terms and organism; the others have them UNKNOWN;
    - the representative of each cluster that is not in Swiss-Prot is added as
      an extra sample with only the name and the taxon of its cluster (its GO
      terms and organism are UNKNOWN);
    - when several records have the same sequence after truncation to
      ``max_seq_length``, only one is kept, preferring the Swiss-Prot one.

    ``inputs['x']`` contains the amino-acid sequence as a string, truncated to
    ``max_seq_length``. To embed it, use a
    :class:`~torch_concepts.backbone.TextBackbone` with a protein language
    model such as ESM2, on the fly or with ``precompute_embeddings``.

    The concepts are:

    - 14 continuous properties computed with Biopython (molecular weight,
      aromaticity, instability index, isoelectric point, ...), rescaled to
      [0, 1] with fixed limits. They are computed on the sequence truncated
      to ``max_seq_length``, as in the original.
    - 6 descriptors, each a categorical concept: UniRef50 cluster name, GO
      biological process, GO cellular component, GO molecular function,
      organism and taxon. They come from the Swiss-Prot and UniRef50
      records of the original, complete sequence, not from the truncated one.
      By default each category is a binary column, as in
      the repository of the paper, so a sample has the 14 properties followed
      by one indicator per category.

    A category with fewer than ``min_concept_count`` Swiss-Prot records, or
    missing for a sample, is UNKNOWN. UNKNOWN is not a concept: it has no
    indicator, so the descriptor of that sample is all zeros.

    Parameters
    ----------
    root : str, optional
        Directory of the raw files and of the cache.  Defaults to
        ``DATA_ROOT/uniref_swissprot``.
    max_sequences : int, optional
        Maximum number of sequences in the dataset, for small builds: half
        come from Swiss-Prot and the rest from UniRef50 representatives.
        Only the Swiss-Prot records whose cluster is among the UniRef50
        records read get its name and taxon.  ``None`` reads everything.
    max_seq_length : int, optional
        Sequences are truncated to this length first: the 14 properties are
        calculated on the truncated sequence, as in the original, and the
        duplicates are removed after truncation.  Defaults to 512.
    concept_subset : list of str, optional
        Subset of concept names to retain.  ``None`` keeps all.
    one_hot_encoding : bool, optional
        How the 6 descriptors are encoded.  ``True`` gives one binary concept
        per category (e.g. ``organism Homo sapiens (Human)``), without an
        UNKNOWN indicator.  ``False`` gives one categorical
        concept per descriptor (6 in total), whose value is the index of the
        category, with 0 for UNKNOWN.  The 14 properties are the same in both.
        Defaults to ``True``.
    min_concept_count : int, optional
        Categories with fewer Swiss-Prot records become UNKNOWN, also in the
        UniRef50-only records.  ``None`` keeps all, which makes the one-hot
        width as large as the number of distinct cluster names.  Defaults to
        500.
    normalize : bool, optional
        Rescale the 14 properties with the original fixed minimum and maximum.
        Do not also use the datamodule's scalers.  Defaults to ``True``.
    """

    # Options that change the SQLite file: each combination gets its own folder.
    cache_keys = ("max_sequences", "max_seq_length")
    # Options that only change the concept files, named after them
    # (see processed_filenames), so that the SQLite file is shared.
    cache_ignore = ("one_hot_encoding", "min_concept_count", "normalize")

    def __init__(
        self,
        root: str | None = None,
        max_sequences: int | None = None,
        max_seq_length: int = 512,
        concept_subset: list | None = None,
        one_hot_encoding: bool = True,
        min_concept_count: int | None = 500,
        normalize: bool = True,
    ):
        limits = {"max_sequences": max_sequences, "max_seq_length": max_seq_length,
                  "min_concept_count": min_concept_count}
        for name, limit in limits.items():
            if limit is not None and limit < 1:
                raise ValueError(f"{name} must be positive.")
        self.root = os.fspath(root) if root is not None else os.path.join(DATA_ROOT, "uniref_swissprot")
        self.max_sequences = max_sequences
        self.max_seq_length = max_seq_length
        self.one_hot_encoding = one_hot_encoding
        self.min_concept_count = min_concept_count
        self.normalize = normalize

        inputs, concepts, annotations, graph = self.load()
        super().__init__(
            input_data=torch.empty((len(inputs), 0)),
            concepts=concepts,
            annotations=annotations,
            graph=graph,
            concept_names_subset=concept_subset,
            reorder_by_type=False,
            name="uniref_swissprot",
        )
        # input_data holds the SQLite ID of each protein, so that it follows the row
        # selections of the base class. 
        self.input_data = inputs
        logger.info(f"Final dataset: {len(self):,} protein records.")

    @property
    def _swissprot_limit(self):
        """Swiss-Prot records read: half of max_sequences."""
        return None if self.max_sequences is None else self.max_sequences // 2

    @property
    def raw_filenames(self):
        return list(SOURCE_URLS)

    @property
    def processed_filenames(self):
        # The folder already depends on cache_keys; the concept files on the rest.
        mode = "_".join(filter(None, [
            "onehot" if self.one_hot_encoding else "categorical",
            "normalized" if self.normalize else "",
            f"min{self.min_concept_count}" if self.min_concept_count else "",
        ]))
        return ["proteins.sqlite", "ids.i64", f"concepts.{mode}.f32", f"annotations.{mode}.pt"]

    def download(self):
        for filename in self.raw_filenames:
            target = os.path.join(self.root_dir, filename)
            if os.path.exists(target):
                continue
            # An interrupted download must never appear as a complete raw source.
            with tempfile.TemporaryDirectory(dir=self.root_dir) as staging:
                source = download_url(SOURCE_URLS[filename], staging, filename=filename)
                os.replace(source, target)

    def build(self):
        """Import Swiss-Prot, merge UniRef50, remove duplicates, then save concepts."""
        database = self.processed_paths[0]
        if os.path.exists(database):
            # Reuse prepared proteins when only the concept encoding is missing.
            self._save_concepts()
            return

        self.maybe_download()
        with tempfile.TemporaryDirectory(dir=self.root_dir) as staging:
            temporary = os.path.join(staging, "proteins.sqlite")
            with closing(sqlite3.connect(temporary)) as connection:
                self._initialize_sequence_table(connection)
                swissprot_count = self._import_swissprot(connection)
                logger.info(f"Swiss-Prot read: {swissprot_count:,} records.")
                matched_count, added_count = self._merge_uniref(connection)
                initial_ratio = matched_count / swissprot_count if swissprot_count else 0
                logger.info(f"Swiss-Prot records found in UniRef50: "
                            f"{matched_count:,}/{swissprot_count:,} records ({initial_ratio:.2%}).")
                logger.info(f"UniRef50-only representatives added: {added_count:,}.")
                logger.info(f"Duplicate sequences removed: {self._remove_duplicates(connection):,}.")
                self._extract_biopython_concepts(connection)
                connection.commit()
            os.replace(temporary, database)
        self._save_concepts()

    def _initialize_sequence_table(self, connection):
        """Create one row per accession, allowing identical sequences.

        Swiss-Prot rows come first, so they have the lowest ids.
        """
        connection.execute("""
            CREATE TABLE proteins (
                id INTEGER PRIMARY KEY, sequence TEXT NOT NULL, digest BLOB, properties BLOB,
                swissprot INTEGER NOT NULL DEFAULT 1,
                accession TEXT UNIQUE NOT NULL, cluster_name TEXT,
                biological_process TEXT, cellular_component TEXT,
                molecular_function TEXT, organism TEXT, taxon TEXT
            )
        """)

    def _import_swissprot(self, connection):
        """Load Swiss-Prot records, preserving accessions with identical sequences."""
        path = os.path.join(self.root_dir, "uniprot_sprot.dat.gz")
        count = 0
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            proteins = islice(_swissprot_records(handle), self._swissprot_limit)
            for count, (sequence, fields) in enumerate(
                tqdm(proteins, desc="Importing Swiss-Prot", unit="proteins"), start=1
            ):
                sequence = sequence.upper()[:self.max_seq_length]
                if not sequence:
                    continue
                connection.execute("""
                    INSERT INTO proteins (
                        sequence, digest, accession,
                        biological_process, cellular_component, molecular_function, organism
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (sequence, self._digest(sequence), fields["accession"],
                      fields["biological_process"] or None,
                      fields["cellular_component"] or None,
                      fields["molecular_function"] or None, fields["organism"] or None))
        return count

    def _merge_uniref(self, connection):
        """Enrich Swiss-Prot by exact accession membership.

        A representative that matches no Swiss-Prot record is added as a row
        with only its cluster name and taxon, until max_sequences is reached.
        Returns the numbers of matched and added records.
        """
        row_ids = dict(connection.execute("SELECT accession, id FROM proteins"))
        matched_clusters = {}
        added = 0
        limit = None if self.max_sequences is None else self.max_sequences - self._swissprot_limit
        path = os.path.join(self.root_dir, "uniref50.xml.gz")
        with gzip.open(path, "rb") as handle:
            for accessions, fields, sequence in tqdm(_uniref_records(handle),
                                                     desc="Reading UniRef50 members", unit="members"):
                matched = False
                for accession in accessions:
                    row_id = row_ids.get(accession)
                    if row_id is None:
                        continue
                    matched = True
                    cluster_id = fields["uniref_cluster_id"]
                    previous = matched_clusters.get(row_id)
                    if previous is not None and previous != cluster_id:
                        raise ValueError(f"Swiss-Prot accession {accession} occurs in multiple "
                                         f"UniRef50 clusters: {previous}, {cluster_id}")
                    matched_clusters[row_id] = cluster_id
                    connection.execute("""
                        UPDATE proteins SET cluster_name = ?, taxon = ? WHERE id = ?
                    """, (fields["cluster_name"], fields["taxon"], row_id))
                if sequence and not matched:
                    sequence = sequence[:self.max_seq_length]
                    connection.execute("""
                        INSERT INTO proteins (sequence, digest, accession, cluster_name, taxon, swissprot)
                        VALUES (?, ?, ?, ?, ?, 0)
                    """, (sequence, self._digest(sequence), accessions[0],
                          fields["cluster_name"], fields["taxon"]))
                    added += 1
                    if added == limit:
                        break
        return len(matched_clusters), added

    def _digest(self, sequence):
        """Identity of the stored (truncated) sequence."""
        return hashlib.md5(sequence.encode()).digest()

    def _remove_duplicates(self, connection):
        """Keep the lowest id of each identical complete sequence: Swiss-Prot first."""
        return connection.execute(
            "DELETE FROM proteins WHERE id NOT IN (SELECT MIN(id) FROM proteins GROUP BY digest)"
        ).rowcount

    def _extract_biopython_concepts(self, connection):
        """Calculate the 14 properties of the stored sequences."""
        count = connection.execute("SELECT COUNT(*) FROM proteins").fetchone()[0]
        if not count:
            raise ValueError("No protein sequences found in the source files.")
        rows = connection.execute("SELECT id, sequence FROM proteins ORDER BY id")
        for row_id, sequence in tqdm(rows, total=count, desc="Calculating Biopython concepts"):
            connection.execute("UPDATE proteins SET properties = ? WHERE id = ?",
                               (_biopython_concepts(sequence).tobytes(), row_id))

    def _vocabularies(self, connection):
        """Per descriptor, UNKNOWN followed by its categories.

        With min_concept_count, a category must occur in that many Swiss-Prot
        records: the paper filtered the rare Swiss-Prot concepts, so the
        UniRef50-only records neither count nor add categories.
        """
        swissprot_only = "AND swissprot = 1" if self.min_concept_count else ""
        vocabularies = []
        for name in DESCRIPTOR_FIELDS:
            values = connection.execute(
                f"SELECT {name} FROM proteins WHERE {name} IS NOT NULL AND {name} NOT IN ('', 'UNKNOWN') "
                f"{swissprot_only} GROUP BY {name} HAVING COUNT(*) >= ? ORDER BY {name}",
                (self.min_concept_count or 1,),
            )
            vocabularies.append(["UNKNOWN"] + [value for (value,) in values])
        return vocabularies

    def _concept_annotations(self, vocabularies):
        """Describe the columns for the selected concept encoding."""
        if self.one_hot_encoding:
            descriptors = [f"{name} {value}" for name, values in zip(DESCRIPTOR_FIELDS, vocabularies)
                           for value in values[1:]]
            return Annotations(
                labels=BIOPYTHON_CONCEPTS + descriptors,
                cardinalities=[1] * (14 + len(descriptors)),
                types=["continuous"] * 14 + ["binary"] * len(descriptors),
            )
        return Annotations(
            labels=BIOPYTHON_CONCEPTS + list(DESCRIPTOR_FIELDS),
            cardinalities=[1] * 14 + [len(values) for values in vocabularies],
            types=["continuous"] * 14 + ["categorical" if len(values) > 1 else "binary"
                                         for values in vocabularies],
            states=[["0"] for _ in range(14)] + vocabularies,
        )

    def _save_concepts(self):
        """Build the concept matrix, with one row per protein, and save it to disk.

        Each row has the 14 stored properties (normalized if requested) followed by
        the 6 descriptors, whose category names become 0/1 indicators or class
        indices, as set by one_hot_encoding. Saves the protein IDs, the matrix and
        the annotations (concept names, types and cardinalities) in the processed folder.
        """
        database, id_path, concept_path, annotation_path = self.processed_paths
        with closing(sqlite3.connect(database)) as connection:
            count = connection.execute("SELECT COUNT(*) FROM proteins").fetchone()[0]
            vocabularies = self._vocabularies(connection)
            annotations = self._concept_annotations(vocabularies)
            lookups = [{value: i for i, value in enumerate(values)} for values in vocabularies]
            # One-hot groups have no UNKNOWN indicator: their first category is index 1.
            offsets = np.cumsum([0, *(len(values) - 1 for values in vocabularies[:-1])])
            with tempfile.TemporaryDirectory(dir=self.root_dir) as staging:
                ids = os.path.join(staging, "ids.i64")
                concepts = os.path.join(staging, "concepts.f32")
                rows = connection.execute(
                    f"SELECT id, properties, {', '.join(DESCRIPTOR_FIELDS)} FROM proteins ORDER BY id"
                )
                with open(ids, "wb") as id_file, open(concepts, "wb") as concept_file:
                    for row_id, properties, *fields in tqdm(rows, total=count, desc="Writing concepts"):
                        # Rare or missing values are UNKNOWN, index 0.
                        states = np.array([lookup.get(value, lookup["UNKNOWN"])
                                           for lookup, value in zip(lookups, fields)])
                        properties = np.frombuffer(properties, dtype="<f4")
                        if self.normalize:
                            properties = (properties - PROPERTY_MIN) / (PROPERTY_MAX - PROPERTY_MIN)
                        values = np.zeros(len(annotations.labels), dtype="<f4")
                        values[:14] = properties
                        if self.one_hot_encoding:
                            known = states >= 1
                            values[14 + offsets[known] + states[known] - 1] = 1
                        else:
                            values[14:] = states
                        id_file.write(row_id.to_bytes(8, "little", signed=True))
                        concept_file.write(values.tobytes())
                saved_annotations = os.path.join(staging, "annotations.pt")
                torch.save(annotations, saved_annotations)
                os.replace(ids, id_path)
                os.replace(concepts, concept_path)
                os.replace(saved_annotations, annotation_path)

    def load_raw(self):
        """Open the artefacts already prepared by build(), as in CUB."""
        self.maybe_build()
        _, id_path, concept_path, annotation_path = self.processed_paths
        annotations = torch.load(annotation_path, weights_only=False)
        count = os.path.getsize(id_path) // 8
        inputs = torch.from_file(id_path, shared=False, size=count, dtype=torch.int64)
        concepts = torch.from_file(concept_path, shared=False,
                                   size=count * len(annotations.labels), dtype=torch.float32)
        return inputs, concepts.reshape(count, -1), annotations, None

    def __getitem__(self, item):
        sample = super().__getitem__(item)
        if not self.embs_precomputed:
            # Open the file for each sequence: nothing stays open, so the dataset can be
            # copied to DataLoader workers; it costs about 0.1 ms per sequence.
            with closing(sqlite3.connect(Path(self.processed_paths[0]).resolve().as_uri() + "?mode=ro",
                                         uri=True)) as connection:
                sample["inputs"]["x"] = connection.execute(
                    "SELECT sequence FROM proteins WHERE id = ?", (int(sample["inputs"]["x"]),)
                ).fetchone()[0]
        return sample
