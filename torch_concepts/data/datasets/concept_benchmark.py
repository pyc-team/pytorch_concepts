"""Robots and Sudoku from the `concept-benchmark` generators.

Synthetic benchmarks for concept bottleneck models with a known concept-to-label rule
(Skirzyński et al., "Measuring What Matters: Synthetic Benchmarks for Concept Bottleneck
Models", NeurIPS 2026). The paper's datasets are downloaded from the Hugging Face Hub;
any other parameters run the generator once and are cached by their values.
"""
import hashlib
import io
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ..base import ConceptDataset
from ..io import download_url
from ...annotations import Annotations

logger = logging.getLogger(__name__)

HF_URL = "https://huggingface.co/datasets/juliannski/{name}/resolve/{revision}/data/{split}-00000-of-00001.parquet"
# commit of each paper dataset on the Hub, so the downloaded files never change
HF_REVISIONS = {
    "robots-true-concepts": "958f173dbba2d6a422b27fe2ee8b3abd6daa9036",
    "robots-human-concepts": "d106e8192860420720cf8bbc3dacc21261d137ec",
    "sudoku": "7e305a21008828235b3e0e44e9f8cfb52ba6f009",
}
HF_SPLITS = {"train": "train", "val": "validation", "test": "test"}


def _import_concept_benchmark():
    """Lazily import concept-benchmark, raising a clear error if not installed."""
    try:
        import concept_benchmark
        from concept_benchmark import paths
        from concept_benchmark.robots import DatasetGenerator as RobotGenerator
        from concept_benchmark.sudoku import DatasetGenerator as SudokuGenerator
        return concept_benchmark, paths, {"robots": RobotGenerator, "sudoku": SudokuGenerator}
    except ImportError as exc:
        raise ImportError(
            "Generating Robots or Sudoku datasets requires the `concept-benchmark` "
            "package. Install it with: pip install concept-benchmark"
        ) from exc


class _ConceptBenchmarkDataset(ConceptDataset):
    """Shared logic of :class:`RobotsDataset` and :class:`SudokuDataset`.

    A dataset is either one of the paper's (``name`` in ``PREDEFINED``, downloaded
    from the Hugging Face Hub) or generated from ``seed`` and ``generator_kwargs``,
    the keyword arguments of the ``concept_benchmark`` generator. Generated datasets
    are cached in a folder named after these values, so the same parameters load
    from disk. Images are kept as PNG files and loaded one at a time.
    """

    BENCHMARK: str
    PREDEFINED: Dict[str, List[str]]  # name -> concept names, in column order
    TASK: str
    DEFAULT_SEED: int

    def __init__(
        self,
        name: Optional[str] = None,
        root: Optional[str] = None,
        seed: Optional[int] = None,
        generator_kwargs: Optional[Mapping] = None,
        concept_subset: Optional[List[str]] = None,
        label_descriptions: Optional[Mapping] = None,
    ):
        if name is not None:
            if name not in self.PREDEFINED:
                raise ValueError(
                    f"{type(self).__name__}: unknown dataset {name!r}; the paper's datasets "
                    f"are {sorted(self.PREDEFINED)}. Leave `name=None` to generate one."
                )
            if seed is not None or generator_kwargs:
                raise ValueError(
                    f"{type(self).__name__}: {name!r} is a fixed dataset of the paper; "
                    "`seed` and `generator_kwargs` apply only when `name=None`."
                )
        self.dataset_name = name
        self.seed = self.DEFAULT_SEED if seed is None else seed
        self.generator_kwargs = dict(generator_kwargs or {})
        self.label_descriptions = label_descriptions

        if root is None:
            root = os.path.join(os.getcwd(), "data", self.BENCHMARK)
        folder = f"{name}_{HF_REVISIONS[name][:7]}" if name is not None else self._generated_folder()
        self.root = os.path.join(root, folder)

        filenames, concepts, annotations, graph = self.load()
        super().__init__(
            input_data=[os.path.join(self.root_dir, f) for f in filenames],
            concepts=concepts,
            annotations=annotations,
            graph=graph,
            concept_names_subset=concept_subset,
            name=type(self).__name__,
        )

    def _generated_folder(self) -> str:
        """Folder name of a generated dataset: the seed and a hash of the generator kwargs."""
        params = json.dumps(self.generator_kwargs, sort_keys=True, default=str)
        digest = hashlib.sha256(params.encode()).hexdigest()[:10]
        return os.path.join("generated", f"seed{self.seed}_{digest}")

    # ------------------------------------------------------------------
    # ConceptDataset interface
    # ------------------------------------------------------------------

    @property
    def raw_filenames(self) -> List[str]:
        if self.dataset_name is None:
            return []
        return [f"{split}.parquet" for split in HF_SPLITS]

    @property
    def processed_filenames(self) -> List[str]:
        return [
            "filenames.txt",
            "concepts.pt",
            "annotations.pt",
            "split_mapping.h5",
            "graph.h5",
            "params.json",
        ]

    def download(self) -> None:
        for split, hf_split in HF_SPLITS.items():
            url = HF_URL.format(name=self.dataset_name, revision=HF_REVISIONS[self.dataset_name], split=hf_split)
            download_url(url, self.root_dir, filename=f"{split}.parquet")

    def build(self) -> None:
        os.makedirs(os.path.join(self.root_dir, "images"), exist_ok=True)
        filenames: List[str] = []

        def save(image: Image.Image) -> None:
            filename = os.path.join("images", f"{len(filenames):05d}.png")
            image.convert("RGB").save(os.path.join(self.root_dir, filename))
            filenames.append(filename)

        if self.dataset_name is None:
            concepts, labels, splits, concept_names = self._generate(save)
        else:
            concepts, labels, splits, concept_names = self._read_hub(save)

        labels_all = concept_names + [self.TASK]
        values = torch.from_numpy(
            np.column_stack([np.asarray(concepts), np.asarray(labels)]).astype(np.float32)
        )
        annotations = Annotations(
            labels=labels_all,
            cardinalities=[1] * len(labels_all),
            types=["binary"] * len(labels_all),
        )
        # every concept is an input of the labeling rule
        graph = pd.DataFrame(0, index=labels_all, columns=labels_all)
        graph.loc[concept_names, self.TASK] = 1

        logger.info(f"Saving {type(self).__name__} ({len(filenames)} images) to {self.root_dir}")
        with open(self.processed_paths[0], "w") as fh:
            fh.write("\n".join(filenames))
        torch.save(values, self.processed_paths[1])
        torch.save(annotations, self.processed_paths[2])
        pd.Series(splits, name="split").to_hdf(self.processed_paths[3], key="split_mapping")
        graph.to_hdf(self.processed_paths[4], key="graph", mode="w")
        with open(self.processed_paths[5], "w") as fh:
            json.dump(
                {
                    "name": self.dataset_name,
                    "revision": HF_REVISIONS.get(self.dataset_name),
                    "seed": self.seed,
                    "generator_kwargs": self.generator_kwargs,
                },
                fh, indent=1, sort_keys=True, default=str,
            )

    def _read_hub(self, save):
        """Save the images of a paper dataset; return its concepts, labels and splits."""
        self.maybe_download()
        concepts, labels, splits = [], [], []
        for split in HF_SPLITS:
            df = pd.read_parquet(os.path.join(self.root_dir, f"{split}.parquet"))
            image_column = "image" if "image" in df.columns else "input"
            for cell in df[image_column]:
                with Image.open(io.BytesIO(cell["bytes"])) as image:
                    save(image)
            concepts += [np.asarray(row) for row in df["concepts"]]
            labels += df["label"].tolist()
            splits += [split] * len(df)
        return np.stack(concepts), np.asarray(labels), splits, list(self.PREDEFINED[self.dataset_name])

    def _generate(self, save):
        """Generate a dataset, save its images; return its concepts, labels and splits."""
        _, paths, generators = _import_concept_benchmark()
        generator = generators[self.BENCHMARK](seed=self.seed, **self.generator_kwargs)
        # concept-benchmark writes its own image cache; keep it inside this dataset's folder
        scratch = Path(self.root_dir) / "_concept_benchmark"
        data_dir = paths.data_dir
        paths.data_dir = scratch
        try:
            data = generator.generate_splits()
            concepts, labels, splits = [], [], []
            for split, part in (("train", data.train), ("val", data.val), ("test", data.test)):
                folder = Path(data.meta.get("image_dir", ""))
                for path in part.inputs:
                    with Image.open(folder / str(path)) as image:
                        save(image)
                concepts.append(np.asarray(part.C))
                labels.append(np.asarray(part.y))
                splits += [split] * part.n
            concept_names = list(data.train.concepts)
        finally:
            paths.data_dir = data_dir
            shutil.rmtree(scratch, ignore_errors=True)
        return np.concatenate(concepts), np.concatenate(labels), splits, concept_names

    def load_raw(self):
        self.maybe_build()
        logger.info(f"Loading {type(self).__name__} from {self.root_dir}")
        with open(self.processed_paths[0]) as fh:
            filenames = fh.read().split("\n")
        concepts = torch.load(self.processed_paths[1], weights_only=False)
        annotations = torch.load(self.processed_paths[2], weights_only=False)
        graph = pd.read_hdf(self.processed_paths[4], "graph")
        return filenames, concepts, annotations, graph

    def load(self):
        return self.load_raw()

    # ------------------------------------------------------------------
    # Images are loaded lazily, as in CUBDataset
    # ------------------------------------------------------------------

    def __getitem__(self, item: int) -> dict:
        sample = super().__getitem__(item)
        if self.embs_precomputed:
            return sample
        with Image.open(self.input_data[item]) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        sample["inputs"]["x"] = torch.from_numpy(array).permute(2, 0, 1)
        return sample

    @property
    def n_samples(self) -> int:
        return len(self.input_data)

    @property
    def n_features(self) -> tuple:
        return tuple(self[0]["inputs"]["x"].shape)

    @property
    def shape(self) -> tuple:
        return (self.n_samples, *self.n_features)


ROBOT_CONCEPTS = ["head_shape", "body_shape", "has_knees", "has_antennae", "ears_shape", "mouth_type"]
SUDOKU_CONCEPTS = [f"{kind}_valid_{j}" for kind in ("row", "col", "block") for j in range(1, 10)]


class RobotsDataset(_ConceptBenchmarkDataset):
    """Fictional robots labeled Glorp (1) or Drent (0) from their body parts.

    32 px color images of robots whose label follows a known rule over binary
    concepts (head, body and ear shape, mouth, antennae, knees, foot shape). The
    paper's split trains on 3,800 robots with six of ten foot subtypes and tests on
    10,000 robots with all ten, so a concept set can miss cases seen only at test time.

    Args:
        name: One of the paper's datasets, downloaded from the Hugging Face Hub:

            * ``'robots-true-concepts'``: the 7 concepts of the labeling rule.
            * ``'robots-human-concepts'``: ``foot_shape`` replaced by the six foot
              subtypes seen in training (misspecified concepts).

            Leave ``None`` (default) to generate a dataset from ``seed`` and
            ``generator_kwargs``.
        root: Directory of the cached datasets. Defaults to ``./data/robots``.
        seed: Generation seed (default 1014, the paper's first seed).
        generator_kwargs: Keyword arguments of
            ``concept_benchmark.robots.DatasetGenerator``, e.g.
            ``{"concept_preset": "foot_subtypes", "label_rule": "sparse"}``.
            Needs ``pip install concept-benchmark``.
        concept_subset: Optional subset of concept names to keep.
        label_descriptions: Optional mapping from concept name to description.

    The last concept, ``glorp``, is the task. Use
    :class:`~torch_concepts.data.splitters.NativeSplitter` for the paper's split.

    Example:
        >>> from torch_concepts.data import RobotsDataset
        >>> paper = RobotsDataset(name="robots-human-concepts")      # doctest: +SKIP
        >>> sparse = RobotsDataset(seed=1015, generator_kwargs={"label_rule": "sparse"})  # doctest: +SKIP
    """

    BENCHMARK = "robots"
    PREDEFINED = {
        "robots-true-concepts": ROBOT_CONCEPTS + ["foot_shape"],
        "robots-human-concepts": ROBOT_CONCEPTS + [
            "foot_shape_flat_trapezoid", "foot_shape_flat_square", "foot_shape_flat_5sided",
            "foot_shape_pointy_rounded", "foot_shape_pointy_square", "foot_shape_pointy_4sided",
        ],
    }
    TASK = "glorp"
    DEFAULT_SEED = 1014


class SudokuDataset(_ConceptBenchmarkDataset):
    """Handwritten 9x9 Sudoku boards labeled valid (1) or invalid (0).

    Each image is a board written in its own handwriting, with printed starters and
    pencil marks. The 27 binary concepts say whether each row, column and block holds
    every digit once, and the label is their AND, so a model can automate the boards
    it is sure of and send uncertain concepts to a person.

    Args:
        name: ``'sudoku'``, the paper's 1,000 boards at 50 px per cell (600/200/200),
            downloaded from the Hugging Face Hub. Leave ``None`` (default) to generate
            boards from ``seed`` and ``generator_kwargs``.
        root: Directory of the cached datasets. Defaults to ``./data/sudoku``.
        seed: Generation seed (default 171, the paper's first seed).
        generator_kwargs: Keyword arguments of
            ``concept_benchmark.sudoku.DatasetGenerator``, e.g. ``{"cell_px": 10}``
            or ``{"n_boards": 200}``. Needs ``pip install concept-benchmark``.
        concept_subset: Optional subset of concept names to keep.
        label_descriptions: Optional mapping from concept name to description.

    The last concept, ``valid``, is the task. Use
    :class:`~torch_concepts.data.splitters.NativeSplitter` for the paper's split.

    Example:
        >>> from torch_concepts.data import SudokuDataset
        >>> paper = SudokuDataset(name="sudoku")                        # doctest: +SKIP
        >>> small = SudokuDataset(generator_kwargs={"cell_px": 10})     # doctest: +SKIP
    """

    BENCHMARK = "sudoku"
    PREDEFINED = {"sudoku": SUDOKU_CONCEPTS}
    TASK = "valid"
    DEFAULT_SEED = 171
