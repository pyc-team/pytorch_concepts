"""Robots and Sudoku from the `concept-benchmark` generators.

Synthetic benchmarks for concept bottleneck models with a known concept-to-label rule
(Skirzyński et al., "Measuring What Matters: Synthetic Benchmarks for Concept Bottleneck
Models", NeurIPS 2026). The paper's datasets are downloaded from the Hugging Face Hub;
any other parameters run the generator once and are cached by their values.
Code, pipelines and docs: https://github.com/ustunb/concept-benchmark

Every option of the benchmark maps onto PyC:

* generator options, modality and split decide the data (native concepts and the task);
* noisy, missing or AI-labeled concepts, and the answers of the paper's interveners, are
  generated concept sources (``dataset.generated_concepts``); ``concept_source`` picks the
  one used for supervision, and an intervener's answers can be passed to
  :class:`~torch_concepts.nn.GroundTruthIntervention`.
"""
import copy
import hashlib
import json
import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ..base import ConceptDataset
from ..io import download_url
from ...annotations import Annotations
from ...tensor import AnnotatedTensor

logger = logging.getLogger(__name__)

HF_URL = "https://huggingface.co/datasets/juliannski/{name}/resolve/{revision}/data/{split}-00000-of-00001.parquet"
# commit of each paper dataset on the Hub, so the downloaded files never change
HF_REVISIONS = {
    "robots-true-concepts": "958f173dbba2d6a422b27fe2ee8b3abd6daa9036",
    "robots-human-concepts": "d106e8192860420720cf8bbc3dacc21261d137ec",
    "sudoku": "7e305a21008828235b3e0e44e9f8cfb52ba6f009",
}
HF_SPLITS = {"train": "train", "val": "validation", "test": "test"}
SPLIT_OPTIONS = {"test_size", "val_size", "train_size", "stratify", "groups", "sampling_constraints"}
ANNOTATION_OPTIONS = {"concept_noise", "missingness", "label_noise"}
INPUT_FILES = {"image": "filenames.txt", "text": "texts.json", "tabular": "inputs.pt"}
# part of every cache key; bump when the same options start producing different saved data
CACHE_LAYOUT = 2

# concept-benchmark writes its files under a module-level folder; generate one dataset at a time
_GENERATION_LOCK = threading.Lock()


def _import_concept_benchmark():
    """Lazily import concept-benchmark, raising a clear error if not installed."""
    try:
        import concept_benchmark
        from concept_benchmark import paths, robots, sudoku
        return concept_benchmark, paths, {"robots": robots, "sudoku": sudoku}
    except ImportError as exc:
        raise ImportError(
            "Generating Robots and Sudoku data requires the concept-benchmark package "
            "(which draws with pycairo). Install it with: pip install concept-benchmark "
            "(on macOS and Linux, install cairo first: brew install cairo / apt install libcairo2-dev)"
        ) from exc


def _binary_annotations(labels: List[str]) -> Annotations:
    return Annotations(labels=labels, cardinalities=[1] * len(labels), types=["binary"] * len(labels))


class _ConceptBenchmarkDataset(ConceptDataset):
    """Shared logic of :class:`RobotsDataset` and :class:`SudokuDataset`.

    A dataset is either one of the paper's (``name`` in ``PREDEFINED``, downloaded from
    the Hugging Face Hub) or generated from ``seed``, ``generator_kwargs``, ``modality``
    and ``split``. Generated datasets are cached in a folder named after
    concept-benchmark's own fingerprint of these values and its version, so the same
    parameters load from disk.
    """

    BENCHMARK: str
    PREDEFINED: Dict[str, List[str]]  # name -> concept names, in column order
    PAPER_GENERATOR: Dict[str, dict]  # name -> generator kwargs that reproduce it
    TASK: str
    DEFAULT_SEED: int
    MODALITIES: Dict[str, frozenset]  # modality -> generator kwargs that change its data

    def __init__(
        self,
        name: Optional[str] = None,
        root: Optional[str] = None,
        seed: Optional[int] = None,
        generator_kwargs: Optional[Mapping] = None,
        modality: str = "image",
        split: Union[str, Mapping] = "paper",
        annotations: Optional[Mapping] = None,
        concept_source: Optional[str] = None,
        concept_subset: Optional[List[str]] = None,
        label_descriptions: Optional[Mapping] = None,
    ):
        self.dataset_name = name
        self.seed = self.DEFAULT_SEED if seed is None else seed
        self.generator_kwargs = dict(generator_kwargs or {})
        self.modality = modality
        self.split = split if isinstance(split, str) else dict(split)
        self.annotation_options = dict(annotations or {})
        self.label_descriptions = label_descriptions
        self._check_options(seed)
        self._benchmark = None  # the concept-benchmark dataset, loaded only for sources

        if root is None:
            root = os.path.join(os.getcwd(), "data", self.BENCHMARK)
        if name is not None:
            folder = f"{name}_{HF_REVISIONS[name][:7]}"
        else:
            folder = os.path.join("generated", self._generated_key())
        self.root = os.path.join(root, folder)

        inputs, concepts, annotations_, graph = self.load()
        super().__init__(
            input_data=inputs,
            concepts=concepts,
            annotations=annotations_,
            graph=graph,
            concept_names_subset=concept_subset,
            name=type(self).__name__,
        )
        sources = self._sources()
        if concept_source is not None and concept_source not in sources:
            raise ValueError(
                f"{type(self).__name__}: concept_source={concept_source!r} is not a source of "
                f"this dataset; available: {sorted(sources)}."
            )
        if sources:
            self.set_generated_concepts(
                sources,
                use_as_gt=concept_source is not None,
                generated_gt_name=concept_source,
            )

    # ------------------------------------------------------------------
    # Options
    # ------------------------------------------------------------------

    def _check_options(self, seed: Optional[int]) -> None:
        cls = type(self).__name__
        if self.modality not in self.MODALITIES:
            raise ValueError(f"{cls}: modality must be one of {sorted(self.MODALITIES)}, got {self.modality!r}.")
        if self.dataset_name is not None:
            if self.dataset_name not in self.PREDEFINED:
                raise ValueError(
                    f"{cls}: unknown dataset {self.dataset_name!r}; the paper's datasets are "
                    f"{sorted(self.PREDEFINED)}. Leave `name=None` to generate one."
                )
            if seed is not None or self.generator_kwargs or self.modality != "image" or self.split != "paper":
                raise ValueError(
                    f"{cls}: {self.dataset_name!r} is a fixed dataset of the paper; `seed`, "
                    "`generator_kwargs`, `modality` and `split` apply only when `name=None`."
                )
        unknown = sorted(set(self.generator_kwargs) - self.MODALITIES[self.modality])
        if unknown:
            raise ValueError(
                f"{cls}: {unknown} do not change {self.modality} {self.BENCHMARK} data; "
                f"generator_kwargs accepts {sorted(self.MODALITIES[self.modality])}. "
                "Pass the seed as `seed` and the modality as `modality`."
            )
        if self.split != "paper":
            if not isinstance(self.split, dict):
                raise ValueError(f"{cls}: split must be 'paper' or a dict of {sorted(SPLIT_OPTIONS)}.")
            unknown = sorted(set(self.split) - SPLIT_OPTIONS)
            if unknown:
                raise ValueError(f"{cls}: unknown split options {unknown}; use {sorted(SPLIT_OPTIONS)}.")
        unknown = sorted(set(self.annotation_options) - ANNOTATION_OPTIONS)
        if unknown:
            raise ValueError(f"{cls}: unknown annotation options {unknown}; use {sorted(ANNOTATION_OPTIONS)}.")

    def _generator(self, render: bool = True):
        _, _, benchmarks = _import_concept_benchmark()
        if self.dataset_name is not None:
            kwargs = dict(self.PAPER_GENERATOR[self.dataset_name])
        else:
            kwargs = dict(self.generator_kwargs)
        if self.modality == "image" and not render:
            kwargs["render_images"] = False
        return benchmarks[self.BENCHMARK].DatasetGenerator(seed=self.seed, data_type=self.modality, **kwargs)

    def _generated_key(self) -> str:
        """Folder name: concept-benchmark's data fingerprint, its version and the split."""
        concept_benchmark, _, _ = _import_concept_benchmark()
        key = {
            "fingerprint": self._generator().config.setup_fingerprint(),
            "version": concept_benchmark.__version__,
            "layout": CACHE_LAYOUT,
            "split": self.split,
        }
        digest = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]
        return f"{self.modality}_seed{self.seed}_{digest}"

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
            INPUT_FILES[self.modality],
            "concepts.pt",
            "annotations.pt",
            "split_mapping.h5",
            "graph.h5",
            "params.json",
        ]

    def download(self) -> None:
        revision = HF_REVISIONS[self.dataset_name]
        for split, hf_split in HF_SPLITS.items():
            url = HF_URL.format(name=self.dataset_name, revision=revision, split=hf_split)
            download_url(url, self.root_dir, filename=f"{split}.parquet")

    def build(self) -> None:
        if self.dataset_name is None:
            inputs, concepts, labels, splits, concept_names = self._generate()
        else:
            inputs, concepts, labels, splits, concept_names = self._read_hub()

        if self.modality == "image":
            with open(self.processed_paths[0], "w") as fh:
                fh.write("\n".join(inputs))
        elif self.modality == "text":
            with open(self.processed_paths[0], "w") as fh:
                json.dump(inputs, fh)
        else:
            torch.save(torch.as_tensor(np.asarray(inputs), dtype=torch.float32), self.processed_paths[0])

        labels_all = concept_names + [self.TASK]
        values = torch.from_numpy(
            np.column_stack([np.asarray(concepts), np.asarray(labels)]).astype(np.float32)
        )
        # every concept is an input of the labeling rule
        graph = pd.DataFrame(0, index=labels_all, columns=labels_all)
        graph.loc[concept_names, self.TASK] = 1

        logger.info(f"Saving {type(self).__name__} ({len(labels)} samples) to {self.root_dir}")
        torch.save(values, self.processed_paths[1])
        torch.save(_binary_annotations(labels_all), self.processed_paths[2])
        pd.Series(splits, name="split").to_hdf(self.processed_paths[3], key="split_mapping")
        graph.to_hdf(self.processed_paths[4], key="graph", mode="w")
        with open(self.processed_paths[5], "w") as fh:
            json.dump(
                {
                    "name": self.dataset_name,
                    "revision": HF_REVISIONS.get(self.dataset_name),
                    "seed": self.seed,
                    "generator_kwargs": self.generator_kwargs,
                    "modality": self.modality,
                    "split": self.split,
                },
                fh, indent=1, sort_keys=True, default=str,
            )

    def _read_hub(self):
        """Inputs, concepts, labels and splits of a paper dataset from its parquet files."""
        self.maybe_download()
        os.makedirs(os.path.join(self.root_dir, "images"), exist_ok=True)
        filenames, concepts, labels, splits = [], [], [], []
        for split in HF_SPLITS:
            df = pd.read_parquet(os.path.join(self.root_dir, f"{split}.parquet"))
            image_column = "image" if "image" in df.columns else "input"
            for cell in df[image_column]:
                filename = os.path.join("images", f"{len(filenames):05d}.png")
                with open(os.path.join(self.root_dir, filename), "wb") as fh:
                    fh.write(cell["bytes"])
                filenames.append(filename)
            concepts += [np.asarray(row) for row in df["concepts"]]
            labels += df["label"].tolist()
            splits += [split] * len(df)
        concept_names = list(self.PREDEFINED[self.dataset_name])
        return filenames, np.stack(concepts), np.asarray(labels), splits, concept_names

    def _generate(self):
        """Run the concept-benchmark generator; save its inputs and the dataset itself."""
        _, paths, _ = _import_concept_benchmark()
        scratch = Path(self.root_dir) / "_concept_benchmark"
        with _GENERATION_LOCK:
            data_dir = paths.data_dir
            paths.data_dir = scratch
            try:
                data = self._generate_splits(self._generator())
                parts = (("train", data.train), ("val", data.val), ("test", data.test))
                inputs = []
                if self.modality == "image":
                    os.makedirs(os.path.join(self.root_dir, "images"), exist_ok=True)
                    folder = Path(data.meta.get("image_dir", ""))
                    for _, part in parts:
                        for path in part.inputs:
                            filename = os.path.join("images", f"{len(inputs):05d}.png")
                            shutil.copyfile(folder / str(path), os.path.join(self.root_dir, filename))
                            inputs.append(filename)
                elif self.modality == "text":
                    inputs = [str(x) for _, part in parts for x in part.inputs]
                else:
                    inputs = np.concatenate([np.asarray(part.inputs) for _, part in parts])
            finally:
                paths.data_dir = data_dir
                shutil.rmtree(scratch, ignore_errors=True)
        concepts = np.concatenate([np.asarray(part.C) for _, part in parts])
        labels = np.concatenate([np.asarray(part.y) for _, part in parts])
        splits = [name for name, part in parts for _ in range(part.n)]
        self._save_benchmark(data)
        return inputs, concepts, labels, splits, list(data.train.concepts)

    def _generate_splits(self, generator):
        """The paper's split, or ``sample()`` with the given split options."""
        if self.split == "paper":
            try:
                return generator.generate_splits()
            except ValueError as exc:
                raise ValueError(
                    f"{type(self).__name__}: the paper's split does not apply to these options "
                    f"({exc!r}); pass a custom split, e.g. split={{'test_size': 0.2, 'val_size': 0.2}}."
                ) from exc
        data = generator.generate()
        options = dict(self.split)
        if options.get("stratify") == "label":
            options["stratify"] = data.y
        if options.get("groups") == "row_index":
            options["groups"] = data.meta["row_index"]
        data.sample(seed=self.seed, **options)
        return data

    # ------------------------------------------------------------------
    # The concept-benchmark dataset, for annotation and intervention sources
    # ------------------------------------------------------------------

    def _save_benchmark(self, data) -> None:
        torch.save(data, os.path.join(self.root_dir, "benchmark.pt"))

    def benchmark_data(self):
        """The concept-benchmark dataset behind this one, with the same rows and split.

        When it is not cached (a paper dataset, or a deleted file) it is regenerated
        without drawing and checked against the saved concepts and labels.
        """
        if self._benchmark is not None:
            return self._benchmark
        path = os.path.join(self.root_dir, "benchmark.pt")
        if not os.path.exists(path):
            data = self._generate_splits(self._generator(render=False))
            parts = (data.train, data.val, data.test)
            values = torch.load(self.processed_paths[1], weights_only=False).numpy()
            mine = values[:, :-1], values[:, -1]
            theirs = (
                np.concatenate([np.asarray(p.C) for p in parts]),
                np.concatenate([np.asarray(p.y) for p in parts]),
            )
            if not all(np.array_equal(a, b) for a, b in zip(mine, theirs)):
                raise RuntimeError(
                    f"{type(self).__name__}: concept-benchmark does not reproduce the data in {self.root_dir}."
                )
            self._save_benchmark(data)
        self._benchmark = torch.load(path, weights_only=False)
        return self._benchmark

    def _per_split(self, load, data=None) -> np.ndarray:
        """``load(split)`` for train, val and test, stacked in this dataset's row order."""
        data = self.benchmark_data() if data is None else data
        return np.concatenate([np.asarray(load(part)) for part in (data.train, data.val, data.test)])

    def _annotated_source(self) -> Dict[str, AnnotatedTensor]:
        """Concepts and task with concept noise, missingness and label noise, as in concept-benchmark."""
        if not self.annotation_options:
            return {}
        data = copy.deepcopy(self.benchmark_data())
        samplers = {
            "concept_noise": data.sample_concept_noise,
            "missingness": data.sample_concept_missingness,
            "label_noise": data.sample_label_noise,
        }
        for index, (option, sample) in enumerate(samplers.items()):
            if option in self.annotation_options:
                # an independent stream per option, so missing labels are not the flipped ones
                rng = np.random.default_rng([self.seed, index])
                sample(enable=True, **{"rng": rng, **self.annotation_options[option]})
        concepts = self._per_split(lambda part: np.asarray(part.C, dtype=np.float32), data)
        labels = self._per_split(lambda part: np.asarray(part.y, dtype=np.float32), data)
        values = torch.from_numpy(np.column_stack([concepts, labels]))
        return {"annotated": AnnotatedTensor(values, self._full_annotations(), axis=-1)}

    def _full_annotations(self) -> Annotations:
        """Annotations of every saved column (the concepts and the task), whatever the subset."""
        return torch.load(self.processed_paths[2], weights_only=False)

    def _sources(self) -> Dict[str, AnnotatedTensor]:
        return self._annotated_source()

    # ------------------------------------------------------------------
    # Inputs: lazy images, text, or tabular digits
    # ------------------------------------------------------------------

    def load_raw(self):
        self.maybe_build()
        logger.info(f"Loading {type(self).__name__} from {self.root_dir}")
        if self.modality == "image":
            with open(self.processed_paths[0]) as fh:
                inputs = [os.path.join(self.root_dir, f) for f in fh.read().split("\n")]
        elif self.modality == "text":
            with open(self.processed_paths[0]) as fh:
                inputs = json.load(fh)
        else:
            inputs = torch.load(self.processed_paths[0], weights_only=False)
        concepts = torch.load(self.processed_paths[1], weights_only=False)
        annotations = torch.load(self.processed_paths[2], weights_only=False)
        graph = pd.read_hdf(self.processed_paths[4], "graph")
        return inputs, concepts, annotations, graph

    def load(self):
        return self.load_raw()

    def __getitem__(self, item: int) -> dict:
        sample = super().__getitem__(item)
        if self.embs_precomputed or self.modality != "image":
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
        if self.modality == "text" and not self.embs_precomputed:
            return ()  # one string per sample; a text backbone sets the feature size
        return tuple(self[0]["inputs"]["x"].shape)

    @property
    def shape(self) -> tuple:
        return (self.n_samples, *self.n_features)


ROBOT_CONCEPTS = ["head_shape", "body_shape", "has_knees", "has_antennae", "ears_shape", "mouth_type"]
SUDOKU_CONCEPTS = [f"{kind}_valid_{j}" for kind in ("row", "col", "block") for j in range(1, 10)]
ROBOT_OPTIONS = frozenset({
    "concept_preset", "label_rule", "label_formula", "rng_seed", "concepts", "expand_concepts",
    "renders_per_robot",
})
SUDOKU_OPTIONS = frozenset({
    "n_boards", "valid_board_ratio", "max_cell_swaps", "block_size", "blank_cell_ratio",
    "symbol_cell_ratio",
})
SUDOKU_IMAGE_OPTIONS = frozenset({
    "cell_px", "cell_margin_px", "gridline_px", "block_border_px", "font_size", "font_style",
    "pencil_mark_ratio", "pencil_mark_sizes", "printed_digit_ratio", "render_options",
})


class RobotsDataset(_ConceptBenchmarkDataset):
    """Fictional robots labeled Glorp (1) or Drent (0) from their body parts.

    Robots whose label follows a known rule over binary concepts (head, body and ear
    shape, mouth, antennae, knees, foot shape), as 32 px color images or as text. The
    paper's split trains on 3,800 robots with six of ten foot subtypes and tests on
    10,000 robots with all ten, so a concept set can miss cases seen only at test time.

    Args:
        name: One of the paper's datasets, downloaded from the Hugging Face Hub:

            * ``'robots-true-concepts'``: the 7 concepts of the labeling rule.
            * ``'robots-human-concepts'``: ``foot_shape`` replaced by the six foot
              subtypes seen in training (misspecified concepts).

            Leave ``None`` (default) to generate a dataset (needs ``concept-benchmark``).
        root: Directory of the cached datasets. Defaults to ``./data/robots``.
        seed: Generation and split seed (default 1014, the paper's first seed).
        generator_kwargs: Options of ``concept_benchmark.robots.DatasetGenerator`` that
            change the data: ``concept_preset`` (``'ground_truth'`` or
            ``'foot_subtypes'``), ``label_rule`` (``'balanced'`` or ``'sparse'``),
            ``label_formula``, ``rng_seed``, ``concepts``, ``expand_concepts``,
            ``renders_per_robot``; for images also ``image_size`` and ``color_mode``; for
            text also ``template_complexity`` and ``corpus_file``.
        modality: ``'image'`` (default) or ``'text'``. Text inputs are strings.
        split: ``'paper'`` (default) or a dict of ``test_size``,
            ``val_size``, ``train_size``, ``stratify`` (``'label'``), ``groups``
            (``'row_index'`` keeps the texts of one robot together) and
            ``sampling_constraints``, passed to ``concept_benchmark``'s ``sample()``.
            The paper's text split is 65/20/15, grouped by robot and stratified on the
            label. Either way the dataset keeps the concepts of ``concept_preset``.
        annotations: Concept-annotation and label quality, as a dict with any of
            ``concept_noise``, ``missingness`` (``mechanism='mcar'`` or ``'mnar'``;
            missing values are NaN unless ``fill_value`` is set) and ``label_noise``,
            each the keyword arguments of the matching ``concept_benchmark`` method. The
            result is the generated concept source ``'annotated'``.
        ai_concepts: The paper's automated concept sets to attach as generated sources:
            any of ``'machine_labeled'``, ``'llm_written'``, ``'clip_words'`` (0/1 labels;
            scores with :meth:`ai_concept_scores`). Color image robots of the default
            catalog only.
        intervention_sources: The paper's interveners whose answers to attach as
            generated sources ``'intervention_<name>'``: any of ``'perfect'``,
            ``'expert'``, ``'llm'``. Pass a batch's source to
            :class:`~torch_concepts.nn.GroundTruthIntervention` to intervene with it.
        intervention_accuracy: Accuracy of the expert (default 0.8, as in the paper).
        intervention_seed: Seed of the expert's mistakes.
        concept_source: Name of the generated source used as ``dataset.concepts``
            (e.g. ``'annotated'`` or ``'machine_labeled'``); default: the true concepts.
        concept_subset: Optional subset of concept names to keep.
        label_descriptions: Optional mapping from concept name to description.

    References:
        J. Skirzyński, H. Cheon, S. Kadekodi, M. Stewart, B. Ustun. "Measuring What Matters:
        Synthetic Benchmarks for Concept Bottleneck Models." NeurIPS 2026.
        https://arxiv.org/abs/2606.04326

    See also:
        Code and the full pipelines of the paper (models, interventions, Gain and
        WorkSaved): https://github.com/ustunb/concept-benchmark
        (``pip install concept-benchmark``). Datasets on the Hugging Face Hub:
        https://huggingface.co/juliannski

    The last concept, ``glorp``, is the task. Use
    :class:`~torch_concepts.data.splitters.NativeSplitter` for the saved split.

    Example:
        >>> from torch_concepts.data import RobotsDataset
        >>> paper = RobotsDataset(name="robots-human-concepts")      # doctest: +SKIP
        >>> sparse = RobotsDataset(seed=1015, generator_kwargs={"label_rule": "sparse"})  # doctest: +SKIP
        >>> noisy = RobotsDataset(annotations={"concept_noise": {"p": 0.2}},
        ...                       concept_source="annotated")        # doctest: +SKIP
    """

    BENCHMARK = "robots"
    PREDEFINED = {
        "robots-true-concepts": ROBOT_CONCEPTS + ["foot_shape"],
        "robots-human-concepts": ROBOT_CONCEPTS + [
            "foot_shape_flat_trapezoid", "foot_shape_flat_square", "foot_shape_flat_5sided",
            "foot_shape_pointy_rounded", "foot_shape_pointy_square", "foot_shape_pointy_4sided",
        ],
    }
    PAPER_GENERATOR = {
        "robots-true-concepts": {"concept_preset": "ground_truth"},
        "robots-human-concepts": {"concept_preset": "foot_subtypes"},
    }
    TASK = "glorp"
    DEFAULT_SEED = 1014
    MODALITIES = {
        "image": ROBOT_OPTIONS | {"image_size", "color_mode"},
        "text": ROBOT_OPTIONS | {"template_complexity", "corpus_file"},
    }
    AI_CONCEPTS = ("machine_labeled", "llm_written", "clip_words")
    INTERVENERS = ("perfect", "expert", "llm")

    def __init__(
        self,
        name: Optional[str] = None,
        root: Optional[str] = None,
        seed: Optional[int] = None,
        generator_kwargs: Optional[Mapping] = None,
        modality: str = "image",
        split: Union[str, Mapping] = "paper",
        annotations: Optional[Mapping] = None,
        ai_concepts: Optional[List[str]] = None,
        intervention_sources: Optional[List[str]] = None,
        intervention_accuracy: float = 0.8,
        intervention_seed: int = 0,
        concept_source: Optional[str] = None,
        concept_subset: Optional[List[str]] = None,
        label_descriptions: Optional[Mapping] = None,
    ):
        self.ai_concepts = list(ai_concepts or [])
        self.intervention_sources = list(intervention_sources or [])
        self.intervention_accuracy = intervention_accuracy
        self.intervention_seed = intervention_seed
        for value, allowed, option in (
            (self.ai_concepts, self.AI_CONCEPTS, "ai_concepts"),
            (self.intervention_sources, self.INTERVENERS, "intervention_sources"),
        ):
            unknown = sorted(set(value) - set(allowed))
            if unknown:
                raise ValueError(f"RobotsDataset: unknown {option} {unknown}; use {list(allowed)}.")
        if (self.ai_concepts or self.intervention_sources) and modality != "image":
            raise ValueError("RobotsDataset: AI concepts and intervention answers exist for image robots only.")
        super().__init__(
            name=name, root=root, seed=seed, generator_kwargs=generator_kwargs,
            modality=modality, split=split, annotations=annotations,
            concept_source=concept_source, concept_subset=concept_subset,
            label_descriptions=label_descriptions,
        )

    def _sources(self) -> Dict[str, AnnotatedTensor]:
        sources = super()._sources()
        if not (self.ai_concepts or self.intervention_sources):
            return sources
        robots = _import_concept_benchmark()[2]["robots"]
        labels = torch.load(self.processed_paths[1], weights_only=False)[:, -1:]
        for source in self.ai_concepts:
            values = self._per_split(lambda part: robots.load_ai_concepts(part, source)[0])
            names = robots.load_ai_concepts(self.benchmark_data().train, source)[1]
            sources[source] = AnnotatedTensor(
                torch.cat([torch.from_numpy(values.astype(np.float32)), labels], dim=1),
                _binary_annotations(names + [self.TASK]),
                axis=-1,
            )
        for source in self.intervention_sources:
            values = self._per_split(lambda part: robots.load_intervention_answers(
                part, source, accuracy=self.intervention_accuracy, seed=self.intervention_seed,
            ))
            sources[f"intervention_{source}"] = AnnotatedTensor(
                torch.cat([torch.from_numpy(values.astype(np.float32)), labels], dim=1),
                self._full_annotations(),
                axis=-1,
            )
        return sources

    def _generate_splits(self, generator):
        """Robots keep the concepts of ``concept_preset``, as concept-benchmark's own splits do."""
        settings = _import_concept_benchmark()[0].config
        preset = generator.config.concept_preset
        if self.modality == "text":
            excluded = settings.TEXT_PRESET_EXCLUDED_CONCEPTS[preset]
        else:
            excluded = settings.PRESET_EXCLUDED_CONCEPTS[preset]
        if self.modality == "text" and self.split == "paper":
            # the split of scripts/robot_text_pipeline.py in the concept-benchmark repository
            data = generator.generate()
            self._drop(data, excluded)
            data.sample(test_size=0.15, val_size=0.2, groups=data.meta["row_index"], stratify=data.y,
                        seed=self.seed + 1)
            return data
        data = super()._generate_splits(generator)
        if self.split != "paper":
            # after the split, so sampling constraints can name foot subtypes
            self._drop(data, excluded)
        return data

    @staticmethod
    def _drop(data, excluded) -> None:
        present = [name for name in excluded if name in data.concepts]
        if present:
            data.drop_concepts(present)

    def ai_concept_scores(self, source: str) -> AnnotatedTensor:
        """Scores in [0, 1] of one of the paper's automated concept sets, before the 0.5 cutoff."""
        robots = _import_concept_benchmark()[2]["robots"]
        if source not in self.AI_CONCEPTS:
            raise ValueError(f"RobotsDataset: source must be one of {list(self.AI_CONCEPTS)}, got {source!r}.")
        values = self._per_split(lambda part: robots.load_ai_concept_scores(part, source)[0])
        names = robots.load_ai_concept_scores(self.benchmark_data().train, source)[1]
        return AnnotatedTensor(
            torch.from_numpy(values.astype(np.float32)),
            Annotations(labels=names, cardinalities=[1] * len(names), types=["continuous"] * len(names)),
            axis=-1,
        )


class SudokuDataset(_ConceptBenchmarkDataset):
    """Handwritten 9x9 Sudoku boards labeled valid (1) or invalid (0).

    Each image is a board written in its own handwriting, with printed starters and
    pencil marks. The 27 binary concepts say whether each row, column and block holds
    every digit once, and the label is their AND, so a model can automate the boards
    it is sure of and send uncertain concepts to a person.

    Args:
        name: ``'sudoku'``, the paper's 1,000 boards at 50 px per cell (600/200/200),
            downloaded from the Hugging Face Hub. Leave ``None`` (default) to generate
            boards (needs ``concept-benchmark``).
        root: Directory of the cached datasets. Defaults to ``./data/sudoku``.
        seed: Generation and split seed (default 171, the paper's first seed).
        generator_kwargs: Options of ``concept_benchmark.sudoku.DatasetGenerator`` that
            change the data: ``n_boards``, ``valid_board_ratio``, ``max_cell_swaps``,
            ``block_size``, ``blank_cell_ratio``, ``symbol_cell_ratio``; for images also
            ``cell_px``, ``cell_margin_px``, ``gridline_px``, ``block_border_px``,
            ``font_size``, ``font_style``, ``pencil_mark_ratio``, ``pencil_mark_sizes``,
            ``printed_digit_ratio`` and ``render_options``.
        modality: ``'image'`` (default) or ``'tabular'`` (the board's digits).
        split: ``'paper'`` (default; 60/20/20 stratified on the label) or a dict of
            ``test_size``, ``val_size``, ``train_size``, ``stratify`` (``'label'``) and
            ``sampling_constraints``.
        annotations: As in :class:`RobotsDataset`: ``concept_noise``, ``missingness``,
            ``label_noise``; the result is the generated concept source ``'annotated'``.
        concept_source: Name of the generated source used as ``dataset.concepts``.
        concept_subset: Optional subset of concept names to keep.
        label_descriptions: Optional mapping from concept name to description.

    References:
        J. Skirzyński, H. Cheon, S. Kadekodi, M. Stewart, B. Ustun. "Measuring What Matters:
        Synthetic Benchmarks for Concept Bottleneck Models." NeurIPS 2026.
        https://arxiv.org/abs/2606.04326

    See also:
        Code and the full pipelines of the paper (models, interventions, Gain and
        WorkSaved): https://github.com/ustunb/concept-benchmark
        (``pip install concept-benchmark``). Datasets on the Hugging Face Hub:
        https://huggingface.co/juliannski

    The last concept, ``valid``, is the task. Use
    :class:`~torch_concepts.data.splitters.NativeSplitter` for the saved split.

    Example:
        >>> from torch_concepts.data import SudokuDataset
        >>> paper = SudokuDataset(name="sudoku")                        # doctest: +SKIP
        >>> small = SudokuDataset(generator_kwargs={"cell_px": 10})     # doctest: +SKIP
    """

    BENCHMARK = "sudoku"
    PREDEFINED = {"sudoku": SUDOKU_CONCEPTS}
    PAPER_GENERATOR = {"sudoku": {}}
    TASK = "valid"
    DEFAULT_SEED = 171
    MODALITIES = {"image": SUDOKU_OPTIONS | SUDOKU_IMAGE_OPTIONS, "tabular": SUDOKU_OPTIONS}
