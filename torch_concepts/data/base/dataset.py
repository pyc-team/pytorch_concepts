"""
Base dataset class for concept-annotated datasets.

This module provides the ConceptDataset class, which serves as the foundation
for all concept-based datasets in the torch_concepts package.
"""
from abc import abstractmethod
from collections.abc import Mapping, Sequence
import functools
import hashlib
import inspect
import json
import os
import logging
import uuid
import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, default_collate
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple, Union
import warnings

from ...concept_graph import ConceptGraph
from ...annotations import Annotations
from ...tensor import AnnotatedTensor
from ..utils import files_exist, parse_tensor, convert_precision
from ..generation.base.pipeline import ConceptGenerationPipeline

# TODO: implement masks for missing values
# TODO: add exogenous
# TODO: range for continuous concepts
# TODO: add possibility to annotate multiple axis (e.g., for relational concepts)

logger = logging.getLogger(__name__)


def _canonical(value):
    """A JSON-ready copy of ``value``, equal for equal configurations: arrays and
    tensors become lists and dict keys strings, so that tuple keys (e.g. ToyDAG's
    probability tables) and large arrays, which ``str`` abbreviates, are compared
    by value. Any mapping or sequence counts as a dict or list, so that a
    configuration loaded by Hydra keys the same folder as the same values in Python.
    A function (e.g. a transform) is keyed by its name and source code."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {k if isinstance(k, str) else repr(_canonical(k)): _canonical(v)
                for k, v in value.items()}
    if isinstance(value, Sequence):
        return [_canonical(v) for v in value]
    if isinstance(value, (np.ndarray, Tensor)):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset)):  # sorted: set order changes between processes
        return sorted((_canonical(v) for v in value), key=repr)
    if inspect.isfunction(value):  # editing it rebuilds; the globals it reads are not keyed
        try:
            source = inspect.getsource(value)
        except (OSError, TypeError):
            raise TypeError(f"function {value.__qualname__!r} has no source code "
                            "to key a cache with") from None
        return f"{value.__module__}.{value.__qualname__}:{hashlib.sha1(source.encode()).hexdigest()[:10]}"
    text = repr(value)
    if " at 0x" in text or "..." in text:  # a memory address, or abbreviated (a DataFrame)
        raise TypeError(f"{text[:60]!r} has no stable, complete text form to key a cache with")
    return text


#: Constructor arguments no dataset lists in ``cache_keys`` or ``cache_ignore``: they
#: never change the stored data, being where it lives or applied by
#: :class:`ConceptDataset` after loading.
_UNKEYED = ("root", "concept_subset", "label_descriptions")


def _cache_contract_problems(cls) -> List[str]:
    """How dataset class ``cls`` breaks the caching contract, if it does: when it
    takes a ``root``, each other constructor argument is in its ``cache_keys`` or
    ``cache_ignore``, and those name only constructor arguments."""
    parameters = inspect.signature(cls.__init__).parameters
    arguments = {name for name, p in parameters.items() if name != "self"
                 and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    if "root" not in arguments:  # keeps nothing on disk
        return []
    keys, ignored = set(cls.cache_keys), set(cls.cache_ignore)
    problems = []
    unclassified = arguments - keys - ignored - set(_UNKEYED)
    if unclassified:
        problems.append(
            f"{cls.__name__}: constructor arguments {sorted(unclassified)} are in neither "
            "cache_keys nor cache_ignore. Add to cache_keys each that changes the stored "
            "data (processed files or embeddings), so that its values get separate "
            "caches, and the others to cache_ignore."
        )
    passes_on = any(p.kind is p.VAR_KEYWORD for p in parameters.values())
    if (keys | ignored) - arguments and not passes_on:  # else they may come through **kwargs
        problems.append(f"{cls.__name__}: cache_keys or cache_ignore name "
                        f"{sorted((keys | ignored) - arguments)}, which its constructor does not take.")
    if keys & ignored:
        problems.append(f"{cls.__name__}: {sorted(keys & ignored)} both in cache_keys and cache_ignore.")
    return problems


def _write_atomically(path: str, text: str) -> None:
    """Write ``path`` through a uniquely named temporary file, so that concurrent
    writers never clash and nobody reads it half-written."""
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    with open(temporary, "w") as f:
        f.write(text)
    os.replace(temporary, path)


def _write_catalogue(directory: str) -> None:
    """Write ``directory/catalogue.json``: the ``config.json`` of each configuration
    folder in ``directory``, by folder name, to find a folder without opening each.
    It is rebuilt from those files rather than updated, so a folder deleted by hand
    drops out, and one missed by a concurrent run returns at the next rebuild."""
    catalogue = {}
    for name in sorted(os.listdir(directory)):
        try:
            with open(os.path.join(directory, name, "config.json")) as f:
                catalogue[name] = json.load(f)
        except (OSError, ValueError):  # not a configuration folder, or one being written
            continue
    _write_atomically(os.path.join(directory, "catalogue.json"), json.dumps(catalogue, indent=2))

class ConceptDataset(Dataset):
    """
    Base class for concept-annotated datasets.

    This class extends PyTorch's Dataset to support concept annotations,
    concept graphs, and various metadata. It provides a unified interface
    for working with datasets that have both input features and concept labels.

    Attributes:
        name (str): Name of the dataset.
        precision (int or str): Numerical precision for tensors (16, 32, or 64).
        input_data (Tensor): Input features/images.
        native_concepts (AnnotatedTensor, optional): Persistent native concept
            values and their metadata.
        concepts (AnnotatedTensor, optional): Concept supervision currently
            selected for model training.
        generated_concepts (dict[str, AnnotatedTensor]): Generated sample-level
            concept values and metadata keyed by pipeline output name.

    Args:
        input_data: Input features as numpy array, pandas DataFrame, or Tensor.
        concepts: Optional native concept values as a numpy array, pandas
            DataFrame, Tensor, or AnnotatedTensor, with shape
            (n_samples, n_concepts), or (n_samples, ..., n_concepts) with leading
            axes such as time steps. Categorical values are class indices.
        annotations: Optional metadata for plain concept values. Must be omitted when
            concepts is an AnnotatedTensor, whose attached metadata is used.
            When no metadata is provided the dataset assumes every concept is binary,
            with a warning. Omit both arguments for a dataset without native concepts;
            annotations without concept values are not supported.
        graph: Optional concept graph, a pandas DataFrame adjacency matrix
            indexed by concept names.
        concept_names_subset: Optional list to select subset of concepts.
        reorder_by_type: Group same-type concepts contiguously -- binary, then
            categorical (ascending cardinality), then continuous (default:
            True), so type-based slicing on the resulting AnnotatedTensor is a
            view instead of a copy. Ties keep their relative order.
        precision: Numerical precision (16, 32, or 64, default: 32).
        exogenous: Optional exogenous variables (not yet implemented).

    Raises:
        TypeError: If concepts uses an unsupported input type.
        ValueError: If both an AnnotatedTensor and separate annotations are
            supplied; annotations are supplied without concepts; annotated
            values do not describe the concept columns (last axis) of the
            tensor, or an invalid concept shape or subset is requested.
        RuntimeError: If concept values and inputs have different sample counts.

    Example:
        >>> import torch
        >>> from torch_concepts import Annotations, AnnotatedTensor
        >>> from torch_concepts.data.base.dataset import ConceptDataset
        >>> X = torch.randn(100, 28, 28)  # 100 images
        >>> C = torch.randint(0, 2, (100, 5))  # 5 binary concepts
        >>> annotations = Annotations(labels=['c1', 'c2', 'c3', 'c4', 'c5'])
        >>> dataset = ConceptDataset(X, C, annotations=annotations)
        >>> len(dataset)
        100

        An AnnotatedTensor can supply both values and metadata:

        >>> annotated_concepts = AnnotatedTensor(C, annotations, axis=-1)
        >>> dataset = ConceptDataset(X, concepts=annotated_concepts)
        >>> dataset.concept_names
        ['c1', 'c2', 'c3', 'c4', 'c5']
    """

    # Set by ``ConceptDataModule(max_samples=...)``: the rows are a random draw,
    # and which draw (None = from the global RNG, so not reproducible).
    is_subset: bool = False
    subset_seed: Optional[int] = None

    def __init__(
        self,
        input_data: Union[np.ndarray, pd.DataFrame, Tensor],
        concepts: Optional[Union[np.ndarray, pd.DataFrame, Tensor, AnnotatedTensor]] = None,
        annotations: Optional[Annotations] = None,
        graph: Optional[pd.DataFrame] = None,
        concept_names_subset: Optional[List[str]] = None,
        reorder_by_type: bool = True,
        precision: Union[int, str] = 32,
        name: Optional[str] = None,
        # TODO: implement handling of exogenous inputs
    ):
        super(ConceptDataset, self).__init__()

        # Set info
        self.name = name if name is not None else self.__class__.__name__
        self.precision = precision
        self.embs_precomputed = False  # whether input_data 
                                       # contains precomputed embeddings
        self.native_concepts: Optional[AnnotatedTensor] = None
        self.concepts: Optional[AnnotatedTensor] = None
        self.use_as_gt = False
        self.generated_gt_name: Optional[str] = None
        self.generated_concepts: Dict[str, AnnotatedTensor] = {}
        self._ground_truth_annotations: Optional[Annotations] = None
        self._ground_truth_source: Optional[str] = None

        self.input_data: Tensor = parse_tensor(input_data, 'input', self.precision)
        native_values, annotations = self._normalize_native_concepts(
            concepts, annotations
        )

        # sanity check
        axis_annotations = annotations

        if axis_annotations is not None and axis_annotations.cardinalities is not None:
            concept_names_with_cardinality = [name for name, card in zip(axis_annotations.labels, axis_annotations.cardinalities) if card is not None]
            concept_names_without_cardinality = [name for name in axis_annotations.labels if name not in concept_names_with_cardinality]
            if concept_names_without_cardinality:
                raise ValueError(f"Cardinalities list provided but missing cardinality for concepts: {concept_names_without_cardinality}")

        # set concept annotations
        self._annotations = annotations
        self._all_concept_annotations: Optional[Annotations] = None
        if annotations is None:
            if concept_names_subset is not None:
                raise ValueError(
                    "concept_names_subset requires native concept annotations."
                )
        else:
            # maybe reduce annotations based on subset of concept names
            self._maybe_reduce_annotations(annotations,
                                           concept_names_subset)
            # group same-type concepts contiguously (stable within each type) so
            # AnnotatedTensor.binary()/.categorical()/.continuous() resolve to a
            # view instead of a per-batch advanced-index copy
            if reorder_by_type:
                self._annotations = self._maybe_reorder_by_type(self._annotations)

        # Store native concept data C
        if native_values is not None:
            self.set_concepts(native_values)
        else:
            self._resolve_ground_truth()

        # Store graph
        self._graph = None
        if graph is not None:
            self.set_graph(graph)  # graph among all concepts

        self.scalers = {}  # dict of fitted scalers for input and concepts

    def _normalize_native_concepts(
        self,
        concepts: Optional[Union[np.ndarray, pd.DataFrame, Tensor, AnnotatedTensor]],
        annotations: Optional[Annotations],
    ) -> tuple[Optional[AnnotatedTensor], Optional[Annotations]]:
        """Return labeled native values and the complete declared native schema."""
        if concepts is None:
            if annotations is not None:
                raise ValueError("annotations requires native concept values.")
            return None, None

        if isinstance(concepts, AnnotatedTensor):
            if annotations is not None:
                raise ValueError(
                    "Do not provide annotations when concepts is an "
                    "AnnotatedTensor; use its attached annotation."
                )
            self._validate_native_concepts(concepts)
            annotations = concepts.annotations
            values = concepts.tensor
        elif isinstance(concepts, (Tensor, np.ndarray, pd.DataFrame)):
            if concepts.ndim < 2:
                raise ValueError(
                    "Native concepts must have shape (n_samples, n_concepts) "
                    "or (n_samples, ..., n_concepts)."
                )
            if annotations is None:
                warnings.warn("No concept annotations provided. These will be set to default numbered "
                             "concepts 'concept_{i}'. All concepts will be treated as binary.")
                n = concepts.shape[-1]
                annotations = Annotations(
                    labels=[f"concept_{i}" for i in range(n)],
                    cardinalities=[1] * n,
                    types=['binary'] * n,
                )
            elif isinstance(concepts, pd.DataFrame):
                missing = [label for label in annotations.labels if label not in concepts.columns]
                if missing:
                    raise ValueError(f"Native concepts are missing required labels: {missing}.")
                concepts = concepts[annotations.labels]
            values = concepts
        else:
            raise TypeError(
                "concepts must be a Tensor, np.ndarray, pd.DataFrame, "
                "AnnotatedTensor, or None."
            )

        values = parse_tensor(values, 'concepts', self.precision)
        concept_annotations = annotations.to_concept_space()
        if values.shape[-1] != concept_annotations.size:
            raise ValueError(
                "Native concepts must have one column per concept; "
                f"got {values.shape[-1]} columns for {concept_annotations.size} concepts."
            )
        native_values = AnnotatedTensor(values, concept_annotations, axis=-1)
        self._validate_native_concepts(native_values)
        return native_values, annotations

    def _validate_native_concepts(self, concepts: AnnotatedTensor) -> None:
        """Validate native tensor layout and alignment with dataset rows."""
        if not isinstance(concepts, AnnotatedTensor):
            raise TypeError("Native concepts must be an AnnotatedTensor.")
        if concepts.dim() < 2 or (concepts.dim() > 2 and concepts.axis != -1):
            raise ValueError(
                "Annotated concepts must have shape (n_samples, ..., n_concepts), "
                "with metadata on the last axis."
            )
        if concepts.shape[0] != self.n_samples:
            raise RuntimeError(
                f"Concepts has {concepts.shape[0]} samples but "
                f"input_data has {self.n_samples}."
            )
        if concepts.shape[-1] != len(concepts.annotations.labels):
            raise ValueError(
                "Native concepts must have one column per concept; "
                "categorical values must be class indices, not per-state scores."
            )

    def __repr__(self):
        """
        Return string representation of the dataset.

        Returns:
            str: String showing dataset name and dimensions.
        """
        return f"{self.name}(n_samples={self.n_samples}, n_features={self.n_features}, n_concepts={self.n_concepts})"

    def __len__(self) -> int:
        """
        Return number of samples in the dataset.

        Returns:
            int: Number of samples.
        """
        return self.n_samples
    
    def __getitem__(self, item):
        """Return a sample using the common concept-dataset dictionary shape.

        ``concepts['c']`` is the sole learner-facing supervision key and is
        indexed directly from the dataset's currently selected concepts.
        """
        x = self.input_data[item]
        # Plain rows, for default_collate; collate re-annotates the batch.
        selected = (
            self.concepts.tensor[item]
            if self.concepts is not None
            else None
        )
        native = (
            self.native_concepts.tensor[item]
            if self.native_concepts is not None
            else None
        )
        generated = {
            name: values.tensor[item]
            for name, values in self.generated_concepts.items()
        }

        return {
            "inputs": {"x": x},
            "concepts": {
                "c": selected,
                "native": native,
                "generated": generated,
            },
        }

    def collate(self, samples):
        """Collate samples into a batch, re-annotating the ground-truth concepts.

        Per-sample (plain) concept rows are stacked into
        ``(batch, ..., n_concepts)`` tensors and re-wrapped as
        :class:`~torch_concepts.tensor.AnnotatedTensor` carrying the same
        metadata as their selected, native, or generated source. Unavailable
        selected/native views remain ``None``. Any fitted scalers are attached
        under ``'scalers'`` (a reference to the dataset-level dict, so the
        learner can transform in scaled space and report metrics in the
        original scale). Used as the DataLoader ``collate_fn`` by
        :class:`ConceptDataModule`.
        """
        def collate_optional(values, annotations, name):
            if all(value is None for value in values):
                return None
            if any(value is None for value in values):
                raise ValueError(
                    f"Cannot collate {name}: only some samples contain values."
                )
            collated = default_collate(values)
            if annotations is not None:
                collated = AnnotatedTensor(collated, annotations, axis=-1)
            return collated

        generated_keys = tuple(self.generated_concepts)
        expected_keys = set(generated_keys)
        for index, sample in enumerate(samples):
            sample_keys = set(sample["concepts"]["generated"])
            if sample_keys != expected_keys:
                raise ValueError(
                    "Generated concept sources must be consistent across "
                    f"samples; sample {index} has {sorted(sample_keys)}, "
                    f"expected {sorted(expected_keys)}."
                )

        concept_samples = [sample["concepts"] for sample in samples]
        batch = {
            "inputs": default_collate([sample["inputs"] for sample in samples]),
            "concepts": {
                "c": collate_optional(
                    [concepts["c"] for concepts in concept_samples],
                    self._ground_truth_annotations,
                    "selected concepts",
                ),
                "native": collate_optional(
                    [concepts["native"] for concepts in concept_samples],
                    (
                        self.native_concepts.annotations
                        if self.native_concepts is not None
                        else None
                    ),
                    "native concepts",
                ),
                "generated": {
                    name: collate_optional(
                        [concepts["generated"][name] for concepts in concept_samples],
                        self.generated_concepts[name].annotations,
                        f"generated concepts {name!r}",
                    )
                    for name in generated_keys
                },
            },
        }
        if self.scalers:
            batch['scalers'] = self.scalers
        return batch


    # Dataset properties #####################################################

    @property
    def n_samples(self) -> int:
        """
        Number of samples in the dataset.

        Returns:
            int: Number of samples.
        """
        return self.input_data.size(0)

    @property
    def n_features(self) -> tuple:
        """
        Shape of features in dataset's input (excluding number of samples).

        Returns:
            tuple: Shape of input features.
        """
        return tuple(self.input_data.size()[1:])

    @property
    def n_concepts(self) -> int:
        """
        Number of concepts in the dataset.

        Returns:
            int: Number of concepts, or 0 if no concepts.
        """
        return len(self.concept_names) if self.has_concepts else 0

    @property
    def concept_names(self) -> List[str]:
        """
        List of concept names in the dataset.

        Returns:
            List[str]: Names of all concepts.
        """
        if self.concepts is None:
            return []
        return self.concepts.annotations.labels

    @property
    def native_annotations(self) -> Optional[Annotations]:
        """Declared native schema, independent of the selected ground truth."""
        return self._annotations

    @property
    def annotations(self) -> Optional[Annotations]:
        """The concept schema: a categorical concept keeps its cardinality, so a
        model can size its variables. Native ground truth returns the declared
        schema, a generated one the annotation its pipeline produced.
        ``concepts.annotations`` describes the stored tensor instead — one column
        per concept when native, whatever the pipeline shipped when generated."""
        if self._ground_truth_source == "native" and self._annotations is not None:
            return self._annotations
        return self.concepts.annotations if self.concepts is not None else None

    @property
    def shape(self) -> tuple:
        """Shape of the input tensor."""
        return tuple(self.input_data.size())

    @property
    def exogenous(self) -> Dict[str, Tensor]:
        """Mapping of dataset's exogenous variables."""
        # return {name: attr['value'] for name, attr in self._exogenous.items()}
        raise NotImplementedError("Exogenous variables are not supported for now.")

    @property
    def n_exogenous(self) -> int:
        """Number of exogenous variables in the dataset."""
        # return len(self._exogenous)
        raise NotImplementedError("Exogenous variables are not supported for now.")

    @property
    def graph(self) -> Optional[ConceptGraph]:
        """Adjacency matrix of the causal graph between concepts."""
        return self._graph

    # Dataset flags #####################################################

    @property
    def has_exogenous(self) -> bool:
        """Whether the dataset has exogenous information."""
        # return self.n_exogenous > 0
        raise NotImplementedError("Exogenous variables are not supported for now.")

    @property
    def has_native_concepts(self) -> bool:
        """Whether the dataset provides native concept annotations."""
        return self.native_concepts is not None

    @property
    def has_generated_concepts(self) -> bool:
        """Whether generated concept vocabularies are available."""
        return bool(self.generated_concepts)

    @property
    def has_concepts(self) -> bool:
        """Whether concept supervision is available for training."""
        return self.concepts is not None

    @property
    def root(self) -> str:
        return self._root

    @root.setter
    def root(self, value):
        # Expanded once, so that every use of the root reads the same folder.
        self._root = None if value is None else os.path.expanduser(os.fspath(value))

    @property
    def root_dir(self) -> str:
        if isinstance(self.root, str):
            return os.path.normpath(self.root)
        raise ValueError("Invalid root directory")
        
    @property
    @abstractmethod
    def raw_filenames(self) -> List[str]:
        """The list of raw filenames in the :obj:`self.root_dir` folder that must be
        present in order to skip `download()`. Should be implemented by subclasses."""
        pass

    @property
    @abstractmethod
    def processed_filenames(self) -> List[str]:
        """The list of processed filenames in the :obj:`self.processed_dir` folder that must
        be present in order to skip `build()`. Should be implemented by subclasses."""
        pass

    @property
    def raw_paths(self) -> List[str]:
        """The absolute paths of the raw files that must be present in order to skip downloading."""
        return [os.path.join(self.root_dir, f) for f in self.raw_filenames]

    @property
    def processed_paths(self) -> List[str]:
        """The absolute paths of the processed files that must be present in order to skip building."""
        return [os.path.join(self.processed_dir, f) for f in self.processed_filenames or []]

    # Configuration-keyed cache ######################################################

    #: Constructor arguments that change the stored data: the processed files or the
    #: cached embeddings (e.g. ``("seed", "n_gen")``). Each combination of their
    #: values gets its own folder, ``root_dir/<hash>`` (see :attr:`processed_dir`).
    cache_keys: Tuple[str, ...] = ()
    #: Constructor arguments that do not, beyond ``root``, ``concept_subset`` and
    #: ``label_descriptions``. A dataset taking a ``root`` lists each of its other
    #: arguments in one of the two; a class that does not is warned when defined.
    cache_ignore: Tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs):
        """Record the values a dataset's constructor receives for its
        :attr:`cache_keys`, before it runs: the dataset need not keep them, and
        what it later does to its attributes cannot move its cache."""
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get("__init__")
        if init is not None:
            signature = inspect.signature(init)

            @functools.wraps(init)
            def __init__(self, *args, **kw):
                bound = signature.bind(self, *args, **kw)
                bound.apply_defaults()
                # Outer constructors run first and keep the values they received; a
                # parent fills in what a subclass only passed on through *args/**kwargs.
                recorded = self.__dict__.setdefault("_cache_args", {})
                for key in type(self).cache_keys:
                    if key in bound.arguments and key not in recorded:
                        try:
                            recorded[key] = _canonical(bound.arguments[key])
                        except TypeError as error:
                            raise TypeError(f"{type(self).__name__}: argument {key!r}: {error}. "
                                            "Pass a plain value instead.") from None
                init(self, *args, **kw)

            cls.__init__ = __init__
        for problem in _cache_contract_problems(cls):
            warnings.warn(problem, stacklevel=2)

    @property
    def build_config(self) -> dict:
        """The values of :attr:`cache_keys` the dataset was constructed with.

        Data built with other values is never read in place of this, and each
        configuration's processed files and cached embeddings go to its own folder
        (see :attr:`processed_dir`). Empty for a dataset without ``cache_keys``,
        whose files sit directly in ``root_dir``.
        """
        return dict(self.__dict__.get("_cache_args", {}))

    @property
    def _config_json(self) -> str:
        """The class and :attr:`build_config`, as written to ``config.json``."""
        return json.dumps(
            {"class": type(self).__name__, "args": _canonical(self.build_config)},
            sort_keys=True, indent=2,
        )

    @property
    def config_id(self) -> Optional[str]:
        """The folder name of this configuration: a hash of :attr:`build_config` and
        the class, or None when :attr:`build_config` is empty."""
        if not self.build_config:
            return None
        return hashlib.sha1(self._config_json.encode()).hexdigest()[:10]

    @property
    def processed_dir(self) -> str:
        """Folder of the processed files: ``root_dir/<config_id>``, or ``root_dir``
        for a dataset without :attr:`build_config`. Raw files stay in ``root_dir``,
        shared by every configuration."""
        return os.path.join(self.root_dir, self.config_id) if self.config_id else self.root_dir

    def _make_dir(self, directory: str) -> None:
        """Create ``directory``; in a configuration folder, also write the
        configuration to ``config.json``, so the folder can be told apart by eye
        (and, in ``processed_dir``, marks the build finished), and list it in the
        ``catalogue.json`` of the folder above."""
        os.makedirs(directory, exist_ok=True)
        if self.config_id:
            path = os.path.join(directory, "config.json")
            if not os.path.exists(path):
                _write_atomically(path, self._config_json)
                _write_catalogue(os.path.dirname(directory))

    # Directory utilities ###########################################################

    # Loading pipeline: load() → load_raw() → build() → download()

    def maybe_download(self):
        if not files_exist(self.raw_paths):
            os.makedirs(self.root_dir, exist_ok=True)
            self.download()

    def maybe_build(self):
        # config.json is written once build() returns: a folder without it holds
        # an interrupted build, which is redone.
        finished = not self.config_id or os.path.exists(os.path.join(self.processed_dir, "config.json"))
        if not (finished and files_exist(self.processed_paths)):
            logger.info(f"Building {type(self).__name__} in {self.processed_dir}")
            os.makedirs(self.processed_dir, exist_ok=True)
            self.build()
            self._make_dir(self.processed_dir)

    def download(self) -> None:
        """Downloads dataset's files to the :obj:`self.root_dir` folder."""
        raise NotImplementedError

    def build(self) -> None:
        """Eventually build the dataset from raw data to :obj:`self.processed_dir`
        folder."""
        pass

    def load_raw(self, *args, **kwargs):
        """Loads raw dataset without any data preprocessing."""
        raise NotImplementedError

    def load(self, *args, **kwargs):
        """Loads raw dataset and preprocess data.
        Default to :obj:`load_raw`."""
        return self.load_raw(*args, **kwargs)

    # Embedding precomputation #############################################

    def precompute_embeddings(
        self,
        backbone,
        batch_size: int = 64,
        workers: int = 0,
        cache: bool = True,
        cache_dir: Optional[str] = None,
        force: bool = False,
    ) -> None:
        """Precompute backbone embeddings and swap them in as ``input_data``.

        Runs the (frozen) ``backbone`` over the whole dataset once. Afterwards
        ``input_data`` holds the ``(n_samples, backbone.out_features)``
        embeddings and ``embs_precomputed`` is True, so ``__getitem__`` serves
        embeddings.

        With ``cache=True`` (default) the embeddings are persisted under
        ``cache_dir`` (by default ``root_dir``) and reloaded on later calls;
        ``force=True`` recomputes anyway. The file name identifies the backbone
        and the rows it covers -- e.g. ``bkb_embs_resnet18_n4000_seed7.pt`` -- so
        the full dataset and each ``max_samples`` subset keep separate caches. A
        dataset with a :attr:`build_config` keeps them in its configuration folder
        ``<cache_dir>/<config_id>``, apart from those of other configurations. An
        unseeded subset redraws its rows every run, and is never cached.

        Parameters
        ----------
        backbone : Backbone
            Feature extractor, called on batches of inputs. Its ``filename``
            names the cache file: give a custom or retrained backbone its own.
        batch_size : int, default 64
            Batch size for the extraction pass.
        workers : int, default 0
            DataLoader workers for the extraction pass.
        cache : bool, default True
            Persist the embeddings to disk and reuse them across calls. Pass
            False to compute in memory only.
        cache_dir : str, optional
            Directory for the cache file. Defaults to the dataset's
            ``root_dir``; set it when the data lives on read-only/shared
            storage and the cache should go elsewhere (e.g. local scratch).
        force : bool, default False
            Recompute even if a cache file exists.
        """
        embs = None
        if cache and self.is_subset and self.subset_seed is None:
            warnings.warn(
                "Embeddings of an unseeded subset are not cached: its rows are "
                "redrawn every run. Pass `seed` to the datamodule to make the "
                "subset -- and its cache -- reproducible."
            )
            cache = False
        if cache:
            if cache_dir is None:
                cache_dir = self.root_dir
            if self.config_id:  # apart from the embeddings of other configurations
                cache_dir = os.path.join(cache_dir, self.config_id)
            self._make_dir(cache_dir)
            # Key the cache by the rows it holds, so no two sets share a file.
            stem, ext = os.path.splitext(backbone.filename)
            stem += f"_n{self.n_samples}"
            if self.is_subset:
                stem += f"_seed{self.subset_seed}"
            cache_path = os.path.join(cache_dir, stem + ext)
            if os.path.exists(cache_path) and not force:
                logger.info(f"Loading cached embeddings from {cache_path}")
                embs = torch.load(cache_path)
                if embs.shape[0] != self.n_samples:  # stale cache (e.g. written from a subset)
                    embs = None
        if embs is None:
            embs = self._compute_embeddings(backbone, batch_size, workers)
            if cache:
                logger.info(f"Saving embeddings to {cache_path}")
                torch.save(embs, cache_path)
        self.input_data = embs
        self.embs_precomputed = True

    def _compute_embeddings(self, backbone, batch_size: int, workers: int):
        """Run ``backbone`` over the whole dataset (original order) and return
        the stacked ``(n_samples, emb_dim)`` embeddings on CPU."""
        def collate_fn(batch):
            images = [sample['inputs']['x'] for sample in batch]
            if getattr(backbone, "source", None) != "huggingface" and isinstance(images[0], Tensor):
                return torch.stack(images)
            return images

        dataloader = DataLoader(
            self,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            collate_fn=collate_fn,
        )

        # Force eval so BatchNorm/Dropout stay deterministic (embeddings are
        # cached); restore the caller's mode afterwards.
        was_training = backbone.training
        backbone.eval()
        embeddings_list = []
        try:
            with torch.no_grad():
                for batch_data in tqdm(dataloader, desc="Extracting embeddings"):
                    embeddings_list.append(backbone(batch_data).cpu())
        finally:
            backbone.train(was_training)
        return torch.cat(embeddings_list, dim=0)

    def _subset_rows(self, indices) -> None:
        """Subset every row-aligned source and rebuild selected supervision."""
        row_indices = (
            indices.tolist()
            if hasattr(indices, "tolist")
            else list(indices)
        )
        n_samples = len(self)

        sources = []
        if self.native_concepts is not None:
            sources.append(("native", self.native_concepts))
        sources.extend(
            (f"generated:{name}", values)
            for name, values in self.generated_concepts.items()
        )
        for name, values in sources:
            if values.shape[0] != n_samples:
                raise RuntimeError(
                    f"Concept source {name!r} has {values.shape[0]} rows, "
                    f"but input_data has {n_samples}."
                )

        if isinstance(self.input_data, list):
            subset_input_data = [self.input_data[index] for index in row_indices]
        else:
            subset_input_data = self.input_data[row_indices]

        def subset_concepts(values: AnnotatedTensor) -> AnnotatedTensor:
            return AnnotatedTensor(
                values.tensor[row_indices],
                values.annotations,
                axis=values.axis,
            )

        subset_native = (
            subset_concepts(self.native_concepts)
            if self.native_concepts is not None
            else None
        )
        subset_generated = {
            name: subset_concepts(values)
            for name, values in self.generated_concepts.items()
        }

        self.input_data = subset_input_data
        self.native_concepts = subset_native
        self.generated_concepts = subset_generated
        self._resolve_ground_truth()
    
    def generate_concepts(
        self,
        concept_pipeline: ConceptGenerationPipeline,
        class_names: Optional[List[str]] = None,
        use_as_gt: bool = False,
        generated_gt_name: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, AnnotatedTensor]:
        """Generate concepts aligned one-to-one with and attach them to this dataset.

        Call :class:`ConceptGenerationPipeline` directly for split-specific
        tensors or annotation of multiple target datasets.

        Args:
            concept_pipeline: Pipeline that generates and annotates concepts.
            class_names: Optional task labels forwarded to the concept
                generator prompt. For example, an LLM generator can use
                ``["cat", "dog"]`` to discover properties that distinguish
                cats from dogs. Annotators do not use these labels.
            use_as_gt: Select generated concepts as the learner-facing
                ``dataset.concepts``. If ``True`` and the pipeline returns
                multiple named sources, ``generated_gt_name`` is required.
            generated_gt_name: Name of the generated source to use as
                ``dataset.concepts`` when ``use_as_gt=True``. A pipeline can
                return several sources, for example one output per annotator
                plus an aggregated output; this argument chooses exactly one.
                It must exactly match one key in the dictionary returned by
                the pipeline. Inspect ``generated.keys()`` to see the valid
                names (for example, ``"aggregated"`` or
                ``"train_aggregated"``). Omit it when there is only one
                generated source.
            **kwargs: Additional keyword arguments forwarded to
                ``concept_pipeline``.

        Returns:
            Generated annotated concept tensors keyed by pipeline output name.

        Example:
            This pipeline asks an LLM for properties that distinguish cats
            from dogs, then scores those properties with two CLIP annotators.
            It returns one source per annotator and a third, averaged source.

            .. code-block:: python

                generator = LLMConceptGenerator(
                    llm=llm_backend,
                    prompt=(
                        "List visual properties that distinguish {class_names}."
                    ),
                )
                pipeline = ConceptGenerationPipeline(
                    generators=generator,
                    annotators=[clip_annotator_a, clip_annotator_b],
                    aggregator=average_scores,
                )
                generated = dataset.generate_concepts(
                    concept_pipeline=pipeline,
                    class_names=["cat", "dog"],
                    use_as_gt=True,
                    generated_gt_name="aggregated",
                )
                print(generated.keys())
                # CLIPAnnotator, CLIPAnnotator_1, aggregated
                # dataset.concepts is now generated["aggregated"]
        """
        if not callable(concept_pipeline):
            raise TypeError("concept_pipeline must be callable.")

        generated_concepts = concept_pipeline(
            self,
            class_names=class_names,
            **kwargs,
        )
        self.set_generated_concepts(
            generated_concepts,
            use_as_gt=use_as_gt,
            generated_gt_name=generated_gt_name,
        )
        return generated_concepts

    def set_generated_concepts(
        self,
        concepts: Dict[str, AnnotatedTensor],
        use_as_gt: bool = False,
        generated_gt_name: Optional[str] = None,
    ) -> None:
        """Store generated concept values together with their metadata."""
        normalized = {}
        for name, values in concepts.items():
            if not isinstance(values, AnnotatedTensor):
                raise TypeError(
                    f"Generated concept source {name!r} must be an "
                    f"AnnotatedTensor, got {type(values).__name__}."
                )
            if values.dim() != 2:
                raise ValueError(
                    f"Generated concept source {name!r} must be "
                    f"2-dimensional, got shape {tuple(values.shape)}."
                )
            if values.shape[0] != len(self):
                raise ValueError(
                    f"Generated concept source {name!r} has "
                    f"{values.shape[0]} samples, but dataset has {len(self)}."
                )
            normalized[name] = (
                values
                if values.axis == -1
                else AnnotatedTensor(values.tensor, values.annotations, axis=-1)
            )

        selects_generated = bool(normalized) and (
            use_as_gt or self.native_concepts is None
        )
        if (
            selects_generated
            and generated_gt_name is None
            and len(normalized) > 1
        ):
            available = ", ".join(normalized)
            raise ValueError(
                "generated_gt_name must be specified when selecting from "
                f"multiple generated concept sources. Available sources: "
                f"{available}."
            )
        if (
            selects_generated
            and generated_gt_name is not None
            and generated_gt_name not in normalized
        ):
            available = ", ".join(normalized)
            raise ValueError(
                f"generated_gt_name={generated_gt_name!r} is not a generated "
                f"concept source. Available sources: {available}."
            )

        self.use_as_gt = use_as_gt
        self.generated_gt_name = generated_gt_name
        self.generated_concepts = normalized
        self._resolve_ground_truth()

    def _resolve_ground_truth(self) -> None:
        """Resolve the tensor and annotation used as training supervision."""
        if self.use_as_gt and self.generated_concepts:
            name = self._resolve_generated_gt_name()
            selected = self.generated_concepts[name]
            self._ground_truth_source = name
        elif self.native_concepts is not None:
            selected = self.native_concepts
            self._ground_truth_source = "native"
        elif self.generated_concepts:
            name = self._resolve_generated_gt_name()
            selected = self.generated_concepts[name]
            self._ground_truth_source = name
        else:
            selected = None
            self._ground_truth_source = None
        self.concepts = selected
        self._ground_truth_annotations = (
            selected.annotations if selected is not None else None
        )

    def _resolve_generated_gt_name(self) -> str:
        """Return the generated source selected for ground-truth supervision."""
        if not self.generated_concepts:
            raise ValueError("No generated concepts are available.")
        if self.generated_gt_name is None:
            if len(self.generated_concepts) > 1:
                available = ", ".join(self.generated_concepts)
                raise ValueError(
                    "generated_gt_name must be specified when selecting from "
                    "multiple generated concept sources. Available sources: "
                    f"{available}."
                )
            return next(iter(self.generated_concepts))
        if self.generated_gt_name not in self.generated_concepts:
            available = ", ".join(self.generated_concepts)
            raise ValueError(
                f"generated_gt_name={self.generated_gt_name!r} is not a "
                f"generated concept source. Available sources: {available}."
            )
        return self.generated_gt_name
    # Setters ##############################################################

    def _maybe_reduce_annotations(self,
                                annotations: Annotations,
                                concept_names_subset: Optional[List[str]] = None):
        """If ``concept_names_subset`` is provided, the annotations are reduced
        to include only the specified concepts.

        Args:
            annotations: Annotations object for all concepts.
            concept_names_subset: List of strings naming the subset of concepts to use.
                                    If :obj:`None`, will use all concepts.
        """
        self._all_concept_annotations = annotations
        if concept_names_subset is not None:
            self._annotations = annotations.subset(concept_names_subset)

    def _maybe_reorder_by_type(self, annotations: Annotations) -> Annotations:
        """Reorder ``annotations`` so same-type concepts sit contiguously
        (binary, then categorical, then continuous), categorical concepts
        further sorted by ascending cardinality. Ties keep their relative
        order. A no-op if already in this order.
        """
        sorted_labels = [
            label
            for labels in annotations.labels_by_type.values()
            for label in sorted(labels, key=lambda l: annotations.concept(l).cardinality)
        ]
        if sorted_labels == list(annotations.labels):
            return annotations
        return annotations.subset(sorted_labels)

    def set_graph(self, graph: pd.DataFrame):
        """Set the adjacency matrix of the causal graph between concepts 
        as a pandas DataFrame.
        
        If a concept subset was selected via ``concept_names_subset``,
        the graph is automatically subsetted to match the current concepts.

        Args:
            graph: A pandas DataFrame representing the adjacency matrix of the 
                   causal graph. Rows and columns should be named after the 
                   variables in the dataset.
        """
        if not isinstance(graph, pd.DataFrame):
            raise TypeError(f"Graph must be a pandas DataFrame, got {type(graph).__name__}.")
        if self._annotations is None:
            raise ValueError(
                "A native concept graph requires native concept annotations."
            )
        # Subset the native graph to match the selected native annotation axis.
        native_concept_names = list(self._annotations.labels)
        subgraph = graph.loc[native_concept_names, native_concept_names]
        self._graph = ConceptGraph(
            data=parse_tensor(subgraph, 'graph', self.precision),
            node_names=native_concept_names
        )
        
    def set_concepts(self, concepts: AnnotatedTensor):
        """Replace native values using the metadata established at construction.

        This does not define a new native schema; datasets constructed without
        native concepts must use generated-concept APIs to attach generated data.

        Args:
            concepts: Annotated native values of shape (n_samples, ..., n_concepts),
                with one column per concept and categorical values stored as
                class indices. Must contain all selected native labels; columns
                are selected/reordered by name. Plain values are accepted only
                by the constructor, which attaches their metadata first.

        Raises:
            TypeError: If concepts is not an AnnotatedTensor.
            ValueError: If the native schema is unavailable, the tensor layout
                is invalid, or required native labels are missing.
            RuntimeError: If the number of samples differs from the dataset.
        """
        self._validate_native_concepts(concepts)
        if self._annotations is None:
            raise ValueError(
                "Native concepts cannot be set without native concept annotations."
            )

        selected_labels = list(self._annotations.labels)
        missing = [label for label in selected_labels if label not in concepts.annotations.labels]
        if missing:
            raise ValueError(f"Native concepts are missing required labels: {missing}.")
        concepts = concepts[selected_labels]
        self.native_concepts = AnnotatedTensor(
            convert_precision(concepts.tensor, self.precision),
            self._annotations.to_concept_space(),
            axis=-1,
        )
        self._resolve_ground_truth()

    def add_exogenous(self,
                      name: str,
                      value: Union[np.ndarray, pd.DataFrame, Tensor],
                      convert_precision: bool = True):
        raise NotImplementedError("Exogenous variables are not supported for now.")

    def remove_exogenous(self, name: str):
        raise NotImplementedError("Exogenous variables are not supported for now.")

    def add_scaler(self, key: str, scaler):
        """Add a scaler for preprocessing a specific tensor.

        Args:
            key (str): The name of the tensor to scale ('input', 'concepts').
            scaler (Scaler): The fitted scaler to use.
        """
        if key not in ['input', 'concepts']:
            raise KeyError(f"{key} not in dataset. Valid keys: 'input', 'concepts'")
        self.scalers[key] = scaler

    # Utilities ###########################################################
