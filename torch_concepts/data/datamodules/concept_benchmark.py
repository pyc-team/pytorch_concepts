import logging
from typing import Mapping, Optional

from torch.utils.data import DataLoader

from ..datasets.concept_benchmark import RobotsDataset, SudokuDataset

from ..base.datamodule import ConceptDataModule
from ..base.splitter import Splitter
from ..splitters.native import NativeSplitter

logger = logging.getLogger(__name__)


class _ConceptBenchmarkDataModule(ConceptDataModule):
    """Training batches never exceed the training set.

    The training loader drops the last incomplete batch, so a batch larger than the
    training set (e.g. ``batch_size: 2048`` with Sudoku's 600 training boards) would
    leave no batch at all; the whole training set becomes one batch instead.
    """

    def train_dataloader(self, shuffle: bool = True, batch_size: Optional[int] = None) -> Optional[DataLoader]:
        size = batch_size or self.batch_size
        if self.train_len is not None and 0 < self.train_len < size:
            logger.warning(
                f"{type(self).__name__}: batch_size={size} exceeds the {self.train_len} training "
                f"samples; using batches of {self.train_len}."
            )
            size = self.train_len
        return super().train_dataloader(shuffle=shuffle, batch_size=size)


class RobotsDataModule(_ConceptBenchmarkDataModule):
    """DataModule for :class:`~torch_concepts.data.RobotsDataset`.

    Uses the dataset's saved train/val/test split (:class:`NativeSplitter`) by default.

    Args:
        name: One of the paper's datasets (``'robots-true-concepts'`` or
            ``'robots-human-concepts'``), or ``None`` to generate one.
        root: Directory of the cached datasets.
        generation_seed: Generation and split seed of a generated dataset.
        generator_kwargs: Options of ``concept_benchmark.robots.DatasetGenerator``.
        modality: ``'image'`` or ``'text'``.
        split: ``'paper'`` or a dict of split options (see :class:`RobotsDataset`).
        annotations: Concept noise, missingness and label noise options.
        ai_concepts: The paper's automated concept sets to attach.
        intervention_sources: The paper's interveners whose answers to attach.
        intervention_accuracy: Accuracy of the expert.
        intervention_seed: Seed of the expert's mistakes.
        concept_source: Generated source used for supervision (default: true concepts).
        splitter: Splitting strategy. Default: a new :class:`NativeSplitter`.
        batch_size: Batch size for dataloaders.
        concept_subset: Subset of concepts to use. If None, uses all concepts.
        label_descriptions: Dictionary mapping concept names to descriptions.
        workers: Number of workers for dataloaders.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        root: str = None,
        generation_seed: Optional[int] = None,
        generator_kwargs: Optional[dict] = None,
        modality: str = "image",
        split: str | Mapping = "paper",
        annotations: Optional[dict] = None,
        ai_concepts: Optional[list] = None,
        intervention_sources: Optional[list] = None,
        intervention_accuracy: float = 0.8,
        intervention_seed: int = 0,
        concept_source: Optional[str] = None,
        splitter: Optional[Splitter] = None,
        batch_size: int = 512,
        concept_subset: Optional[list] = None,
        label_descriptions: Optional[dict] = None,
        workers: int = 0,
        **kwargs,
    ):
        dataset = RobotsDataset(
            name=name,
            root=root,
            seed=generation_seed,
            generator_kwargs=generator_kwargs,
            modality=modality,
            split=split,
            annotations=annotations,
            ai_concepts=ai_concepts,
            intervention_sources=intervention_sources,
            intervention_accuracy=intervention_accuracy,
            intervention_seed=intervention_seed,
            concept_source=concept_source,
            concept_subset=concept_subset,
            label_descriptions=label_descriptions,
        )

        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            workers=workers,
            splitter=splitter if splitter is not None else NativeSplitter(),
            **kwargs,
        )


class SudokuDataModule(_ConceptBenchmarkDataModule):
    """DataModule for :class:`~torch_concepts.data.SudokuDataset`.

    Uses the dataset's saved train/val/test split (:class:`NativeSplitter`) by default.

    Args:
        name: ``'sudoku'`` (the paper's boards), or ``None`` to generate boards.
        root: Directory of the cached datasets.
        generation_seed: Generation and split seed of generated boards.
        generator_kwargs: Options of ``concept_benchmark.sudoku.DatasetGenerator``.
        modality: ``'image'`` or ``'tabular'``.
        split: ``'paper'`` or a dict of split options (see :class:`SudokuDataset`).
        annotations: Concept noise, missingness and label noise options.
        concept_source: Generated source used for supervision (default: true concepts).
        splitter: Splitting strategy. Default: a new :class:`NativeSplitter`.
        batch_size: Batch size for dataloaders.
        concept_subset: Subset of concepts to use. If None, uses all concepts.
        label_descriptions: Dictionary mapping concept names to descriptions.
        workers: Number of workers for dataloaders.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        root: str = None,
        generation_seed: Optional[int] = None,
        generator_kwargs: Optional[dict] = None,
        modality: str = "image",
        split: str | Mapping = "paper",
        annotations: Optional[dict] = None,
        concept_source: Optional[str] = None,
        splitter: Optional[Splitter] = None,
        batch_size: int = 64,
        concept_subset: Optional[list] = None,
        label_descriptions: Optional[dict] = None,
        workers: int = 0,
        **kwargs,
    ):
        dataset = SudokuDataset(
            name=name,
            root=root,
            seed=generation_seed,
            generator_kwargs=generator_kwargs,
            modality=modality,
            split=split,
            annotations=annotations,
            concept_source=concept_source,
            concept_subset=concept_subset,
            label_descriptions=label_descriptions,
        )

        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            workers=workers,
            splitter=splitter if splitter is not None else NativeSplitter(),
            **kwargs,
        )
