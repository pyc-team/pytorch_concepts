from ..datasets.concept_benchmark import RobotsDataset, SudokuDataset

from ..base.datamodule import ConceptDataModule
from ..base.splitter import Splitter
from ..splitters.native import NativeSplitter


class RobotsDataModule(ConceptDataModule):
    """DataModule for :class:`~torch_concepts.data.RobotsDataset`.

    Uses the paper's train/val/test split (:class:`NativeSplitter`) by default.

    Args:
        name: One of the paper's datasets (``'robots-true-concepts'`` or
            ``'robots-human-concepts'``), or ``None`` to generate one.
        root: Directory of the cached datasets.
        generation_seed: Seed of the generated dataset (``name=None`` only).
        generator_kwargs: Keyword arguments of
            ``concept_benchmark.robots.DatasetGenerator`` (``name=None`` only).
        splitter: Splitting strategy. Default: the paper's split.
        batch_size: Batch size for dataloaders.
        concept_subset: Subset of concepts to use. If None, uses all concepts.
        label_descriptions: Dictionary mapping concept names to descriptions.
        workers: Number of workers for dataloaders.
    """

    def __init__(
        self,
        name: str | None = None,
        root: str = None,
        generation_seed: int | None = None,
        generator_kwargs: dict | None = None,
        splitter: Splitter = NativeSplitter(),
        batch_size: int = 512,
        concept_subset: list | None = None,
        label_descriptions: dict | None = None,
        workers: int = 0,
        **kwargs,
    ):
        dataset = RobotsDataset(
            name=name,
            root=root,
            seed=generation_seed,
            generator_kwargs=generator_kwargs,
            concept_subset=concept_subset,
            label_descriptions=label_descriptions,
        )

        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            workers=workers,
            splitter=splitter,
            **kwargs,
        )


class SudokuDataModule(ConceptDataModule):
    """DataModule for :class:`~torch_concepts.data.SudokuDataset`.

    Uses the paper's train/val/test split (:class:`NativeSplitter`) by default.

    Args:
        name: ``'sudoku'`` (the paper's boards), or ``None`` to generate boards.
        root: Directory of the cached datasets.
        generation_seed: Seed of the generated boards (``name=None`` only).
        generator_kwargs: Keyword arguments of
            ``concept_benchmark.sudoku.DatasetGenerator`` (``name=None`` only).
        splitter: Splitting strategy. Default: the paper's split.
        batch_size: Batch size for dataloaders.
        concept_subset: Subset of concepts to use. If None, uses all concepts.
        label_descriptions: Dictionary mapping concept names to descriptions.
        workers: Number of workers for dataloaders.
    """

    def __init__(
        self,
        name: str | None = None,
        root: str = None,
        generation_seed: int | None = None,
        generator_kwargs: dict | None = None,
        splitter: Splitter = NativeSplitter(),
        batch_size: int = 64,
        concept_subset: list | None = None,
        label_descriptions: dict | None = None,
        workers: int = 0,
        **kwargs,
    ):
        dataset = SudokuDataset(
            name=name,
            root=root,
            seed=generation_seed,
            generator_kwargs=generator_kwargs,
            concept_subset=concept_subset,
            label_descriptions=label_descriptions,
        )

        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            workers=workers,
            splitter=splitter,
            **kwargs,
        )
