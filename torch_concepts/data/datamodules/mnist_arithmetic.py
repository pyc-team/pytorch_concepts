from typing import List, Optional, Sequence

import torch

from ..datasets.mnist import OPERATORS, MNISTArithmeticDataset

from ..base.datamodule import ConceptDataModule
from ..base.splitter import Splitter
from ..splitters import FixedIndicesSplitter
from ..utils import concat_datasets, resolve_size


class MNISTArithmeticDataModule(ConceptDataModule):
    """DataModule for :class:`MNISTArithmeticDataset`.

    The equations of MNIST's train digits and of its test digits are appended
    into one dataset, and the default split follows that boundary: validation is
    carved out of the train equations, and the test split holds the test ones,
    so no digit image is seen both in training and in testing.

    Parameters
    ----------
    root : str, optional
        Directory MNIST is downloaded to. Default: ``~/.cache/pyc/mnist`` (or ``$PYC_CACHE/mnist``).
    operators : sequence of str, optional
        The operators to use, among ``'+'``, ``'-'``, ``'x'`` and ``'/'``.
        Default: all four.
    seed : int, optional
        Random seed for the split. Default: 42
    splitter : Splitter, optional
        Splitting strategy. Defaults to a :class:`FixedIndicesSplitter` on
        MNIST's own train/test boundary.
    val_size : int or float, optional
        Validation set size, taken from the train equations. Default: 0.1
    test_size : int or float, optional
        Ignored by the default splitter, which uses MNIST's test split.
        Default: 0.2
    batch_size : int, optional
        Number of samples per batch. Default: 512
    concept_subset : list of str, optional
        Subset of concept names to use. Default: None
    label_descriptions : dict, optional
        ``{concept: description}`` map, kept on the dataset. Default: None
    workers : int, optional
        Number of data loading workers. Default: 0
    **kwargs
        Forwarded to :class:`ConceptDataModule` (e.g. ``max_samples``,
        ``scalers``, ``pin_memory``).

    Examples
    --------
    >>> from torch_concepts.data import MNISTArithmeticDataModule
    >>>
    >>> dm = MNISTArithmeticDataModule(batch_size=64, max_samples=2000)  # doctest: +SKIP
    >>> dm.setup()                                                       # doctest: +SKIP
    >>> train_loader = dm.train_dataloader()                             # doctest: +SKIP
    """

    def __init__(
        self,
        root: str = None,
        operators: Sequence[str] = OPERATORS,
        seed: int = 42,
        splitter: Optional[Splitter] = None,
        val_size: int | float = 0.1,
        test_size: int | float = 0.2,
        batch_size: int = 512,
        concept_subset: Optional[List[str]] = None,
        label_descriptions: Optional[dict] = None,
        workers: int = 0,
        **kwargs,
    ):
        train_part, test_part = (
            MNISTArithmeticDataset(root=root, train=train, operators=operators,
                                   concept_subset=concept_subset,
                                   label_descriptions=label_descriptions)
            for train in (True, False)
        )
        n_train = train_part.n_samples
        dataset = concat_datasets(train_part, test_part)

        if splitter is None:  # keep MNIST's own partition
            n_val = resolve_size(val_size, n_train)
            order = torch.randperm(
                n_train, generator=torch.Generator().manual_seed(seed)
            ).tolist()
            splitter = FixedIndicesSplitter(
                train_idxs=order[n_val:],
                val_idxs=order[:n_val],
                test_idxs=range(n_train, dataset.n_samples),
            )

        super().__init__(
            dataset=dataset,
            val_size=val_size,
            test_size=test_size,
            batch_size=batch_size,
            workers=workers,
            splitter=splitter,
            seed=seed,
            **kwargs,
        )
