from typing import List, Mapping, Optional, Sequence, Union

import torch

from ..datasets.fashionmnist import ColorFashionMNISTDataset

from ..base.datamodule import ConceptDataModule
from ..base.splitter import Splitter
from ..splitters import FixedIndicesSplitter
from ..utils import concat_datasets, resolve_size


class ColorFashionMNISTDataModule(ConceptDataModule):
    """DataModule for :class:`ColorFashionMNISTDataset`, with optional distribution shift.

    FashionMNIST's train and test images are coloured separately and appended
    into one dataset, and the default split follows that boundary: validation is
    carved out of the train images, and the test split is exactly FashionMNIST's
    own (10k images). Pass ``coloring_test`` to colour the test images
    differently: that colouring then appears in the test split only.

    Parameters
    ----------
    root : str, optional
        Directory FashionMNIST is downloaded to. Default:
        ``~/.cache/pyc/fashionmnist`` (or ``$PYC_CACHE/fashionmnist``).
    colors : sequence of str, optional
        Colour names to tint with. Default: ``('red', 'green')``
    coloring : str or dict, optional
        ``'random'`` or a ``{colour: classes}`` map, applied to the train
        images. Default: ``'random'``
    coloring_test : str or dict, optional
        Colouring of the test images. Default: None, the same as ``coloring``.
    seed : int, optional
        Random seed for the colour assignment and the split. Default: 42
    splitter : Splitter, optional
        Splitting strategy. Defaults to a :class:`FixedIndicesSplitter` on
        FashionMNIST's own train/test boundary.
    val_size : int or float, optional
        Validation set size, taken from the train images. Default: 0.1
    test_size : int or float, optional
        Ignored by the default splitter. Default: 0.2
    batch_size : int, optional
        Number of samples per batch. Default: 512
    concept_subset : list of str, optional
        Subset of concept names to use. Default: None
    workers : int, optional
        Number of data loading workers. Default: 0
    **kwargs
        Forwarded to :class:`ConceptDataModule` (e.g. ``max_samples``,
        ``scalers``, ``pin_memory``).

    Examples
    --------
    Tops are red and the rest green while training, the other way round at
    test time: a model reading the colour instead of the shape fails the test.

    >>> from torch_concepts.data import ColorFashionMNISTDataModule
    >>> dm = ColorFashionMNISTDataModule(                      # doctest: +SKIP
    ...     coloring={'red': range(5), 'green': range(5, 10)},
    ...     coloring_test={'red': range(5, 10), 'green': range(5)},
    ... )
    """

    def __init__(
        self,
        root: str = None,
        colors: Sequence[str] = ('red', 'green'),
        coloring: Union[str, Mapping[str, Sequence[int]]] = 'random',
        coloring_test: Optional[Union[str, Mapping[str, Sequence[int]]]] = None,
        seed: int = 42,
        splitter: Optional[Splitter] = None,
        val_size: int | float = 0.1,
        test_size: int | float = 0.2,
        batch_size: int = 512,
        concept_subset: Optional[List[str]] = None,
        workers: int = 0,
        **kwargs,
    ):
        test_coloring = coloring if coloring_test is None else coloring_test
        train_part, test_part = (
            ColorFashionMNISTDataset(root=root, train=train, colors=colors, coloring=c,
                                     seed=s, concept_subset=concept_subset)
            for train, c, s in ((True, coloring, seed), (False, test_coloring, seed + 1))
        )
        n_train = train_part.n_samples
        dataset = concat_datasets(train_part, test_part)

        if splitter is None:  # keep FashionMNIST's own partition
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
