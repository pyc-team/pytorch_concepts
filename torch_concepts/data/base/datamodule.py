"""
Base LightningDataModule for concept-based datasets.

This module provides the :class:`ConceptDataModule` class, which handles
the complete data pipeline for concept-based learning tasks, including
data splitting, embedding precomputation, and DataLoader creation.

Example
-------
>>> from torch_concepts.data import CelebADataset
>>> from torch_concepts.data.base import ConceptDataModule
>>>
>>> dataset = CelebADataset(root='./data/celeba')  # doctest: +SKIP
>>> dm = ConceptDataModule(  # doctest: +SKIP
...     dataset=dataset,
...     val_size=0.1,
...     test_size=0.2,
...     batch_size=64
... )
>>> dm.setup('fit')  # doctest: +SKIP
>>> train_loader = dm.train_dataloader()  # doctest: +SKIP
"""

import logging
import warnings
from typing import Literal, Mapping, Optional
import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Subset

from .dataset import ConceptDataset
from ..generation.base.pipeline import ConceptGenerationPipeline

logger = logging.getLogger(__name__)

from ..splitters import (
    RandomSplitter, NativeSplitter, FixedIndicesSplitter, InductiveSplitter, TransductiveSplitter,
)
from .dynamic_dataset import DynamicConceptDataset

StageOptions = Literal['fit', 'validate', 'test', 'predict']


class ConceptDataModule(LightningDataModule):
    """PyTorch Lightning DataModule for concept-based datasets.

    Handles the data pipeline for concept-based learning:

    1. **Data splitting**: Train/validation/test splits using configurable splitters
    2. **Data scaling**: Optional normalization through configurable scalers
    3. **DataLoader creation**: One DataLoader per split

    To train on the embeddings of a frozen backbone, call
    :meth:`precompute_embeddings` with a :class:`~torch_concepts.Backbone` before
    ``setup()``. Embeddings are cached to disk and reloaded on subsequent runs.

    Parameters
    ----------
    dataset : ConceptDataset
        Complete dataset to be split and processed.
    val_size : float or int, optional
        Validation set size, as a fraction of the dataset (float) or a number of
        samples (int). Used only when ``splitter`` is None. Default is 0.1.
    test_size : float or int, optional
        Test set size, given in the same way. Default is 0.2. For a
        :class:`DynamicConceptDataset`, both sizes refer to series or, when
        splitting in time, to window starts.
    batch_size : int, optional
        Mini-batch size for DataLoaders. Default is 64.
    max_samples : int or None, optional
        If set, the dataset is reduced at construction to ``max_samples`` rows,
        drawn uniformly at random with ``seed``. The reduction is made in place,
        and a dataset can be reduced only once. The indices of a
        :class:`FixedIndicesSplitter` are remapped to the remaining rows. A
        :class:`NativeSplitter` cannot be combined with ``max_samples``.
        Default is None (use all samples).
    scalers : Mapping or None, optional
        Unfitted scalers for data normalization, keyed by ``'input'`` and/or
        ``'concepts'``. :meth:`setup` fits them on the **training split only**
        and stores them in ``dataset.scalers``. The data of the dataset is not
        modified. A ``'concepts'`` scaler applies to the *continuous* concepts
        only. If None, no scaling is applied. Default is None.
    splitter : object or None, optional
        Custom splitter for train/val/test splits. Must implement a
        ``split(dataset)`` method that sets ``train_idxs``, ``val_idxs``,
        and ``test_idxs`` attributes. If None, a RandomSplitter with the given
        ``val_size`` and ``test_size`` is used. For a
        :class:`DynamicConceptDataset`, the default is an InductiveSplitter,
        which splits by series, or a TransductiveSplitter, which splits in time,
        if the dataset has a single series or ``flatten_series=False``. In both
        cases, no step of a series belongs to two splits. Default is None.
    workers : int, optional
        Number of subprocesses for data loading. 0 means data will be
        loaded in the main process. Default is 0.
    pin_memory : bool, optional
        If True, the training DataLoader copies tensors into pinned memory
        before returning them. It has no effect on the other DataLoaders.
        Default is False.
    seed : int or None, optional
        Seed controlling the ``max_samples`` subsampling and the train/val/test
        **split**, passed to the splitter if this has no seed of its own. If None,
        both are non-deterministic.
        Default is None.

    Attributes
    ----------
    dataset : ConceptDataset
        The underlying concept dataset.
    trainset : Subset or None
        Training subset after setup().
    valset : Subset or None
        Validation subset after setup().
    testset : Subset or None
        Test subset after setup().
    scalers : dict
        The scalers given at construction, fitted in place by :meth:`setup`.
        Every batch then contains them under the key ``'scalers'`` (see
        :meth:`ConceptDataset.collate`). The learner uses them to scale the
        values and to report metrics in the original scale.
    splitter : object
        The splitter used for data splitting.

    Examples
    --------
    Basic usage with random splitting:

    >>> from torch_concepts.data import ToyDataset
    >>> dataset = ToyDataset(dataset='xor', n_gen=1000)
    >>> dm = ConceptDataModule(
    ...     dataset=dataset,
    ...     val_size=0.1,
    ...     test_size=0.2,
    ...     batch_size=32
    ... )
    >>> dm.setup('fit')
    >>> print(f"Train: {dm.train_len}, Val: {dm.val_len}, Test: {dm.test_len}")
    Train: 700, Val: 100, Test: 200

    Optional precomputation of backbone embeddings (before setup):

    >>> from torch_concepts import ImageBackbone
    >>> from torch_concepts.data import CelebADataset
    >>> image_dataset = CelebADataset(root='./data/celeba')  # doctest: +SKIP
    >>> dm = ConceptDataModule(dataset=image_dataset, batch_size=64)  # doctest: +SKIP
    >>> dm.precompute_embeddings(ImageBackbone('resnet50'))  # computes or loads cache  # doctest: +SKIP
    >>> dm.setup('fit')  # splitting only  # doctest: +SKIP

    See Also
    --------
    torch_concepts.ImageBackbone : Feature extraction wrapper class.
    ConceptDataset : Base dataset class for concept data.
    RandomSplitter : Default splitter for train/val/test splits.
    NativeSplitter : Splitter using dataset's native splits.
    """

    # TODO: add transorms (e.g. augmentations). Shipped with the batch 
    # and handled in the Learner or handled by collate_fn?

    def __init__(
        self,
        dataset: ConceptDataset,
        val_size: float = 0.1,
        test_size: float = 0.2,
        batch_size: int = 64,
        max_samples: Optional[int] = None,
        scalers: Optional[Mapping] = None,
        splitter: Optional[object] = None,
        workers: int = 0,
        pin_memory: bool = False,
        seed: Optional[int] = None
    ):
        super(ConceptDataModule, self).__init__()
        # Reduce the dataset to `max_samples` rows.
        # TODO: should this only affect Training or the whole dataset splits?
        if max_samples is not None:
            if isinstance(splitter, NativeSplitter):
                raise ValueError(
                    "'max_samples' is incompatible with NativeSplitter. Please pass "
                    "splitter=None (-> RandomSplitter) or a compatible splitter that "
                    "does not use explicit indices."
                )
            if dataset.is_subset:
                # Subsampling is in place: a second draw would be taken from the
                # rows kept by the first.
                raise ValueError(
                    "This dataset was already subsampled by another datamodule's "
                    "'max_samples': create the dataset again for each datamodule."
                )
            n = dataset.n_samples
            if max_samples < n:
                generator = torch.Generator().manual_seed(seed) if seed is not None else None
                idx = torch.randperm(n, generator=generator)[:max_samples]
                dataset._subset_rows(idx)
                # Used to name the embedding cache (see ``precompute_embeddings``).
                dataset.is_subset, dataset.subset_seed = True, seed
                if isinstance(splitter, FixedIndicesSplitter):
                    # Its indices refer to the original rows: keep those still
                    # present and map them to their new positions.
                    position = {old: new for new, old in enumerate(idx.tolist())}
                    splitter.set_indices(**{
                        split: [position[i] for i in (indices or []) if i in position]
                        for split, indices in (
                            ('train', splitter.train_idxs),
                            ('val', splitter.val_idxs),
                            ('test', splitter.test_idxs),
                        )
                    })
        self.dataset = dataset

        # data loaders
        self.batch_size = batch_size
        self.workers = workers
        self.pin_memory = pin_memory

        if scalers is not None:
            self.scalers = scalers
        else:
            self.scalers = {}

        # seed of the train/val/test split
        self.seed = seed

        # set splitter
        self.trainset = self.valset = self.testset = None
        if splitter is None and isinstance(dataset, DynamicConceptDataset):
            # Overlapping windows share steps: split by series, or in time.
            self.splitter = (
                InductiveSplitter(val_size=val_size, test_size=test_size, seed=seed)
                if dataset.series is not None and dataset.n_series > 1
                else TransductiveSplitter(val_size=val_size, test_size=test_size)
            )
        elif splitter is None:
            self.splitter = RandomSplitter(
                val_size=val_size,
                test_size=test_size,
                seed=seed
            )
        else:
            # Pass the seed to splitters that accept one and were built without it.
            if getattr(splitter, "seed", "__unset__") is None:
                splitter.seed = seed
            self.splitter = splitter

    def __len__(self) -> int:
        """Return the total number of samples in the dataset.

        Returns
        -------
        int
            Number of samples in the underlying dataset.
        """
        return self.n_samples
    
    def __getattr__(self, item):
        """Delegate attribute access to the underlying dataset.

        Parameters
        ----------
        item : str
            Attribute name to access.

        Returns
        -------
        object
            The attribute value from the dataset.

        Raises
        ------
        AttributeError
            If the attribute is not found in the datamodule or dataset.
        """
        ds = self.__dict__.get('dataset')
        if ds is not None and hasattr(ds, item):
            return getattr(ds, item)
        else:
            raise AttributeError(item)

    def __repr__(self):
        """Return string representation of the datamodule.

        Returns
        -------
        str
            Formatted string with split lengths, scalers, batch size, and dimensions.
        """
        scalers_str = ', '.join(self.scalers.keys())
        return (f"{self.__class__.__name__}(n_samples={self.n_samples}, "
                f"train_len={self.train_len}, val_len={self.val_len}, "
                f"test_len={self.test_len}, scalers=[{scalers_str}], "
                f"n_features={self.n_features}, n_concepts={self.n_concepts}, "
                f"batch_size={self.batch_size})")

    @property
    def trainset(self):
        """The training subset.

        Returns
        -------
        Subset or None
            Training data subset, or None if not yet set up.
        """
        return self._trainset

    @property
    def valset(self):
        """The validation subset.

        Returns
        -------
        Subset or None
            Validation data subset, or None if not yet set up.
        """
        return self._valset

    @property
    def testset(self):
        """The test subset.

        Returns
        -------
        Subset or None
            Test data subset, or None if not yet set up.
        """
        return self._testset
    
    @trainset.setter
    def trainset(self, value):
        """Set the training subset."""
        self._add_set('train', value)

    @valset.setter
    def valset(self, value):
        """Set the validation subset."""
        self._add_set('val', value)

    @testset.setter
    def testset(self, value):
        """Set the test subset."""
        self._add_set('test', value)

    @property
    def train_len(self):
        """Number of samples in the training set.

        Returns
        -------
        int or None
            Training set length, or None if not set up.
        """
        return len(self.trainset) if self.trainset is not None else None

    @property
    def val_len(self):
        """Number of samples in the validation set.

        Returns
        -------
        int or None
            Validation set length, or None if not set up.
        """
        return len(self.valset) if self.valset is not None else None

    @property
    def test_len(self):
        """Number of samples in the test set.

        Returns
        -------
        int or None
            Test set length, or None if not set up.
        """
        return len(self.testset) if self.testset is not None else None

    @property
    def n_samples(self) -> int:
        """Total number of samples in the dataset.

        Returns
        -------
        int
            Total number of samples.
        """
        return len(self.dataset)

    def _add_set(self, split_type, _set):
        """Add a dataset or indices as a specific split.

        Parameters
        ----------
        split_type : str
            One of 'train', 'val', 'test'.
        _set : Dataset, list, tuple, or None
            A Dataset instance, a sequence of indices, or None.

        Raises
        ------
        AssertionError
            If split_type is not 'train', 'val', or 'test'.
            If _set is not a valid type.
        """
        assert split_type in ['train', 'val', 'test']
        split_type = '_' + split_type
        name = split_type + 'set'
        
        # If _set is None or already a Dataset, set it directly
        if _set is None or isinstance(_set, Dataset):
            setattr(self, name, _set)
        else:
            # Otherwise, treat it as a sequence of indices
            indices = _set
            assert isinstance(indices, (list, tuple)), \
                f"type {type(indices)} of `{name}` is not a valid type. " \
                "It must be a dataset or a sequence of indices."
            
            # Create a Subset only if there are indices
            if len(indices) > 0:
                _set = Subset(self.dataset, indices)
            else:
                _set = None  # Empty split
            setattr(self, name, _set)

    def precompute_embeddings(self, backbone, cache: bool = True,
                              cache_dir: Optional[str] = None, force: bool = False) -> None:
        """Replace the inputs of the dataset by their embeddings under a backbone.

        Calls :meth:`ConceptDataset.precompute_embeddings` with the
        ``batch_size`` and ``workers`` of this datamodule. Call it *before*
        :meth:`setup`.

        Parameters
        ----------
        backbone : Backbone
            Feature extractor to run over the dataset.
        cache : bool, default True
            Whether to save the embeddings to disk and reuse them across calls.
        cache_dir : str, optional
            Directory for the cache file. Defaults to the dataset's ``root_dir``.
        force : bool, default False
            Recompute even if a cache file exists.
        """
        self.dataset.precompute_embeddings(
            backbone,
            batch_size=self.batch_size,
            workers=self.workers,
            cache=cache,
            cache_dir=cache_dir,
            force=force,
        )

    def generate_concepts(
        self,
        concept_pipeline: ConceptGenerationPipeline,
        **kwargs,
    ):
        """Generate concepts and attach them to the dataset.

        Calls :meth:`ConceptDataset.generate_concepts` with the given arguments.
        Call it *before* :meth:`setup`.
        """
        return self.dataset.generate_concepts(concept_pipeline, **kwargs)

    def setup(self, stage: StageOptions = None) -> None:
        """Split the dataset and fit the scalers on the training split.

        Called by PyTorch Lightning before each stage.

        Parameters
        ----------
        stage : {'fit', 'validate', 'test', 'predict'}, optional
            Name of the stage. It has no effect: every stage creates all splits
            and fits the scalers. Default is None.
        """
        # --------------------------------------
        # Split the dataset into train/val/test
        # --------------------------------------
        if self.splitter is not None:
            self.splitter.split(self.dataset)
            self.trainset = self.splitter.train_idxs
            self.valset = self.splitter.val_idxs
            self.testset = self.splitter.test_idxs

        # ----------------------------------
        # Fit scalers on training data only
        # ----------------------------------
        # Fitted at every stage, since `trainer.test` may receive a new datamodule.
        if self.scalers is not None:
            for key, scaler in self.scalers.items():
                # 'input' names the scaler slot, but the dataset stores it as `input_data`.
                attr_name = 'input_data' if key == 'input' else key
                if not hasattr(self.dataset, attr_name):
                    raise RuntimeError(f"setup(): Scaler {scaler} cannot find "
                                       f"attribute '{attr_name}' in dataset")

                # Get the training data for the specified key (e.g., 'concepts' or 'input')
                train_data = getattr(self.dataset, attr_name)
                if key == 'concepts' and train_data is None:
                    warnings.warn(
                        "A 'concepts' scaler was configured but the dataset has "
                        "no concept supervision; concept scaling is skipped."
                    )
                    continue
                if self.trainset is None:
                    raise ValueError(f"setup(): the '{key}' scaler is fitted on the train "
                                     "split, which is empty.")
                if isinstance(self.trainset, Subset):
                    train_data = train_data[self.trainset.indices]

                # A 'concepts' scaler applies to the *continuous* concepts only.
                if key == 'concepts':
                    continuous = train_data.continuous()
                    if continuous is None:
                        warnings.warn(
                            "A 'concepts' scaler was configured but the dataset has "
                            "no continuous concepts; concept scaling is skipped."
                        )
                        continue
                    train_data = continuous
                    # Concepts with leading axes (n, ..., k), such as time steps:
                    # one statistic per concept, over every step.
                    if train_data.dim() > 2:
                        train_data = train_data.tensor.flatten(0, -2)

                # Windows of time series (n, window, ..., F): one statistic per
                # channel, over every step and series, as for the concepts.
                if key == 'input' and isinstance(self.dataset, DynamicConceptDataset):
                    train_data = train_data.flatten(0, -2)

                # Fit the scaler on the training data and store it in the dataset
                scaler.fit(train_data)
                self.dataset.add_scaler(key, scaler)


    def get_dataloader(self,
                       split: Literal['train', 'val', 'test'] = None,
                       shuffle: bool = False,
                       batch_size: Optional[int] = None) -> Optional[DataLoader]:
        """Get the DataLoader for a specific split.

        Parameters
        ----------
        split : {'train', 'val', 'test'}, optional
            Which split to create a DataLoader for. If None, returns a
            DataLoader for the entire dataset. Default is None.
        shuffle : bool, optional
            Whether to shuffle the data. Typically True only for training.
            Default is False.
        batch_size : int, optional
            Mini-batch size. If None, uses ``self.batch_size``.
            Default is None.

        Returns
        -------
        DataLoader or None
            DataLoader for the requested split, or None if the split
            is not available (e.g., empty split).

        Raises
        ------
        ValueError
            If split is not one of 'train', 'val', 'test', or None.

        Notes
        -----
        The training DataLoader drops the last incomplete batch
        (``drop_last=True``). A training set smaller than ``batch_size``
        therefore yields no batches.
        """
        if split is None:
            dataset = self.dataset
        elif split in ['train', 'val', 'test']:
            dataset = getattr(self, f'{split}set')
        else:
            raise ValueError("Argument `split` must be one of "
                             "'train', 'val', 'test', or None.")
        if dataset is None:
            return None
        pin_memory = self.pin_memory if split == 'train' else None
        # Splits are ``Subset`` objects, so take ``collate`` from the dataset itself.
        collate_fn = getattr(self.dataset, 'collate', None)
        return DataLoader(dataset,
                          batch_size=batch_size or self.batch_size,
                          shuffle=shuffle,
                          drop_last=split == 'train',
                          num_workers=self.workers,
                          pin_memory=pin_memory,
                          collate_fn=collate_fn)

    def train_dataloader(self, shuffle: bool = True,
                        batch_size: Optional[int] = None) -> Optional[DataLoader]:
        """Get the training DataLoader.

        Parameters
        ----------
        shuffle : bool, optional
            Whether to shuffle the data. Default is True.
        batch_size : int, optional
            Mini-batch size. If None, uses ``self.batch_size``.

        Returns
        -------
        DataLoader or None
            Training DataLoader, or None if trainset is not available.
        """
        return self.get_dataloader('train', shuffle, batch_size)

    def val_dataloader(self, shuffle: bool = False,
                      batch_size: Optional[int] = None) -> Optional[DataLoader]:
        """Get the validation DataLoader.

        Parameters
        ----------
        shuffle : bool, optional
            Whether to shuffle the data. Default is False.
        batch_size : int, optional
            Mini-batch size. If None, uses ``self.batch_size``.

        Returns
        -------
        DataLoader or None
            Validation DataLoader, or None if valset is not available.
        """
        return self.get_dataloader('val', shuffle, batch_size)

    def test_dataloader(self, shuffle: bool = False,
                       batch_size: Optional[int] = None) -> Optional[DataLoader]:
        """Get the test DataLoader.

        Parameters
        ----------
        shuffle : bool, optional
            Whether to shuffle the data. Default is False.
        batch_size : int, optional
            Mini-batch size. If None, uses ``self.batch_size``.

        Returns
        -------
        DataLoader or None
            Test DataLoader, or None if testset is not available.
        """
        return self.get_dataloader('test', shuffle, batch_size)
