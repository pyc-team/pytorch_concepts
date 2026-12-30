"""Standard data splitting for train/validation/test splits.

This module provides StandardSplitter for dividing datasets into
standard train/val/test splits provided by the dataset authors.
"""

from typing import Union
import numpy as np
import pandas as pd
import logging
import os
logger = logging.getLogger(__name__)

from ..utils import resolve_size
from ..base.dataset import ConceptDataset
from ..base.splitter import Splitter

class NativeSplitter(Splitter):
    """Native splitting strategy for datasets.
    
    Divides a dataset into train, validation, and test splits based on
    native splits provided by the dataset authors (e.g. CelebA, CUB): the
    dataset's ``split_mapping`` processed file labels each row ``'train'``,
    ``'val'``/``'valid'``/``'validation'`` or ``'test'`` (any case). The split
    takes no sizes and involves no randomness.

    Example:
        >>> from torch_concepts.data import CelebADataset, ToyDataset
        >>> splitter = NativeSplitter()
        >>> splitter.fit(CelebADataset(root='./data/celeba'))  # doctest: +SKIP
        >>> splitter.train_len, splitter.val_len, splitter.test_len  # doctest: +SKIP
        (162770, 19867, 19962)

        A dataset without native splits is rejected:

        >>> splitter.fit(ToyDataset(dataset='xor', n_gen=10))
        Traceback (most recent call last):
            ...
        ValueError: Dataset does not provide native splits.
    """

    def __init__(
        self
    ):
        """Initialize the NativeSplitter. It takes no arguments: the split
        is the one shipped with the dataset."""
        super().__init__()

    def split(self, dataset: ConceptDataset) -> None:
        # The split is read from the dataset, so it is read again for each one: a
        # NativeSplitter shared between datamodules (as a default argument is)
        # must not hand them the first one's indices.
        return self.fit(dataset)

    def fit(self, dataset: ConceptDataset) -> None:
        """Split the dataset into train/val/test sets based on native splits.
        
        Args:
            dataset: The ConceptDataset to split.
            
        Raises:
            ValueError: If the dataset does not provide native splits.
        """

        # Load native splits from dataset if available
        mapping = [p for p in dataset.processed_paths if "split_mapping" in os.path.basename(p)]
        if mapping:
            split_series = pd.read_hdf(mapping[0], key="split_mapping")
            
            # Normalize split labels to handle variations like "valid", "validation", "val", etc.
            split_lower = split_series.str.lower()
            train_idxs = split_series[split_lower.str.startswith("train")].index.tolist()
            val_idxs = split_series[split_lower.str.startswith("val")].index.tolist()
            test_idxs = split_series[split_lower.str.startswith("test")].index.tolist()
            
            # Store indices
            self.set_indices(
                train=train_idxs,
                val=val_idxs,
                test=test_idxs
            )

            self._fitted = True

            logger.info(f"NativeSplitter uses predefined splits native to the dataset."
                        f"Train size: {self.train_len}, "
                        f"Val size: {self.val_len}, "
                        f"Test size: {self.test_len}")
        else:
            raise ValueError("Dataset does not provide native splits.")


    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"train_size={self.train_len}, "
            f"val_size={self.val_len}, "
            f"test_size={self.test_len})"
        )
