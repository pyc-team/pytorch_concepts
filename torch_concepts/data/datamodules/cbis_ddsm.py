"""DataModule for the CBIS-DDSM dataset."""

from copy import copy
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch

from ...tensor import AnnotatedTensor
from ..base.datamodule import ConceptDataModule
from ..datasets.cbis_ddsm import CBISDDSMDataset
from ..splitters import FixedIndicesSplitter
from ..utils import resolve_size


class CBISDDSMDataModule(ConceptDataModule):
    """DataModule for CBIS-DDSM, with the official train/test split.

    The official training and test CSVs of the selected abnormality type are
    loaded. The validation set is drawn from the training CSV by patient, so that
    all samples of a patient are in the same split. Set ``val_size=0`` to train on
    the complete official training split.

    See :doc:`/guides/cbis_ddsm` for a description of the dataset.

    Args:
        root: Dataset directory, as for :class:`CBISDDSMDataset`.
        abnormality_type: ``"mass"`` or ``"calcification"``.
        image_type: ``"full"``, ``"cropped"``, or ``"mask"``.
        transform: Image transform shared by all splits. The images have
            different sizes, so batches of several images require a transform that
            resizes or pads them.
        concept_subset: Names of concepts or of annotation groups to keep.
        val_size: Fraction or number of training patients held out for
            validation. Defaults to 0.1.
        batch_size: Number of images per batch. Defaults to 32.
        workers: Number of data-loading processes. Defaults to 0.
        seed: Seed for the patient split and optional subsampling.
        **kwargs: Additional :class:`ConceptDataModule` arguments, including
            ``pin_memory``, ``max_samples``, ``scalers``, or a custom
            ``splitter``. A custom splitter replaces the official train/test
            split. ``max_samples`` subsamples across all splits.
    """

    def __init__(
        self,
        root: Optional[str] = None,
        abnormality_type: str = "mass",
        image_type: str = "cropped",
        transform: Optional[Callable] = None,
        concept_subset: Optional[list[str]] = None,
        val_size: int | float = 0.1,
        batch_size: int = 32,
        workers: int = 0,
        seed: Optional[int] = None,
        **kwargs,
    ):
        train, test = [CBISDDSMDataset(
            root=root, abnormality_type=abnormality_type, split=split,
            image_type=image_type, transform=transform,
            concept_subset=concept_subset,
        ) for split in ("train", "test")]

        # Concatenate the image paths, metadata and concepts of the two splits.
        dataset = copy(train)
        dataset.input_data = train.input_data + test.input_data
        dataset.metadata = pd.concat([train.metadata, test.metadata], ignore_index=True)
        dataset.set_concepts(AnnotatedTensor(
            torch.cat([train.native_concepts.tensor, test.native_concepts.tensor]),
            train.native_concepts.annotations, axis=1,
        ))

        splitter = kwargs.pop("splitter", None)
        if splitter is None:
            patient_ids = train.metadata["patient_id"].str.strip().to_numpy()
            patients = np.unique(patient_ids)
            np.random.default_rng(seed).shuffle(patients)
            n_val = resolve_size(val_size, len(patients))
            if n_val >= len(patients):
                raise ValueError("val_size must leave at least one training patient.")
            validation = np.isin(patient_ids, patients[:n_val])
            splitter = FixedIndicesSplitter(
                train_idxs=np.flatnonzero(~validation).tolist(),
                val_idxs=np.flatnonzero(validation).tolist(),
                test_idxs=range(len(train), len(dataset)),
            )

        super().__init__(
            dataset=dataset, splitter=splitter, batch_size=batch_size,
            workers=workers, seed=seed, **kwargs,
        )
