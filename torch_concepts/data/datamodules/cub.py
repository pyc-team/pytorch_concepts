from ..datasets.cub import CUBDataset

from ..base.datamodule import ConceptDataModule
from ..base.splitter import Splitter
from ..splitters.native import NativeSplitter


class CUBDataModule(ConceptDataModule):
    """DataModule for CUB-200-2011 (Caltech-UCSD Birds).

    Handles data loading, splitting, and batching for the CUB-200-2011 dataset
    with support for concept-based learning. The default splits are those of the
    pre-processed pickle files of Koh et al. The dataset is downloaded on first use
    (see :class:`~torch_concepts.data.CUBDataset`).

    Parameters
    ----------
    root : str, optional
        Root directory where the dataset is stored or will be downloaded.
        Default: ``None`` (``~/.cache/pyc/cub``, or ``$PYC_CACHE/cub``).
    image_size : int, optional
        Side length (px) to resize images to.  Default: 224.
    splitter : Splitter, optional
        Splitting strategy.  Default: ``NativeSplitter()`` (uses the
        train / val / test splits of the pickle files). Pass ``None`` for a
        ``RandomSplitter`` built from ``val_size``, ``test_size`` and ``seed``.
    batch_size : int, optional
        Number of samples per batch.  Default: 512.
    concept_subset : list of str, optional
        Subset of concept names to retain.  Default: ``None`` (all 113).
    label_descriptions : dict, optional
        Mapping from concept name to human-readable description.
    workers : int, optional
        Number of data-loading worker processes.  Default: 0.
    **kwargs
        Additional arguments of :class:`ConceptDataModule`, e.g. ``val_size``,
        ``test_size`` and ``seed``.

    Examples
    --------
    >>> from torch_concepts import ImageBackbone
    >>> from torch_concepts.data import CUBDataModule
    >>>
    >>> dm = CUBDataModule(root="./data/CUB200", batch_size=64)  # doctest: +SKIP
    >>> dm.precompute_embeddings(ImageBackbone("resnet50"))      # optional  # doctest: +SKIP
    >>> dm.setup()                                               # doctest: +SKIP
    >>> train_loader = dm.train_dataloader()                     # doctest: +SKIP

    See Also
    --------
    CUBDataset : The underlying dataset class.
    ConceptDataModule : Parent class with common datamodule functionality.
    """

    def __init__(
        self,
        root: str = None,
        image_size: int = 224,
        splitter: Splitter = NativeSplitter(),
        batch_size: int = 512,
        concept_subset: list | None = None,
        label_descriptions: dict | None = None,
        workers: int = 0,
        **kwargs,
    ):
        dataset = CUBDataset(
            root=root,
            image_size=image_size,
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
