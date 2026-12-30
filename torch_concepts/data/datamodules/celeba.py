from ..datasets.celeba import CelebADataset

from ..base.datamodule import ConceptDataModule
from ..base.splitter import Splitter
from ..splitters import NativeSplitter


class CelebADataModule(ConceptDataModule):
    """DataModule for CelebA dataset with concept-based learning support.

    Handles data loading, splitting, and batching for the CelebA (Large-scale 
    CelebFaces Attributes) dataset.

    Parameters
    ----------
    root : str, optional
        Root directory where the CelebA dataset is stored or will be downloaded.
        Default: None (``~/.cache/pyc/celeba``, or ``$PYC_CACHE/celeba``).
    splitter : Splitter, optional
        Splitting strategy for train/val/test partitioning. Default: NativeSplitter(),
        which uses CelebA's native split. Pass None for a RandomSplitter built from
        ``val_size``, ``test_size`` and ``seed`` (required with ``max_samples``).
    val_size : int or float, optional
        Validation set size, as a fraction of the dataset (float) or a number of
        samples (int). Used only with ``splitter=None``. Default: 0.1
    test_size : int or float, optional
        Test set size, given in the same way. Used only with ``splitter=None``.
        Default: 0.2
    batch_size : int, optional
        Number of samples per batch. Default: 512
    concept_subset : list of str, optional
        Subset of concept/attribute names to use. If None, uses all 40 CelebA
        attributes. Default: None
    label_descriptions : dict, optional
        Dictionary mapping attribute names to human-readable descriptions.
        Default: None
    image_size : int, optional
        Side length of the images after a centre crop. Default: None (keep the
        native 218x178)
    workers : int, optional
        Number of worker processes for data loading. Default: 0 (main process only)
    **kwargs
        Additional arguments of ConceptDataModule, e.g. ``seed``, the random seed
        of the split and of ``max_samples``.

    Attributes
    ----------
    dataset : CelebADataset
        The underlying CelebA dataset instance.
    trainset : Subset or None
        Training split, available after ``setup()``.
    valset : Subset or None
        Validation split, available after ``setup()``.
    testset : Subset or None
        Test split, available after ``setup()``.

    Examples
    --------
    Basic usage with default settings:

    >>> from torch_concepts import ImageBackbone
    >>> from torch_concepts.data import CelebADataModule
    >>>
    >>> dm = CelebADataModule(                               # doctest: +SKIP
    ...     seed=42,
    ...     root='./data/celeba',
    ...     batch_size=64
    ... )
    >>> dm.precompute_embeddings(ImageBackbone("resnet50"))  # optional  # doctest: +SKIP
    >>> dm.setup()                                           # doctest: +SKIP
    >>> train_loader = dm.train_dataloader()                 # doctest: +SKIP


    See Also
    --------
    CelebADataset : The underlying dataset class
    ConceptDataModule : Parent class with common datamodule functionality
    """
    
    def __init__(
        self,
        root: str = None, # root directory for dataset
        splitter: Splitter = NativeSplitter(),
        val_size: int | float = 0.1,
        test_size: int | float = 0.2,
        batch_size: int = 512,
        concept_subset: list | None = None,
        label_descriptions: dict | None = None,
        image_size: int | None = None,
        workers: int = 0,
        **kwargs
    ):
        dataset = CelebADataset(
            root=root,
            concept_subset=concept_subset,
            label_descriptions=label_descriptions,
            image_size=image_size,
        )

        super().__init__(
            dataset=dataset,
            val_size=val_size,
            test_size=test_size,
            batch_size=batch_size,
            workers=workers,
            splitter=splitter,
            **kwargs,
        )
