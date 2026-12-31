import os

from ..datasets.bnlearn import BnLearnDataset

from ..base.datamodule import ConceptDataModule


class BnLearnDataModule(ConceptDataModule):
    """DataModule for the Bayesian network datasets of
    :class:`~torch_concepts.data.BnLearnDataset`.

    Args:
        seed: Random seed for the train/val/test split.
        name: Name of the Bayesian network, e.g. ``'asia'``.
        root: Root directory to store/load the dataset.
        generation_seed: Random seed for data generation.
        val_size: Validation set size (fraction or absolute count).
        test_size: Test set size (fraction or absolute count).
        batch_size: Batch size for dataloaders.
        n_gen: Total number of samples to generate.
        autoencoder_kwargs: Configuration for autoencoder-based feature extraction.
        concept_subset: Subset of concepts to use. If None, uses all concepts.
        label_descriptions: Dictionary mapping concept names to descriptions.
        workers: Number of workers for dataloaders.
        **kwargs: Additional arguments of ConceptDataModule.
    """
    
    def __init__(
        self,
        seed: int,
        name: str, # name of the bnlearn DAG
        root: str = None,
        generation_seed: int = 42,
        val_size: int | float = 0.1,
        test_size: int | float = 0.2,
        batch_size: int = 512,
        n_gen: int = 10000,
        concept_subset: list | None = None,
        label_descriptions: dict | None = None,
        autoencoder_kwargs: dict | None = None,
        workers: int = 0,
        **kwargs
    ):
        dataset = BnLearnDataset(
            name=name,
            root=root,
            seed=generation_seed,
            n_gen=n_gen,
            concept_subset=concept_subset,
            label_descriptions=label_descriptions,
            autoencoder_kwargs=autoencoder_kwargs
        )
        
        super().__init__(
            dataset=dataset,
            val_size=val_size,
            test_size=test_size,
            batch_size=batch_size,
            workers=workers,
            seed=seed,
            **kwargs,
        )
