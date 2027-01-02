"""Standard splitting and loading for UniRef50 + Swiss-Prot."""

from ..base.datamodule import ConceptDataModule
from ..datasets.uniref_swissprot import UniRefSwissProtDataset


class UniRefSwissProtDataModule(ConceptDataModule):
    """:class:`UniRefSwissProtDataset`, split into train, validation and test sets.

    Lobster split the data 0.9/0.05/0.05 with torch's ``random_split`` and seed
    ``0xDEADBEEF``; here the library's ``RandomSplitter`` uses the same
    proportions, so the samples of each split differ.

    Args:
        seed: Seed of the split. Default ``42``.
        val_size, test_size: Fractions or counts. Default ``0.05``.
        root, max_sequences, max_seq_length, concept_subset,
        one_hot_encoding, min_concept_count, normalize: Passed to
            :class:`UniRefSwissProtDataset`, which describes them.
        **kwargs: Passed to :class:`ConceptDataModule`, e.g. ``batch_size``,
            ``workers`` and ``scalers``.
    """

    def __init__(
        self, seed=42, val_size=0.05, test_size=0.05, root=None,
        max_sequences=None, max_seq_length=512, concept_subset=None,
        one_hot_encoding=True, min_concept_count=500, normalize=True,
        **kwargs,
    ):
        dataset = UniRefSwissProtDataset(
            root=root, max_sequences=max_sequences, max_seq_length=max_seq_length,
            concept_subset=concept_subset,
            one_hot_encoding=one_hot_encoding,
            min_concept_count=min_concept_count, normalize=normalize,
        )
        super().__init__(dataset=dataset, val_size=val_size, test_size=test_size, seed=seed, **kwargs)
