"""
Extended tests for torch_concepts.data.splitters to increase coverage.
"""
from functools import partial
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import numpy as np

from torch_concepts.data.base import DynamicConceptDataset
from torch_concepts.data.base.datamodule import ConceptDataModule
from torch_concepts.data.base.dataset import ConceptDataset
from torch_concepts.data.datasets.toy import ToyDataset
from torch_concepts.data.splitters import (
    InductiveSplitter, NativeSplitter, RandomSplitter, TransductiveSplitter,
)


class _LenDataset:
    """Minimal dataset stand-in exposing only ``__len__`` for the splitter."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n


def _assert_partition(splitter, n):
    """The three splits are lists of Python ints (what ``ConceptDataModule``
    accepts) that together hold every index of ``range(n)`` exactly once."""
    splits = [splitter.train_idxs, splitter.val_idxs, splitter.test_idxs]
    assert all(isinstance(s, list) and all(type(i) is int for i in s) for s in splits)
    assert sorted(i for s in splits for i in s) == list(range(n))


class TestRandomSplitterExtended:
    """Sizes, partition and errors of RandomSplitter."""

    @pytest.mark.parametrize("n, val_size, test_size, sizes", [
        (100, 0.1, 0.2, (70, 10, 20)),
        (100, 10, 20, (70, 10, 20)),   # absolute counts
        (100, 0, 0.2, (80, 0, 20)),
        (100, 0.2, 0.0, (80, 20, 0)),
        (10, 0.0, 1.0, (0, 0, 10)),    # everything to test
        (10, 3, 0.5, (2, 3, 5)),       # an int and a float
        (7, 0.5, 0.5, (1, 3, 3)),      # fractions round down; the rest is train
        (3, 1, 1, (1, 1, 1)),
        (1, 0.1, 0.2, (1, 0, 0)),      # tiny: the fractions round to nothing
        (0, 0.1, 0.2, (0, 0, 0)),      # empty
    ])
    def test_sizes_and_partition(self, n, val_size, test_size, sizes):
        splitter = RandomSplitter(val_size=val_size, test_size=test_size, seed=0)
        splitter.fit(_LenDataset(n))
        assert (splitter.train_len, splitter.val_len, splitter.test_len) == sizes
        _assert_partition(splitter, n)

    @pytest.mark.parametrize("val_size, test_size", [(0.6, 0.6), (6, 5), (11, 0), (0.7, 4)])
    def test_sizes_beyond_the_dataset_raise(self, val_size, test_size):
        with pytest.raises(ValueError, match="Split sizes sum to"):
            RandomSplitter(val_size=val_size, test_size=test_size).fit(_LenDataset(10))

    def test_on_a_concept_dataset(self, tmp_path):
        dataset = ToyDataset("xor", n_gen=100, seed=0, root=str(tmp_path))
        splitter = RandomSplitter(val_size=0.2, test_size=0.1, seed=0)
        splitter.fit(dataset)
        _assert_partition(splitter, 100)


class TestRandomSplitterSeed:
    """Tests for RandomSplitter's dedicated ``seed`` argument."""

    def test_seeded_split_is_reproducible(self):
        from torch_concepts.data.splitters.random import RandomSplitter

        s1 = RandomSplitter(val_size=0.2, test_size=0.1, seed=7)
        s1.fit(_LenDataset(100))
        s2 = RandomSplitter(val_size=0.2, test_size=0.1, seed=7)
        s2.fit(_LenDataset(100))

        assert s1.train_idxs == s2.train_idxs
        assert s1.val_idxs == s2.val_idxs
        assert s1.test_idxs == s2.test_idxs

    def test_seeded_split_independent_of_global_numpy_state(self):
        """A seeded split must not depend on whatever consumed numpy's
        global RNG beforehand (e.g. data generation)."""
        from torch_concepts.data.splitters.random import RandomSplitter

        np.random.seed(1)
        np.random.rand(123)  # perturb global state
        s1 = RandomSplitter(seed=7)
        s1.fit(_LenDataset(100))

        np.random.seed(2)
        np.random.rand(7)  # different global state
        s2 = RandomSplitter(seed=7)
        s2.fit(_LenDataset(100))

        assert s1.test_idxs == s2.test_idxs

    def test_different_seed_gives_different_split(self):
        from torch_concepts.data.splitters.random import RandomSplitter

        s1 = RandomSplitter(seed=7)
        s1.fit(_LenDataset(100))
        s2 = RandomSplitter(seed=8)
        s2.fit(_LenDataset(100))

        assert s1.test_idxs != s2.test_idxs

    def test_unseeded_split_ignores_global_numpy_and_is_nondeterministic(self):
        """Without a seed the split uses fresh entropy: it does NOT read the
        global numpy seed, and two unseeded splits differ."""
        from torch_concepts.data.splitters.random import RandomSplitter

        np.random.seed(42)
        s1 = RandomSplitter()
        s1.fit(_LenDataset(1000))
        np.random.seed(42)  # same global seed must NOT make the split repeat
        s2 = RandomSplitter()
        s2.fit(_LenDataset(1000))

        assert s1.seed is None
        assert s1.test_idxs != s2.test_idxs


# ---------------------------------------------------------------------------
# CustomSplitter
# ---------------------------------------------------------------------------
from torch_concepts.data.splitters.custom import CustomSplitter


def _head_split(dataset, frac=0.2, mask=None):
    """Reference split fn: the first ``frac`` of the (optionally masked) pool
    is the split, the remainder is train. Returns ``(train_idxs, split_idxs)``.
    """
    n = len(dataset)
    masked = {int(i) for i in (mask or [])}
    pool = [i for i in range(n) if i not in masked]
    cut = int(frac * len(pool))
    return pool[cut:], pool[:cut]


class TestCustomSplitter:
    """Tests for CustomSplitter."""

    def test_basic_sizes_and_coverage(self):
        s = CustomSplitter(
            val_split_fn=_head_split, val_kwargs={"frac": 0.1},
            test_split_fn=_head_split, test_kwargs={"frac": 0.2},
        )
        s.fit(_LenDataset(100))

        assert s.test_len == 20            # 20% of 100
        assert s.val_len == 8              # 10% of the remaining 80
        assert s.train_len == 72
        tr, va, te = set(s.train_idxs), set(s.val_idxs), set(s.test_idxs)
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        assert len(tr | va | te) == 100    # full coverage, no overlap

    def test_test_indices_masked_out_of_val(self):
        received = {}

        def val_fn(dataset, frac=0.1, mask=None):
            received["mask"] = mask
            return _head_split(dataset, frac=frac, mask=mask)

        s = CustomSplitter(
            val_split_fn=val_fn, val_kwargs={"frac": 0.1},
            test_split_fn=_head_split, test_kwargs={"frac": 0.2},
            mask_test_indices_in_val=True,
        )
        s.fit(_LenDataset(100))

        assert received["mask"] is not None
        assert set(received["mask"]) == set(s.test_idxs)
        assert set(s.val_idxs).isdisjoint(s.test_idxs)

    def test_mask_not_passed_when_masking_disabled(self):
        received = {"has_mask": None}

        def val_fn(dataset, frac=0.1, **kwargs):
            received["has_mask"] = "mask" in kwargs
            return _head_split(dataset, frac=frac)

        s = CustomSplitter(
            val_split_fn=val_fn, val_kwargs={"frac": 0.1},
            test_split_fn=_head_split, test_kwargs={"frac": 0.2},
            mask_test_indices_in_val=False,
        )
        s.fit(_LenDataset(100))

        assert received["has_mask"] is False

    def test_kwargs_are_forwarded(self):
        received = {}

        def test_fn(dataset, frac=0.2, extra=None):
            received["frac"] = frac
            received["extra"] = extra
            return _head_split(dataset, frac=frac)

        s = CustomSplitter(
            test_split_fn=test_fn, test_kwargs={"frac": 0.3, "extra": "hi"},
        )
        s.fit(_LenDataset(100))

        assert received == {"frac": 0.3, "extra": "hi"}
        assert s.test_len == 30

    def test_kwargs_are_copied_not_shared(self):
        vk = {"frac": 0.1}
        s = CustomSplitter(
            val_split_fn=_head_split, val_kwargs=vk,
            test_split_fn=_head_split, test_kwargs={"frac": 0.2},
        )
        vk["frac"] = 0.99  # mutate the original after construction
        s.fit(_LenDataset(100))

        assert s.val_kwargs["frac"] == 0.1  # splitter unaffected
        assert s.val_len == 8

    def test_val_split_fn_none_puts_rest_in_train(self):
        s = CustomSplitter(test_split_fn=_head_split, test_kwargs={"frac": 0.2})
        s.fit(_LenDataset(100))

        assert s.test_len == 20
        assert s.val_len == 0
        assert s.train_len == 80
        assert set(s.train_idxs).isdisjoint(s.test_idxs)
        assert len(set(s.train_idxs) | set(s.test_idxs)) == 100

    def test_test_split_fn_none_gives_empty_test(self):
        s = CustomSplitter(val_split_fn=_head_split, val_kwargs={"frac": 0.1})
        s.fit(_LenDataset(100))

        assert s.test_idxs == []
        assert s.test_len == 0
        assert s.val_len == 10
        assert s.train_len == 90

    def test_both_fns_none_all_train(self):
        s = CustomSplitter()
        s.fit(_LenDataset(100))

        assert s.train_len == 100
        assert s.val_len == 0
        assert s.test_idxs == []

    def test_policies_reflect_function_names(self):
        s = CustomSplitter(val_split_fn=_head_split, test_split_fn=_head_split)
        assert s.val_policy == "_head_split"
        assert s.test_policy == "_head_split"

        empty = CustomSplitter()
        assert empty.val_policy is None
        assert empty.test_policy is None

    @pytest.mark.parametrize("policy", ["val", "test"])
    @pytest.mark.parametrize("kind", ["partial", "instance", "partial_instance"])
    def test_callable_policy_names_and_repr(self, policy, kind):
        class HeadSplit:
            def __call__(self, dataset, frac=0.2, mask=None):
                return _head_split(dataset, frac=frac, mask=mask)

        if kind == "partial":
            split_fn = partial(_head_split, frac=0.2)
            expected_name = "_head_split"
        elif kind == "instance":
            split_fn = HeadSplit()
            expected_name = "HeadSplit"
        else:
            split_fn = partial(HeadSplit(), frac=0.2)
            expected_name = "HeadSplit"

        splitter = CustomSplitter(**{f"{policy}_split_fn": split_fn})
        assert getattr(splitter, f"{policy}_policy") == expected_name
        assert f"{policy}_policy={expected_name}" in repr(splitter)
        splitter.fit(_LenDataset(10))
        assert getattr(splitter, f"{policy}_idxs") == [0, 1]
        assert splitter.train_idxs == list(range(2, 10))
        assert f"{policy}_policy={expected_name}" in repr(splitter)

    def test_fit_sets_fitted_flag(self):
        s = CustomSplitter(test_split_fn=_head_split)
        assert s.fitted is False
        s.fit(_LenDataset(100))
        assert s.fitted is True

    def test_split_is_cached_after_fit(self):
        calls = []

        def test_fn(dataset, **kwargs):
            calls.append(1)
            return _head_split(dataset, frac=0.2)

        s = CustomSplitter(test_split_fn=test_fn)
        s.split(_LenDataset(100))
        s.split(_LenDataset(100))  # already fitted -> must not recompute

        assert len(calls) == 1

    def test_repr_contains_policies_and_sizes(self):
        s = CustomSplitter(
            val_split_fn=_head_split, val_kwargs={"frac": 0.1},
            test_split_fn=_head_split, test_kwargs={"frac": 0.2},
        )
        s.fit(_LenDataset(100))
        r = repr(s)
        assert "CustomSplitter" in r
        assert "_head_split" in r
        assert "train_size=72" in r

    def test_integration_with_concept_datamodule(self, tmp_path):
        from torch_concepts.data.datasets.toy import ToyDataset
        from torch_concepts.data.base.datamodule import ConceptDataModule

        ds = ToyDataset("xor", n_gen=100, seed=0, root=str(tmp_path))
        dm = ConceptDataModule(
            ds,
            splitter=CustomSplitter(
                val_split_fn=_head_split, val_kwargs={"frac": 0.1},
                test_split_fn=_head_split, test_kwargs={"frac": 0.2},
            ),
        )
        dm.setup()

        assert dm.splitter.fitted
        assert dm.splitter.test_len == 20
        total = dm.splitter.train_len + dm.splitter.val_len + dm.splitter.test_len
        assert total == 100
        # CustomSplitter exposes no ``seed`` attribute; the datamodule must not
        # have forced one onto it.
        assert not hasattr(dm.splitter, "seed")


# ---------------------------------------------------------------------------
# FixedIndicesSplitter
# ---------------------------------------------------------------------------
from torch_concepts.data.splitters.fixed import FixedIndicesSplitter


class TestFixedIndicesSplitter:
    """Tests for FixedIndicesSplitter."""

    def test_indices_stored_as_given(self):
        s = FixedIndicesSplitter(
            train_idxs=[0, 1, 2, 3], val_idxs=[4, 5], test_idxs=[6, 7, 8]
        )
        assert s.train_idxs == [0, 1, 2, 3]
        assert s.val_idxs == [4, 5]
        assert s.test_idxs == [6, 7, 8]

    def test_lengths(self):
        s = FixedIndicesSplitter(
            train_idxs=range(70), val_idxs=range(70, 90), test_idxs=range(90, 100)
        )
        assert s.train_len == 70
        assert s.val_len == 20
        assert s.test_len == 10

    def test_fitted_immediately_after_construction(self):
        s = FixedIndicesSplitter(train_idxs=[0, 1], test_idxs=[2])
        assert s.fitted is True

    def test_fit_is_noop(self):
        s = FixedIndicesSplitter(
            train_idxs=[0, 1, 2], val_idxs=[3], test_idxs=[4]
        )
        before = (list(s.train_idxs), list(s.val_idxs), list(s.test_idxs))
        result = s.fit(_LenDataset(5))
        after = (list(s.train_idxs), list(s.val_idxs), list(s.test_idxs))
        assert result is None
        assert before == after

    def test_split_returns_indices_without_recompute(self):
        s = FixedIndicesSplitter(
            train_idxs=[0, 1, 2], val_idxs=[3], test_idxs=[4]
        )
        # Already fitted -> split() returns the stored index dict, untouched.
        indices = s.split(_LenDataset(5))
        assert indices["train"] == [0, 1, 2]
        assert indices["val"] == [3]
        assert indices["test"] == [4]

    def test_accepts_range_and_ndarray(self):
        s = FixedIndicesSplitter(
            train_idxs=range(3), val_idxs=np.array([3, 4]), test_idxs=[5]
        )
        # Normalized to plain lists.
        assert s.train_idxs == [0, 1, 2]
        assert s.val_idxs == [3, 4]
        assert isinstance(s.train_idxs, list) and isinstance(s.val_idxs, list)

    def test_indices_are_copied_not_shared(self):
        train = [0, 1, 2]
        s = FixedIndicesSplitter(train_idxs=train, test_idxs=[3])
        train.append(99)  # mutate the original after construction
        assert s.train_idxs == [0, 1, 2]

    def test_no_args_leaves_indices_none(self):
        s = FixedIndicesSplitter()
        assert s.fitted is True
        assert s.train_idxs is None
        assert s.val_idxs is None
        assert s.test_idxs is None
        assert s.train_len is None

    def test_partial_indices(self):
        s = FixedIndicesSplitter(train_idxs=[0, 1, 2], test_idxs=[3, 4])
        assert s.train_len == 3
        assert s.test_len == 2
        assert s.val_idxs is None
        assert s.val_len is None

    def test_repr_contains_sizes(self):
        s = FixedIndicesSplitter(
            train_idxs=range(70), val_idxs=range(20), test_idxs=range(10)
        )
        r = repr(s)
        assert "FixedIndicesSplitter" in r
        assert "train_size=70" in r
        assert "test_size=10" in r

    def test_integration_with_concept_datamodule(self, tmp_path):
        from torch_concepts.data.datasets.toy import ToyDataset
        from torch_concepts.data.base.datamodule import ConceptDataModule

        ds = ToyDataset("xor", n_gen=100, seed=0, root=str(tmp_path))
        train_idxs = list(range(0, 70))
        val_idxs = list(range(70, 90))
        test_idxs = list(range(90, 100))
        dm = ConceptDataModule(
            ds,
            splitter=FixedIndicesSplitter(
                train_idxs=train_idxs, val_idxs=val_idxs, test_idxs=test_idxs
            ),
        )
        dm.setup()

        assert list(dm.splitter.train_idxs) == train_idxs
        assert list(dm.splitter.val_idxs) == val_idxs
        assert list(dm.splitter.test_idxs) == test_idxs
        # No ``seed`` attribute should be forced onto it by the datamodule.
        assert not hasattr(dm.splitter, "seed")

    @pytest.mark.parametrize("max_samples", [1, 15, 39])
    def test_max_samples_remaps_indices_onto_the_surviving_rows(self, tmp_path, max_samples):
        """Subsampling renumbers the rows: each split must keep exactly its own
        surviving rows, found by content, and nothing else."""
        ds = ToyDataset("xor", n_gen=40, seed=0, root=str(tmp_path))
        original = ds.input_data.clone()
        fixed = {"train": list(range(0, 20)), "val": list(range(20, 30)), "test": list(range(30, 40))}
        splitter = FixedIndicesSplitter(*fixed.values())
        dm = ConceptDataModule(ds, splitter=splitter, max_samples=max_samples, seed=0)
        dm.setup()

        # Original row of each surviving row (the toy inputs are distinct floats).
        source = [int((original == row).all(1).nonzero()) for row in dm.dataset.input_data]
        for split, old in fixed.items():
            kept = {source[i] for i in splitter.indices[split]}
            assert kept == set(old) & set(source), split
        _assert_partition(splitter, max_samples)


class TestNativeSplitter:
    """NativeSplitter reads the split the dataset authors shipped (CelebA, CUB)."""

    @staticmethod
    def _dataset(folder, labels):
        """Processed files with a ``split_mapping.h5`` among them, written as
        CelebA and CUB write theirs."""
        mapping = folder / "split_mapping.h5"
        pd.Series(labels).to_hdf(mapping, key="split_mapping")
        return SimpleNamespace(processed_paths=[str(folder / "inputs.pt"), str(mapping)])

    def test_reads_the_mapping_and_normalises_labels(self, tmp_path):
        labels = ["train", "Training", "valid", "test", "VALIDATION", "val", "Test", "train"]
        splitter = NativeSplitter()
        splitter.fit(self._dataset(tmp_path, labels))
        assert splitter.fitted
        assert (splitter.train_idxs, splitter.val_idxs, splitter.test_idxs) == (
            [0, 1, 7], [2, 4, 5], [3, 6])
        _assert_partition(splitter, len(labels))
        assert repr(splitter) == "NativeSplitter(train_size=3, val_size=3, test_size=2)"

    @pytest.mark.parametrize("make", [
        pytest.param(lambda tmp: ToyDataset("xor", n_gen=10, root=str(tmp)), id="toy"),
        pytest.param(lambda tmp: ConceptDataset(torch.randn(5, 2)), id="in-memory"),
        pytest.param(lambda tmp: ToyDataset("xor", n_gen=10, root=str(tmp / "split_mapping_runs")),
                     id="root-named-split_mapping"),
    ])
    def test_dataset_without_native_splits_raises(self, tmp_path, make):
        with pytest.raises(ValueError, match="does not provide native splits"):
            NativeSplitter().fit(make(tmp_path))


class TestTransductiveSplitter:
    """Tests for TransductiveSplitter."""

    @pytest.mark.parametrize("steps, window, stride, val_size, test_size", [
        (20, 4, 1, 4, 2),
        (40, 5, 2, 0.3, 0.2),
        (50, 3, 3, 0.1, 0.3),
        (25, 4, 1, 0, 3),     # no validation
        (40, 6, 4, 2, 0),     # no test
    ])
    def test_splits_are_ordered_in_time_and_share_no_step(self, steps, window, stride, val_size, test_size):
        dataset = DynamicConceptDataset(torch.randn(steps, 2, 1), window=window, stride=stride)
        splitter = TransductiveSplitter(val_size=val_size, test_size=test_size)
        splitter.fit(dataset)

        covered = [
            {t for t0 in dataset.start[splitter.indices[s]].tolist() for t in range(t0, t0 + window)}
            for s in ("train", "val", "test")
        ]
        assert [bool(c) for c in covered] == [True, bool(val_size), bool(test_size)]
        spans = [c for c in covered if c]
        assert all(max(a) < min(b) for a, b in zip(spans, spans[1:]))  # disjoint and in order
        assert len(set().union(*(splitter.indices[s] for s in ("train", "val", "test")))) == \
            splitter.train_len + splitter.val_len + splitter.test_len

    @pytest.mark.parametrize("flatten_series", [True, False])
    def test_splits_in_time_and_drops_the_windows_across_a_cut(self, flatten_series):
        from torch_concepts.data.base import DynamicConceptDataset
        from torch_concepts.data.splitters import TransductiveSplitter

        # 20 steps of 2 series, windows of 4 steps starting at 0, 2, ..., 16.
        dataset = DynamicConceptDataset(
            torch.randn(20, 2, 1), window=4, stride=2, flatten_series=flatten_series
        )
        splitter = TransductiveSplitter(val_size=2, test_size=2)
        splitter.fit(dataset)
        # Train holds steps 0-9, val 10-13 and test 14-19: the windows at 8 and 12 cross a cut.
        starts = [dataset.start[splitter.indices[s]].unique().tolist() for s in ("train", "val", "test")]
        assert starts == [[0, 2, 4, 6], [10], [14, 16]]
        if flatten_series:  # every series in every split
            assert all(len(dataset.series[splitter.indices[s]].unique()) == 2 for s in ("train", "val", "test"))

    @pytest.mark.parametrize("val_size, split", [(0, "train"), (1, "train and val")])
    def test_a_split_shorter_than_a_window_raises(self, val_size, split):
        from torch_concepts.data.base import DynamicConceptDataset
        from torch_concepts.data.splitters import TransductiveSplitter

        # Windows of 16 steps start at 0, 2 and 4: the splits before test span 2 or 4 steps.
        dataset = DynamicConceptDataset(torch.randn(20, 2, 1), window=16, stride=2)
        with pytest.raises(ValueError, match=f"fits in the {split} split"):
            TransductiveSplitter(val_size=val_size, test_size=1).fit(dataset)

    def test_precomputed_embeddings_keep_the_split(self):
        from torch_concepts.data.base import DynamicConceptDataset
        from torch_concepts.data.splitters import TransductiveSplitter

        dataset = DynamicConceptDataset(torch.randn(20, 2, 1), window=4, stride=2)
        dataset.input_data = torch.randn(len(dataset), 2)  # an embedding of size 2 per window
        splitter = TransductiveSplitter(val_size=2, test_size=2)
        splitter.fit(dataset)
        starts = [dataset.start[splitter.indices[s]].unique().tolist() for s in ("train", "val", "test")]
        assert starts == [[0, 2, 4, 6], [10], [14, 16]]

    def test_no_window_start_for_training_raises(self):
        from torch_concepts.data.base import DynamicConceptDataset
        from torch_concepts.data.splitters import TransductiveSplitter

        dataset = DynamicConceptDataset(torch.randn(20, 2, 1), window=4, stride=2)  # 9 starts
        with pytest.raises(ValueError, match="none is left for training"):
            TransductiveSplitter(val_size=4, test_size=5).fit(dataset)

    def test_a_size_that_rounds_to_no_start_raises(self):
        from torch_concepts.data.base import DynamicConceptDataset
        from torch_concepts.data.splitters import TransductiveSplitter

        dataset = DynamicConceptDataset(torch.randn(20, 3, 1))  # one sample per series: 1 start
        with pytest.raises(ValueError, match="val and test split gets none"):
            TransductiveSplitter().fit(dataset)


class TestInductiveSplitter:
    """Tests for InductiveSplitter."""

    def test_each_series_is_in_one_split_with_all_its_windows(self):
        from torch_concepts.data.base import DynamicConceptDataset
        from torch_concepts.data.splitters import InductiveSplitter

        dataset = DynamicConceptDataset(torch.randn(20, 8, 1), window=4, stride=2)
        dataset._subset_rows(torch.where(dataset.series >= 3)[0])  # series 3 to 7, 9 windows each
        splitter = InductiveSplitter(val_size=1, test_size=2, seed=0)
        splitter.fit(dataset)
        series = [dataset.series[splitter.indices[s]].unique() for s in ("train", "val", "test")]
        assert torch.cat(series).sort().values.tolist() == [3, 4, 5, 6, 7]
        assert [splitter.train_len, splitter.val_len, splitter.test_len] == [18, 9, 18]

    def test_all_the_series_in_each_sample_raises(self):
        from torch_concepts.data.base import DynamicConceptDataset
        from torch_concepts.data.splitters import InductiveSplitter

        dataset = DynamicConceptDataset(torch.randn(20, 2, 1), window=4, flatten_series=False)
        with pytest.raises(ValueError, match="flatten_series=True"):
            InductiveSplitter().fit(dataset)

    def test_a_size_that_rounds_to_no_series_raises(self):
        from torch_concepts.data.base import DynamicConceptDataset
        from torch_concepts.data.splitters import InductiveSplitter

        dataset = DynamicConceptDataset(torch.randn(20, 3, 1), window=4)  # 0.2 * 3 series -> 0
        with pytest.raises(ValueError, match="test split holds no series"):
            InductiveSplitter(val_size=1, test_size=0.2).fit(dataset)

    def test_seeded_split_is_reproducible_and_keeps_series_whole(self):
        dataset = DynamicConceptDataset(torch.randn(12, 10, 1), window=4, stride=2)  # 10 series
        splits = []
        for seed in (1, 1, 2):
            splitter = InductiveSplitter(val_size=0.2, test_size=0.3, seed=seed)
            splitter.fit(dataset)
            splits.append(splitter.indices)
        assert splits[0] == splits[1]
        assert splits[0] != splits[2]

        series = [set(dataset.series[splitter.indices[s]].tolist()) for s in ("train", "val", "test")]
        assert [len(s) for s in series] == [5, 2, 3]
        assert set().union(*series) == set(range(10))  # each series in one split...
        _assert_partition(splitter, len(dataset))      # ...with every one of its windows
