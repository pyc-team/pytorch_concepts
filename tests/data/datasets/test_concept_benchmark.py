"""
Tests for RobotsDataset and SudokuDataset (concept-benchmark generators).

Generation tests need ``pip install concept-benchmark``; tests that download the
paper's datasets from the Hugging Face Hub, or draw the full robot catalog, are marked
slow (``pytest -m slow``).
"""
import copy
import importlib
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

from torch_concepts.data import RobotsDataModule, RobotsDataset, SudokuDataModule, SudokuDataset
from torch_concepts.data.datasets.concept_benchmark import ROBOT_CONCEPTS, SUDOKU_CONCEPTS

SMALL_SUDOKU = {"n_boards": 40, "cell_px": 10}
ANNOTATIONS = {
    "concept_noise": {"p": 0.2},
    "missingness": {"p": 0.1, "mechanism": "mcar"},
    "label_noise": {"p": 0.1},
}


@pytest.fixture
def temp_dir():
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def needs_generator():
    pytest.importorskip("concept_benchmark")


def splits_of(dataset):
    return pd.read_hdf(dataset.processed_paths[3], "split_mapping")


class TestArguments:

    @pytest.mark.parametrize("kwargs, match", [
        ({"name": "robots"}, "unknown dataset"),
        ({"name": "robots-true-concepts", "seed": 3}, "fixed dataset"),
        ({"name": "robots-true-concepts", "split": {"test_size": 0.2}}, "fixed dataset"),
        ({"modality": "audio"}, "modality must be"),
        ({"generator_kwargs": {"epochs": 3}}, "do not change"),
        ({"generator_kwargs": {"seed": 3}}, "do not change"),
        ({"generator_kwargs": {"data_type": "text"}}, "do not change"),
        ({"split": {"folds": 5}}, "unknown split options"),
        ({"annotations": {"noise": {"p": 0.1}}}, "unknown annotation options"),
        ({"ai_concepts": ["human"]}, "unknown ai_concepts"),
        ({"intervention_sources": ["oracle"]}, "unknown intervention_sources"),
        ({"modality": "text", "ai_concepts": ["clip_words"]}, "image robots only"),
    ])
    def test_bad_options_are_rejected(self, temp_dir, kwargs, match):
        with pytest.raises(ValueError, match=match):
            RobotsDataset(root=temp_dir, **kwargs)

    def test_image_options_are_not_tabular_options(self, temp_dir):
        with pytest.raises(ValueError, match="do not change"):
            SudokuDataset(root=temp_dir, modality="tabular", generator_kwargs={"cell_px": 10})


ROBOT_VALUES = {
    "concept_preset": "foot_subtypes", "label_rule": "sparse", "rng_seed": 7,
    "renders_per_robot": 2, "image_size": "small", "color_mode": "grayscale",
    "expand_concepts": ["hand_shape"], "template_complexity": "low",
}
SUDOKU_VALUES = {
    "n_boards": 10, "valid_board_ratio": 0.3, "max_cell_swaps": 3, "block_size": 2,
    "blank_cell_ratio": 0.1, "symbol_cell_ratio": 0.1, "cell_px": 10, "cell_margin_px": 1,
    "gridline_px": 1, "block_border_px": 3, "font_size": 20, "font_style": "printed",
    "pencil_mark_ratio": 0.1, "pencil_mark_sizes": (3,), "printed_digit_ratio": 0.5,
    "render_options": {"starters_count": 10},
}
UNTESTED = {"label_formula", "concepts", "corpus_file"}  # no short non-default value
OPTION_CASES = [
    (cls.BENCHMARK, modality, option, values[option])
    for cls, values in ((RobotsDataset, ROBOT_VALUES), (SudokuDataset, SUDOKU_VALUES))
    for modality, options in cls.MODALITIES.items()
    for option in sorted(options - UNTESTED)
]


@pytest.mark.parametrize("benchmark, modality, option, value", OPTION_CASES)
def test_each_accepted_option_changes_the_data(needs_generator, benchmark, modality, option, value):
    """concept-benchmark's data fingerprint changes with every option generator_kwargs accepts."""
    generators = importlib.import_module(f"concept_benchmark.{benchmark}")
    seed = RobotsDataset.DEFAULT_SEED if benchmark == "robots" else SudokuDataset.DEFAULT_SEED

    def fingerprint(**kwargs):
        return generators.DatasetGenerator(seed=seed, data_type=modality, **kwargs).config.setup_fingerprint()

    assert fingerprint(**{option: value}) != fingerprint()


class TestGeneratedSudoku:

    @pytest.fixture
    def dataset(self, temp_dir, needs_generator):
        return SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU)

    def test_every_board_is_kept(self, dataset):
        assert dataset.n_samples == 40

    def test_concepts_then_task(self, dataset):
        assert dataset.concept_names == SUDOKU_CONCEPTS + ["valid"]

    def test_every_concept_is_binary(self, dataset):
        assert set(dataset.annotations.types) == {"binary"}

    def test_sample_is_an_rgb_image_in_unit_range(self, dataset):
        x = dataset[0]["inputs"]["x"]
        assert x.shape == (3, 94, 94) and 0.0 <= x.min() and x.max() <= 1.0

    def test_label_is_the_and_of_the_concepts(self, dataset):
        values = dataset.concepts.tensor
        assert torch.equal(values[:, :-1].min(dim=1).values, values[:, -1])

    def test_every_concept_points_to_the_task(self, dataset):
        graph = pd.read_hdf(dataset.processed_paths[4], "graph")
        assert graph["valid"].sum() == 27 and graph.values.sum() == 27

    def test_paper_split(self, dataset):
        assert splits_of(dataset).value_counts().to_dict() == {"train": 24, "val": 8, "test": 8}

    def test_same_parameters_load_from_cache(self, dataset, temp_dir, monkeypatch):
        def fail():
            raise AssertionError("build() ran although the dataset is cached")
        monkeypatch.setattr(SudokuDataset, "build", lambda self: fail())
        again = SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU)
        assert again.root == dataset.root
        assert torch.equal(again.concepts.tensor, dataset.concepts.tensor)

    def test_default_values_share_the_cache(self, dataset, temp_dir):
        explicit = SudokuDataset(root=temp_dir, seed=3, generator_kwargs={**SMALL_SUDOKU, "valid_board_ratio": 0.5})
        assert explicit.root == dataset.root

    def test_other_parameters_get_another_folder(self, dataset, temp_dir):
        assert SudokuDataset(root=temp_dir, seed=4, generator_kwargs=SMALL_SUDOKU).root != dataset.root

    def test_custom_split(self, temp_dir, needs_generator):
        dataset = SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU,
                                split={"test_size": 0.25, "val_size": 0.25, "stratify": "label"})
        assert splits_of(dataset).value_counts().to_dict() == {"train": 20, "val": 10, "test": 10}

    def test_concept_subset(self, dataset, temp_dir):
        subset = ["row_valid_1", "block_valid_9", "valid"]
        small = SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU, concept_subset=subset)
        assert small.concept_names == subset
        columns = [dataset.concept_names.index(name) for name in subset]
        assert torch.equal(small.concepts.tensor, dataset.concepts.tensor[:, columns])
        assert small[0]["concepts"]["c"].shape == (3,)

    def test_label_descriptions_are_kept(self, dataset, temp_dir):
        descriptions = {"valid": "the board follows every Sudoku rule"}
        described = SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU, label_descriptions=descriptions)
        assert described.label_descriptions == descriptions

    def test_datamodule_uses_the_saved_split(self, dataset, temp_dir):
        dm = SudokuDataModule(root=temp_dir, generation_seed=3, generator_kwargs=SMALL_SUDOKU, batch_size=4)
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        assert batch["inputs"]["x"].shape == (4, 3, 94, 94)
        assert (dm.splitter.train_len, dm.splitter.val_len, dm.splitter.test_len) == (24, 8, 8)

    def test_a_batch_larger_than_the_training_set_still_trains(self, dataset, temp_dir):
        dm = SudokuDataModule(root=temp_dir, generation_seed=3, generator_kwargs=SMALL_SUDOKU, batch_size=2048)
        dm.setup()
        assert len(dm.train_dataloader()) == 1

    def test_datamodules_do_not_share_a_splitter(self, dataset, temp_dir):
        a = SudokuDataModule(root=temp_dir, generation_seed=3, generator_kwargs=SMALL_SUDOKU)
        b = SudokuDataModule(root=temp_dir, generation_seed=3, generator_kwargs=SMALL_SUDOKU)
        assert a.splitter is not b.splitter


class TestAnnotations:

    @pytest.fixture
    def dataset(self, temp_dir, needs_generator):
        return SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU, annotations=ANNOTATIONS)

    def test_annotated_source_is_concept_benchmarks_own(self, dataset):
        data = copy.deepcopy(dataset.benchmark_data())
        data.sample_concept_noise(enable=True, rng=np.random.default_rng([3, 0]), p=0.2)
        data.sample_concept_missingness(enable=True, rng=np.random.default_rng([3, 1]), p=0.1, mechanism="mcar")
        data.sample_label_noise(enable=True, rng=np.random.default_rng([3, 2]), p=0.1)
        parts = (data.train, data.val, data.test)
        concepts = np.concatenate([np.asarray(p.C, dtype=np.float32) for p in parts])
        labels = np.concatenate([np.asarray(p.y, dtype=np.float32) for p in parts])
        mine = dataset.generated_concepts["annotated"].tensor.numpy()
        assert np.array_equal(mine[:, :-1], concepts, equal_nan=True)
        assert np.array_equal(mine[:, -1], labels)

    def test_missing_labels_are_nan(self, dataset):
        missing = torch.isnan(dataset.generated_concepts["annotated"].tensor[:, :-1]).float().mean()
        assert 0.05 < missing < 0.15

    def test_noise_and_missingness_are_independent(self, dataset):
        annotated = dataset.generated_concepts["annotated"].tensor[:, :-1]
        observed = ~torch.isnan(annotated)
        flipped = annotated[observed] != dataset.native_concepts.tensor[:, :-1][observed]
        assert 0.15 < flipped.float().mean() < 0.25

    def test_true_concepts_stay_the_default(self, dataset):
        assert torch.equal(dataset.concepts.tensor, dataset.native_concepts.tensor)

    def test_concept_source_selects_the_annotated_concepts(self, temp_dir, needs_generator):
        dataset = SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU,
                                annotations={"concept_noise": {"p": 0.3}}, concept_source="annotated")
        assert torch.equal(dataset.concepts.tensor, dataset.generated_concepts["annotated"].tensor)
        assert not torch.equal(dataset.concepts.tensor, dataset.native_concepts.tensor)

    def test_a_lost_benchmark_file_is_rebuilt_with_the_same_split(self, temp_dir, needs_generator):
        split = {"test_size": 0.25, "val_size": 0.25}
        dataset = SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU, split=split)
        expected = dataset.benchmark_data().test.C
        os.remove(os.path.join(dataset.root_dir, "benchmark.pt"))
        again = SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU, split=split)
        assert np.array_equal(again.benchmark_data().test.C, expected)

    def test_unknown_concept_source_is_rejected(self, temp_dir, needs_generator):
        with pytest.raises(ValueError, match="not a source"):
            SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU, concept_source="annotated")


class TestModalities:

    def test_tabular_sudoku(self, temp_dir, needs_generator):
        dataset = SudokuDataset(root=temp_dir, seed=3, generator_kwargs={"n_boards": 40}, modality="tabular")
        image = SudokuDataset(root=temp_dir, seed=3, generator_kwargs={"n_boards": 40})
        assert dataset[0]["inputs"]["x"].shape == (81,)
        assert torch.equal(dataset.concepts.tensor, image.concepts.tensor)

    def test_text_robots(self, temp_dir, needs_generator):
        split = {"test_size": 0.2, "val_size": 0.2, "groups": "row_index"}
        dataset = RobotsDataset(root=temp_dir, modality="text", split=split)
        assert isinstance(dataset[0]["inputs"]["x"], str)
        assert dataset.concept_names[-1] == "glorp"
        assert splits_of(dataset).value_counts().to_dict() == {"train": 4608, "val": 1536, "test": 1536}

    def test_text_robots_paper_split(self, temp_dir, needs_generator):
        counts = splits_of(RobotsDataset(root=temp_dir, modality="text")).value_counts()
        assert counts["test"] / counts.sum() == pytest.approx(0.15, abs=0.01)

    def test_text_robots_keep_the_preset_concepts(self, temp_dir, needs_generator):
        from concept_benchmark.config import TEXT_PRESET_EXCLUDED_CONCEPTS
        dataset = RobotsDataset(root=temp_dir, modality="text")
        assert not set(TEXT_PRESET_EXCLUDED_CONCEPTS["ground_truth"]) & set(dataset.concept_names)


class TestCustomSplitRobots:

    @pytest.mark.parametrize("preset", ["ground_truth", "foot_subtypes"])
    def test_custom_split_keeps_the_preset_concepts(self, temp_dir, needs_generator, preset):
        from concept_benchmark.robots import DatasetGenerator
        paper = DatasetGenerator(seed=1014, concept_preset=preset, render_images=False).generate_splits()
        dataset = RobotsDataset(root=temp_dir, generator_kwargs={"concept_preset": preset, "image_size": "small"},
                                split={"test_size": 0.2, "val_size": 0.2})
        assert dataset.concept_names == list(paper.concepts) + ["glorp"]


class TestPaperConceptNames:
    """The concept names hardcoded for the Hub datasets match the generator's."""

    def test_robot_presets(self):
        robots = pytest.importorskip("concept_benchmark.robots")
        for name, preset in (("robots-true-concepts", "ground_truth"), ("robots-human-concepts", "foot_subtypes")):
            data = robots.DatasetGenerator(seed=1014, concept_preset=preset, render_images=False).generate_splits()
            assert RobotsDataset.PREDEFINED[name] == list(data.train.concepts)
        assert RobotsDataset.PREDEFINED["robots-true-concepts"][:6] == ROBOT_CONCEPTS

    def test_sudoku(self):
        sudoku = pytest.importorskip("concept_benchmark.sudoku")
        data = sudoku.DatasetGenerator(seed=3, n_boards=10, data_type="tabular").generate()
        assert SudokuDataset.PREDEFINED["sudoku"] == list(data.concepts)


@pytest.mark.slow
class TestPaperDatasets:
    """Download the paper's datasets from the Hugging Face Hub."""

    def test_robots(self, temp_dir):
        dm = RobotsDataModule(name="robots-human-concepts", root=temp_dir, batch_size=8)
        dm.setup()
        assert (dm.splitter.train_len, dm.splitter.val_len, dm.splitter.test_len) == (3800, 3384, 10000)
        assert dm.dataset.concept_names[-1] == "glorp"
        assert dm.dataset[0]["inputs"]["x"].shape == (3, 32, 32)

    @pytest.mark.parametrize("name,preset", [
        ("robots-true-concepts", "ground_truth"),
        ("robots-human-concepts", "foot_subtypes"),
    ])
    def test_generated_robots_match_the_paper(self, temp_dir, needs_generator, name, preset):
        """The generator reproduces the Hub dataset: same images, concepts, labels and split."""
        hub = RobotsDataset(name=name, root=temp_dir)
        generated = RobotsDataset(root=temp_dir, generator_kwargs={"concept_preset": preset})
        assert generated.concept_names == hub.concept_names
        assert torch.equal(generated.concepts.tensor, hub.concepts.tensor)
        for index in range(0, hub.n_samples, 97):
            assert torch.equal(generated[index]["inputs"]["x"], hub[index]["inputs"]["x"]), index
        assert splits_of(hub).equals(splits_of(generated))

    def test_sudoku(self, temp_dir):
        dataset = SudokuDataset(name="sudoku", root=temp_dir)
        assert dataset.n_samples == 1000
        assert dataset[0]["inputs"]["x"].shape == (3, 454, 454)


@pytest.fixture(scope="module")
def robots_with_sources():
    pytest.importorskip("concept_benchmark")
    root = tempfile.mkdtemp()
    dataset = RobotsDataset(
        name="robots-human-concepts", root=root,
        ai_concepts=list(RobotsDataset.AI_CONCEPTS), intervention_sources=list(RobotsDataset.INTERVENERS),
        intervention_accuracy=0.7, intervention_seed=5,
    )
    yield dataset
    shutil.rmtree(root, ignore_errors=True)


def _per_split(dataset, load):
    data = dataset.benchmark_data()
    return np.concatenate([np.asarray(load(part)) for part in (data.train, data.val, data.test)])


@pytest.mark.slow
@pytest.mark.parametrize("source", RobotsDataset.AI_CONCEPTS)
def test_ai_concepts_are_concept_benchmarks_own(robots_with_sources, source):
    from concept_benchmark.robots import load_ai_concepts
    expected = _per_split(robots_with_sources, lambda part: load_ai_concepts(part, source)[0])
    assert np.array_equal(robots_with_sources.generated_concepts[source].tensor[:, :-1].numpy(), expected)


@pytest.mark.slow
@pytest.mark.parametrize("source", RobotsDataset.AI_CONCEPTS)
def test_ai_concept_scores_are_concept_benchmarks_own(robots_with_sources, source):
    from concept_benchmark.robots import load_ai_concept_scores
    expected = _per_split(robots_with_sources, lambda part: load_ai_concept_scores(part, source)[0])
    assert np.allclose(robots_with_sources.ai_concept_scores(source).tensor.numpy(), expected)


@pytest.mark.slow
@pytest.mark.parametrize("source", RobotsDataset.INTERVENERS)
def test_intervention_answers_are_concept_benchmarks_own(robots_with_sources, source):
    from concept_benchmark.robots import load_intervention_answers
    expected = _per_split(
        robots_with_sources, lambda part: load_intervention_answers(part, source, accuracy=0.7, seed=5)
    )
    answers = robots_with_sources.generated_concepts[f"intervention_{source}"].tensor[:, :-1].numpy()
    assert np.array_equal(answers, expected)
