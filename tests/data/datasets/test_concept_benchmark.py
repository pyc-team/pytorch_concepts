"""
Tests for RobotsDataset and SudokuDataset (concept-benchmark generators).

Generation tests need ``pip install concept-benchmark``; tests that download the
paper's datasets from the Hugging Face Hub are marked slow (``pytest -m slow``).
"""
import shutil
import tempfile

import pandas as pd
import pytest
import torch

from torch_concepts.data import RobotsDataModule, RobotsDataset, SudokuDataModule, SudokuDataset
from torch_concepts.data.datasets.concept_benchmark import ROBOT_CONCEPTS, SUDOKU_CONCEPTS

SMALL_SUDOKU = {"n_boards": 20, "cell_px": 10}


@pytest.fixture
def temp_dir():
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


class TestArguments:

    def test_unknown_name_is_rejected(self, temp_dir):
        with pytest.raises(ValueError, match="unknown dataset"):
            RobotsDataset(name="robots", root=temp_dir)

    def test_paper_dataset_takes_no_generator_kwargs(self, temp_dir):
        with pytest.raises(ValueError, match="fixed dataset"):
            SudokuDataset(name="sudoku", root=temp_dir, generator_kwargs={"cell_px": 10})


class TestGeneratedSudoku:

    @pytest.fixture
    def dataset(self, temp_dir):
        pytest.importorskip("concept_benchmark")
        return SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU)

    def test_shapes_and_annotations(self, dataset):
        assert dataset.n_samples == 20
        assert dataset.concept_names == SUDOKU_CONCEPTS + ["valid"]
        assert set(dataset.annotations.types) == {"binary"}
        sample = dataset[0]
        assert sample["inputs"]["x"].shape == (3, 94, 94)
        assert sample["concepts"]["c"].shape == (28,)
        assert 0.0 <= sample["inputs"]["x"].min() and sample["inputs"]["x"].max() <= 1.0

    def test_label_is_the_and_of_the_concepts(self, dataset):
        values = dataset.concepts.tensor
        assert torch.equal(values[:, :-1].min(dim=1).values, values[:, -1])

    def test_every_concept_points_to_the_task(self, dataset):
        assert dataset.graph is not None
        graph = pd.read_hdf(dataset.processed_paths[4], "graph")
        assert graph["valid"].sum() == 27 and graph.values.sum() == 27

    def test_paper_split(self, dataset):
        splits = pd.read_hdf(dataset.processed_paths[3], "split_mapping")
        assert splits.value_counts().to_dict() == {"train": 12, "val": 4, "test": 4}

    def test_same_parameters_load_from_cache(self, dataset, temp_dir, monkeypatch):
        def fail():
            raise AssertionError("build() ran although the dataset is cached")
        monkeypatch.setattr(SudokuDataset, "build", lambda self: fail())
        again = SudokuDataset(root=temp_dir, seed=3, generator_kwargs=SMALL_SUDOKU)
        assert again.root == dataset.root
        assert torch.equal(again.concepts.tensor, dataset.concepts.tensor)

    def test_other_parameters_get_another_folder(self, dataset, temp_dir):
        other = SudokuDataset(root=temp_dir, seed=4, generator_kwargs=SMALL_SUDOKU)
        assert other.root != dataset.root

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

    def test_datamodule_uses_the_paper_split(self, dataset, temp_dir):
        dm = SudokuDataModule(root=temp_dir, generation_seed=3, generator_kwargs=SMALL_SUDOKU, batch_size=4)
        dm.setup()
        batch = next(iter(dm.train_dataloader()))
        assert batch["inputs"]["x"].shape == (4, 3, 94, 94)
        assert (dm.splitter.train_len, dm.splitter.val_len, dm.splitter.test_len) == (12, 4, 4)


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
    def test_generated_robots_match_the_paper(self, temp_dir, name, preset):
        """The generator reproduces the Hub dataset: same images, concepts, labels and split."""
        pytest.importorskip("concept_benchmark")
        hub = RobotsDataset(name=name, root=temp_dir)
        generated = RobotsDataset(root=temp_dir, generator_kwargs={"concept_preset": preset})
        assert generated.concept_names == hub.concept_names
        assert torch.equal(generated.concepts.tensor, hub.concepts.tensor)
        for index in range(0, hub.n_samples, 97):
            assert torch.equal(generated[index]["inputs"]["x"], hub[index]["inputs"]["x"]), index
        splits = [pd.read_hdf(d.processed_paths[3], "split_mapping") for d in (hub, generated)]
        assert splits[0].equals(splits[1])

    def test_sudoku(self, temp_dir):
        dataset = SudokuDataset(name="sudoku", root=temp_dir)
        assert dataset.n_samples == 1000
        assert dataset[0]["inputs"]["x"].shape == (3, 454, 454)
