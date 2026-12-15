"""How datasets and datamodules consume generated concepts: storage next to the
native ones, which source becomes ``concepts['c']``, row alignment through
``max_samples`` subsets, splits and batches, and failure atomicity.

``XAnnotator`` scores sample i, concept j as ``x_i[0] + 10 j``, so every
generated value says which row it belongs to.
"""
import pytest
import torch

from torch_concepts import Annotations
from torch_concepts.data import ToyDataset
from torch_concepts.data.base.datamodule import ConceptDataModule
from torch_concepts.data.base.dataset import ConceptDataset
from torch_concepts.data.generation import Annotator, ConceptGenerationPipeline, Generator
from torch_concepts.data.generation.annotators import RandomAnnotator
from torch_concepts.data.generation.generators import FixedConceptGenerator
from torch_concepts.tensor import AnnotatedTensor

NATIVE = ["C1", "C2", "xor"]


class XAnnotator(Annotator):
    def __init__(self, name=None):
        self.name = name

    def annotate(self, dataset, concepts, **kwargs):
        x = torch.stack([dataset[i]["inputs"]["x"][0] for i in range(len(dataset))])
        return AnnotatedTensor(x[:, None] + 10 * torch.arange(concepts.size), concepts, axis=-1)


class IndicesRecorder(Generator):
    def __init__(self):
        self.indices = []

    def generate(self, dataset=None, class_names=None, indices=None, **kwargs):
        self.indices.append(indices)
        return Annotations(labels=["left", "colour"], states=[["0"], ["r", "g"]])


def expected(x, width):
    return x[:, :1] + 10 * torch.arange(width)


def pipeline(*annotators, aggregator=None):
    generator = FixedConceptGenerator(labels=["left", "right"], cardinalities=[1, 1])
    return ConceptGenerationPipeline(generator, list(annotators) or XAnnotator(), aggregator=aggregator)


@pytest.fixture
def toy(tmp_path):
    return ToyDataset("xor", root=str(tmp_path), n_gen=50, seed=0)


# --------------------------------------------- alignment through subsets


def test_generating_before_or_after_max_samples_gives_the_same_aligned_rows(tmp_path):
    early = ToyDataset("xor", root=str(tmp_path), n_gen=50, seed=0)
    early.generate_concepts(pipeline(), use_as_gt=True)
    ConceptDataModule(early, max_samples=20, seed=0)

    late = ToyDataset("xor", root=str(tmp_path), n_gen=50, seed=0)
    ConceptDataModule(late, max_samples=20, seed=0).generate_concepts(pipeline(), use_as_gt=True)

    for dataset in (early, late):
        generated = dataset.generated_concepts["XAnnotator"]
        assert generated.shape == (20, 2)
        torch.testing.assert_close(generated.tensor, expected(dataset.input_data, 2))
        assert dataset.concepts is generated and dataset.native_concepts.shape == (20, 3)
    torch.testing.assert_close(early.generated_concepts["XAnnotator"].tensor,
                               late.generated_concepts["XAnnotator"].tensor)


def test_batches_carry_generated_values_of_their_own_rows(toy):
    datamodule = ConceptDataModule(toy, batch_size=8, seed=0)
    datamodule.setup("fit")
    generator = IndicesRecorder()
    datamodule.generate_concepts(
        ConceptGenerationPipeline(generator, XAnnotator()),
        generation_indices=datamodule.trainset.indices,
        use_as_gt=True,
    )
    assert generator.indices == [datamodule.trainset.indices]
    assert toy.generated_concepts["XAnnotator"].shape == (50, 3)  # every row, not just train
    for batch in datamodule.train_dataloader():
        x, c = batch["inputs"]["x"], batch["concepts"]["c"]
        torch.testing.assert_close(c.tensor, expected(x, 3))
        assert c.annotations.labels == ["left", "colour"] and c.annotations.cardinalities[1] == 2
        torch.testing.assert_close(batch["concepts"]["generated"]["XAnnotator"].tensor, c.tensor)
        assert batch["concepts"]["native"].annotations.labels == NATIVE
    assert datamodule.annotations.labels == ["left", "colour"]


def test_seeded_generation_and_subsampling_reproduce_the_same_supervision(tmp_path):
    def run(annotator_seed):
        dataset = ToyDataset("xor", root=str(tmp_path), n_gen=50, seed=0)
        datamodule = ConceptDataModule(dataset, max_samples=30, batch_size=8, seed=1)
        datamodule.generate_concepts(pipeline(RandomAnnotator(seed=annotator_seed)), use_as_gt=True)
        datamodule.setup("fit")
        return next(iter(datamodule.train_dataloader(shuffle=False)))["concepts"]["c"].tensor

    torch.testing.assert_close(run(0), run(0))
    assert not torch.equal(run(0), run(1))


# ------------------------------------------------ which source is selected


@pytest.mark.parametrize("use_as_gt, gt_name, selected", [
    (False, None, "native"),
    (False, "XAnnotator_1", "native"),
    (True, "XAnnotator_1", "XAnnotator_1"),
    (True, "aggregated", "aggregated"),
])
def test_native_supervision_stays_unless_a_generated_source_is_chosen(toy, use_as_gt, gt_name, selected):
    halve = lambda outputs: outputs["XAnnotator"] * 0.5  # noqa: E731
    outputs = toy.generate_concepts(pipeline(XAnnotator(), XAnnotator(), aggregator=halve),
                                    use_as_gt=use_as_gt, generated_gt_name=gt_name)
    assert list(toy.generated_concepts) == ["XAnnotator", "XAnnotator_1", "aggregated"]
    source = toy.native_concepts if selected == "native" else outputs[selected]
    assert toy.concepts is source and toy[7]["concepts"]["c"].equal(source.tensor[7])
    assert toy.annotations.labels == (NATIVE if selected == "native" else ["left", "right"])


def test_without_native_concepts_a_single_generated_source_is_selected():
    dataset = ConceptDataset(torch.rand(10, 2))
    assert dataset.concepts is None
    dataset.generate_concepts(pipeline())
    assert dataset.concepts is dataset.generated_concepts["XAnnotator"]
    batch = dataset.collate([dataset[i] for i in range(4)])
    assert batch["concepts"]["native"] is None
    torch.testing.assert_close(batch["concepts"]["c"].tensor, expected(dataset.input_data[:4], 2))


@pytest.mark.parametrize("has_native, kwargs, match", [
    (True, {"use_as_gt": True}, "generated_gt_name must be specified"),
    (True, {"use_as_gt": True, "generated_gt_name": "clip"}, "'clip' is not a generated"),
    (False, {}, "generated_gt_name must be specified"),
])
def test_an_ambiguous_choice_fails_and_leaves_the_dataset_as_it_was(tmp_path, has_native, kwargs, match):
    if has_native:
        dataset = ToyDataset("xor", root=str(tmp_path), n_gen=50, seed=0)
    else:
        dataset = ConceptDataset(torch.rand(50, 2))
    previous = dataset.generate_concepts(pipeline(XAnnotator(name="old")), use_as_gt=True)
    with pytest.raises(ValueError, match=match):
        dataset.generate_concepts(pipeline(XAnnotator(), XAnnotator()), **kwargs)
    assert list(dataset.generated_concepts) == ["old"]
    assert dataset.generated_concepts["old"] is previous["old"] and dataset.concepts is previous["old"]


def test_split_outputs_cannot_be_attached_to_the_full_dataset(toy):
    with pytest.raises(ValueError, match="has 5 samples, but dataset has 50"):
        toy.generate_concepts(pipeline(), annotation_indices={"val": [0, 1, 2, 3, 4]})
    assert toy.generated_concepts == {} and toy.concepts is toy.native_concepts


def test_regenerating_replaces_the_previous_sources(toy):
    toy.generate_concepts(pipeline(XAnnotator(name="first")), use_as_gt=True)
    toy.generate_concepts(pipeline(XAnnotator(name="second")), use_as_gt=True)
    assert list(toy.generated_concepts) == ["second"]
    assert toy.concepts is toy.generated_concepts["second"]
    toy.set_generated_concepts({})
    assert toy.concepts is toy.native_concepts and not toy.has_generated_concepts


@pytest.mark.parametrize("values, error, match", [
    (torch.zeros(50, 2), TypeError, "must be an AnnotatedTensor"),
    (AnnotatedTensor(torch.zeros(50, 2, 3), Annotations(labels=list("abc"), cardinalities=[1] * 3), axis=-1),
     ValueError, "2-dimensional"),
    (AnnotatedTensor(torch.zeros(49, 2), Annotations(labels=["a", "b"], cardinalities=[1, 1])),
     ValueError, "49 samples"),
])
def test_attached_sources_must_be_row_aligned_matrices(toy, values, error, match):
    with pytest.raises(error, match=match):
        toy.set_generated_concepts({"bad": values}, use_as_gt=True)


def test_a_source_annotated_on_axis_one_is_stored_on_the_last_axis(toy):
    values = AnnotatedTensor(torch.rand(50, 2), Annotations(labels=["a", "b"], cardinalities=[1, 1]), axis=1)
    toy.set_generated_concepts({"s": values}, use_as_gt=True)
    assert toy.concepts.axis == -1 and toy.concepts.tensor is values.tensor


def test_a_non_callable_pipeline_is_rejected(toy):
    with pytest.raises(TypeError, match="callable"):
        toy.generate_concepts("pipeline")
