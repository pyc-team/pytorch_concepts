"""ConceptGenerationPipeline: routing, processing stages, targets, naming, and
the contracts every component must keep. Filters and the calibrator too.

``EchoAnnotator`` scores sample i, column j as ``x_i + j``: every score tells
which dataset row produced it, so misaligned rows cannot go unnoticed.
"""
import pytest
import torch

from torch_concepts import Annotations
from torch_concepts.data.base.dataset import ConceptDataset
from torch_concepts.data.generation import (
    Annotator,
    Calibrator,
    ConceptGenerationPipeline,
    FilterAnnotator,
    FilterGenerator,
    Generator,
)
from torch_concepts.data.generation.calibrators import SigmoidCalibrator
from torch_concepts.data.generation.filters import DeduplicateConcepts, ThresholdAnnotationFilter
from torch_concepts.data.generation.generators import FixedConceptGenerator
from torch_concepts.tensor import AnnotatedTensor


def binary(*labels):
    return Annotations(labels=list(labels), cardinalities=[1] * len(labels))


def fixed(*labels, name=None):
    generator = FixedConceptGenerator(labels=list(labels), cardinalities=[1] * len(labels))
    generator.name = name
    return generator


class Recorder(Generator):
    """Returns ``concepts`` and records every call."""

    def __init__(self, concepts):
        self.concepts, self.calls = concepts, []

    def generate(self, dataset=None, class_names=None, **kwargs):
        self.calls.append({"dataset": dataset, "class_names": class_names, **kwargs})
        return self.concepts


class EchoAnnotator(Annotator):
    def __init__(self, name=None):
        self.name, self.calls = name, []

    def annotate(self, dataset, concepts, **kwargs):
        self.calls.append({"dataset": dataset, "concepts": concepts, **kwargs})
        x = torch.tensor([float(dataset[i]["inputs"]["x"][0]) for i in range(len(dataset))])
        return AnnotatedTensor(x[:, None] + torch.arange(concepts.size), concepts, axis=-1)


class Returns(Annotator):
    """Annotator returning whatever ``make(dataset, concepts)`` builds."""

    def __init__(self, make):
        self.make = make

    def annotate(self, dataset, concepts, **kwargs):
        return self.make(dataset, concepts)


class Stage(FilterAnnotator, Calibrator):
    """A filter or calibrator applying ``fn``; appends ``tag`` to ``log`` when run."""

    def __init__(self, fn, log=None, tag=None):
        self.fn, self.log, self.tag = fn, log, tag

    def filter(self, scores):
        return self.calibrate(scores)

    def calibrate(self, scores):
        if self.log is not None:
            self.log.append(self.tag)
        return self.fn(scores)


def rows(n=6):
    """A dataset whose sample i has input i."""
    return ConceptDataset(torch.arange(float(n))[:, None])


def echo_of(indices, width):
    return torch.tensor(indices, dtype=torch.float)[:, None] + torch.arange(width)


# ---------------------------------------------------------------- routing


@pytest.mark.parametrize("routing, expected", [
    ("merged", {"EchoAnnotator": ["red", "round", "striped"],
                "EchoAnnotator_1": ["red", "round", "striped"]}),
    ("cartesian", {"FixedConceptGenerator_EchoAnnotator": ["red", "round"],
                   "FixedConceptGenerator_EchoAnnotator_1": ["red", "round"],
                   "FixedConceptGenerator_1_EchoAnnotator": ["round", "striped"],
                   "FixedConceptGenerator_1_EchoAnnotator_1": ["round", "striped"]}),
    ("zip", {"FixedConceptGenerator_EchoAnnotator": ["red", "round"],
             "FixedConceptGenerator_1_EchoAnnotator_1": ["round", "striped"]}),
])
def test_routing_decides_which_vocabulary_each_annotator_scores(routing, expected):
    annotators = [EchoAnnotator(), EchoAnnotator()]
    pipeline = ConceptGenerationPipeline(
        [fixed("red", "round"), fixed("round", "striped")], annotators, routing=routing)
    outputs = pipeline(rows())
    assert {key: value.annotations.labels for key, value in outputs.items()} == expected
    for value in outputs.values():
        torch.testing.assert_close(value.tensor, echo_of(range(6), value.shape[1]))
    assert sum(len(a.calls) for a in annotators) == len(expected)


@pytest.mark.parametrize("routing", ["merged", "cartesian"])
def test_incompatible_duplicates_only_clash_when_vocabularies_are_merged(routing):
    categorical = FixedConceptGenerator(labels=["round"], states=[["yes", "no"]])
    pipeline = ConceptGenerationPipeline([fixed("round"), categorical], EchoAnnotator(), routing=routing)
    if routing == "merged":
        with pytest.raises(ValueError, match="'round' has incompatible definitions"):
            pipeline(rows())
    else:
        assert [v.shape[1] for v in pipeline(rows()).values()] == [1, 2]


def test_without_generator_filter_duplicates_reach_the_annotator():
    annotator = EchoAnnotator()
    ConceptGenerationPipeline([fixed("a", "b"), fixed("b")], annotator, generator_filter=None)(rows())
    assert annotator.calls[0]["concepts"].labels == ["a", "b", "b"]


# ------------------------------------------------------- generator filter


class FilterWith(FilterGenerator):
    def __init__(self, fn):
        self.fn = fn

    def filter(self, concepts):
        return self.fn(concepts)


@pytest.mark.parametrize("fn, error", [
    (lambda c: c.labels, TypeError),                                          # not an axis
    (lambda c: binary(*c.labels, "extra"), ValueError),                       # adds a concept
    (lambda c: binary("A", "b"), ValueError),                                 # renames one
    (lambda c: Annotations(labels=["a", "b"], cardinalities=[1, 2],
                           types=["binary", "categorical"]), ValueError),     # changes states
    (lambda c: c.to_concept_space(), ValueError),                             # changes the space
])
def test_generator_filter_may_only_remove_or_reorder(fn, error):
    annotator = EchoAnnotator()
    pipeline = ConceptGenerationPipeline(fixed("a", "b"), annotator, generator_filter=FilterWith(fn))
    with pytest.raises(error, match="Annotations|remove or reorder"):
        pipeline(rows())
    assert annotator.calls == []


@pytest.mark.parametrize("keep", [["c", "a"], []])
def test_generator_filter_selection_is_what_gets_annotated(keep):
    pipeline = ConceptGenerationPipeline(fixed("a", "b", "c"), EchoAnnotator(),
                                         generator_filter=FilterWith(lambda c: c.subset(keep)))
    (output,) = pipeline(rows(3)).values()
    assert output.annotations.labels == keep and output.shape == (3, len(keep))


# ------------------------------------------------------ processing stages


def test_stages_run_raw_filter_then_calibrator_then_calibrated_filter():
    raw = torch.tensor([[0.28, 0.30, 0.20, 0.90]])
    pipeline = ConceptGenerationPipeline(
        fixed("a", "b", "c", "d"),
        Returns(lambda d, c: AnnotatedTensor(raw, c, axis=-1)),
        raw_annotation_filter=ThresholdAnnotationFilter(0.3),
        calibrator=SigmoidCalibrator(scale=10.0, bias=-2.5),
        calibrated_annotation_filter=ThresholdAnnotationFilter(0.5),
    )
    (output,) = pipeline(rows(1)).values()
    # 0.28: below the raw threshold, so sigmoid(-2.5) is then dropped (without
    # the raw filter it would calibrate to 0.57 and survive); 0.30 sits on it.
    kept = torch.sigmoid(torch.tensor([0.5, 6.5]))
    torch.testing.assert_close(output.tensor, torch.tensor([[0.0, kept[0], 0.0, kept[1]]]))


def test_calibrated_filter_sees_raw_filtered_scores_without_a_calibrator():
    log = []
    pipeline = ConceptGenerationPipeline(
        fixed("a"), EchoAnnotator(),
        raw_annotation_filter=Stage(lambda s: s * 2, log, "raw"),
        calibrated_annotation_filter=Stage(lambda s: s + 1, log, "calibrated"),
    )
    (output,) = pipeline(rows(3)).values()
    torch.testing.assert_close(output.tensor, echo_of(range(3), 1) * 2 + 1)
    assert log == ["raw", "calibrated"]


@pytest.mark.parametrize("slot", ["raw_annotation_filter", "calibrator", "calibrated_annotation_filter"])
@pytest.mark.parametrize("fn, error, match", [
    (lambda s: s.tensor, TypeError, "must return an AnnotatedTensor"),
    (lambda s: s[:-1], ValueError, "must preserve annotation tensor shape"),
    (lambda s: AnnotatedTensor(s.tensor, binary("x", "y"), axis=-1), ValueError,
     "must preserve the annotation metadata"),
])
def test_every_stage_must_keep_shape_and_metadata(slot, fn, error, match):
    pipeline = ConceptGenerationPipeline(fixed("a", "b"), EchoAnnotator(), **{slot: Stage(fn)})
    with pytest.raises(error, match=f"{slot} {match}"):
        pipeline(rows())


@pytest.mark.parametrize("make, error, match", [
    (lambda d, c: torch.zeros(len(d), c.size), TypeError, "must be an AnnotatedTensor"),
    (lambda d, c: AnnotatedTensor(torch.zeros(len(d) - 1, c.size), c, axis=-1), ValueError,
     "have 5 samples, but the dataset has 6"),
    (lambda d, c: AnnotatedTensor(torch.zeros(len(d), c.size, 2), c, axis=1), ValueError,
     "must be two-dimensional"),
    (lambda d, c: AnnotatedTensor(torch.zeros(len(d), 1), c.subset(["a"]), axis=-1), ValueError,
     "does not match the routed concepts"),
])
def test_annotator_output_must_fit_dataset_and_vocabulary(make, error, match):
    pipeline = ConceptGenerationPipeline(fixed("a", "b"), Returns(make))
    with pytest.raises(error, match=f"'Returns'.*{match}"):
        pipeline(rows())


# -------------------------------------------------------------- aggregator


def mean_of(outputs):
    values = list(outputs.values())
    return AnnotatedTensor(torch.stack([v.tensor for v in values]).mean(0), values[0].annotations, axis=-1)


def test_aggregator_runs_per_target_on_unprefixed_annotator_outputs():
    seen = []

    def aggregator(outputs):
        seen.append(sorted(outputs))
        return mean_of(outputs)

    pipeline = ConceptGenerationPipeline(
        fixed("a", "b"), [EchoAnnotator(name="aggregated"), EchoAnnotator(name="aggregated")],
        calibrator=SigmoidCalibrator(), aggregator=aggregator)
    outputs = pipeline(rows(), annotation_indices={"train": [4, 0, 2], "val": [5]})
    # the aggregate takes the first free name instead of overwriting an annotator's
    assert list(outputs) == [f"{split}_aggregated{suffix}"
                             for split in ("train", "val") for suffix in ("", "_1", "_2")]
    assert seen == [["aggregated", "aggregated_1"]] * 2
    torch.testing.assert_close(outputs["train_aggregated_2"].tensor,
                               torch.sigmoid(echo_of([4, 0, 2], 2)))
    torch.testing.assert_close(outputs["val_aggregated_2"].tensor, torch.sigmoid(echo_of([5], 2)))


@pytest.mark.parametrize("aggregate, error, match", [
    (lambda o: mean_of(o).tensor, TypeError, "'aggregated' must be an AnnotatedTensor"),
    (lambda o: mean_of(o)[:-1], ValueError, "samples"),
    (lambda o: AnnotatedTensor(mean_of(o).tensor, binary("b", "a"), axis=-1), ValueError,
     "does not match"),
])
def test_aggregator_output_must_fit_like_any_other(aggregate, error, match):
    pipeline = ConceptGenerationPipeline(fixed("a", "b"), [EchoAnnotator(), EchoAnnotator()],
                                         aggregator=aggregate)
    with pytest.raises(error, match=match):
        pipeline(rows())


# --------------------------------------------------------------- targets


def test_generation_rows_are_announced_to_generators_but_every_row_is_annotated():
    dataset = rows()
    generator, annotator = Recorder(binary("a")), EchoAnnotator()
    pipeline = ConceptGenerationPipeline(generator, annotator)
    (key, output), = pipeline(dataset, class_names=["cat"], generation_indices=[1, 3], foo=1).items()
    assert generator.calls == [{"dataset": dataset, "class_names": ["cat"], "indices": [1, 3], "foo": 1}]
    # annotators get the extra keywords, not the class names nor the generation rows
    (call,) = annotator.calls
    assert call["dataset"] is dataset and set(call) == {"dataset", "concepts", "foo"}
    assert key == "EchoAnnotator"
    torch.testing.assert_close(output.tensor, echo_of(range(6), 1))


@pytest.mark.parametrize("targets", ["indices", "datasets"])
def test_named_targets_share_one_vocabulary_and_keep_their_rows(targets):
    dataset, generator = rows(), Recorder(binary("a", "b"))
    if targets == "indices":
        kwargs = {"annotation_indices": {"train": [4, 0, 2], "val": range(5, 6)}}
    else:
        kwargs = {"annotation_datasets": {"train": torch.utils.data.Subset(dataset, [4, 0, 2]),
                                          "val": torch.utils.data.Subset(dataset, [5])}}
    outputs = ConceptGenerationPipeline(generator, EchoAnnotator())(dataset, **kwargs)
    assert len(generator.calls) == 1 and generator.calls[0]["dataset"] is dataset
    torch.testing.assert_close(outputs["train_EchoAnnotator"].tensor, echo_of([4, 0, 2], 2))
    torch.testing.assert_close(outputs["val_EchoAnnotator"].tensor, echo_of([5], 2))


@pytest.mark.parametrize("kwargs, error", [
    ({"annotation_indices": {"a": [0]}, "annotation_datasets": {"a": rows()}}, ValueError),
    ({"annotation_indices": [[0, 1]]}, TypeError),
    ({"annotation_indices": {}}, ValueError),
    ({"annotation_indices": {"": [0]}}, ValueError),
    ({"annotation_indices": {0: [0]}}, ValueError),
    ({"annotation_indices": {"train": "012"}}, TypeError),
    ({"annotation_indices": {"train": 3}}, TypeError),
    ({"annotation_datasets": [rows()]}, TypeError),
    ({"annotation_datasets": {}}, ValueError),
    ({"annotation_datasets": {"": rows()}}, ValueError),
    ({"annotation_datasets": {"train": [1, 2]}}, TypeError),
])
def test_invalid_targets_fail_before_any_generation(kwargs, error):
    generator = Recorder(binary("a"))
    with pytest.raises(error, match="annotation_"):
        ConceptGenerationPipeline(generator, EchoAnnotator())(rows(), **kwargs)
    assert generator.calls == []


# ------------------------------------------------------------------ naming


def test_component_names_come_from_name_attributes_then_class_names():
    pipeline = ConceptGenerationPipeline(
        [fixed("a", name="llm"), fixed("b"), fixed("c")],
        [EchoAnnotator(name="clip"), EchoAnnotator()], routing="cartesian")
    assert sorted(pipeline(rows(2))) == sorted(
        f"{g}_{a}" for g in ["llm", "FixedConceptGenerator", "FixedConceptGenerator_1"]
        for a in ["clip", "EchoAnnotator"])


def test_no_generator_is_lost_to_a_name_collision():
    generators = [fixed("a"), fixed("b"), fixed("c", name="FixedConceptGenerator_1")]
    (output,) = ConceptGenerationPipeline(generators, EchoAnnotator())(rows(2)).values()
    assert output.annotations.labels == ["a", "b", "c"]


# ------------------------------------------------------------ configuration


GEN, ANN = fixed("a"), EchoAnnotator()


@pytest.mark.parametrize("kwargs, error, match", [
    ({"routing": "star"}, ValueError, "routing must be one of"),
    ({"generators": []}, ValueError, "At least one concept generator"),
    ({"annotators": []}, ValueError, "At least one annotator"),
    ({"generators": "llm"}, TypeError, "generators must be a Generator"),
    ({"generators": [GEN, ANN]}, TypeError, "All generators must be Generator"),
    ({"annotators": GEN}, TypeError, "annotators must be a Annotator"),
    ({"generators": [GEN, GEN], "routing": "zip"}, ValueError, "same number of generators"),
    ({"aggregator": mean_of, "routing": "cartesian"}, ValueError, "only supported with routing='merged'"),
    ({"generator_filter": ThresholdAnnotationFilter(0.5)}, TypeError, "generator_filter"),
    ({"raw_annotation_filter": DeduplicateConcepts()}, TypeError, "raw_annotation_filter"),
    ({"calibrator": ThresholdAnnotationFilter(0.5)}, TypeError, "calibrator must be"),
    ({"calibrated_annotation_filter": SigmoidCalibrator()}, TypeError, "calibrated_annotation_filter"),
])
def test_invalid_configuration_is_rejected_at_construction(kwargs, error, match):
    with pytest.raises(error, match=match):
        ConceptGenerationPipeline(**{"generators": GEN, "annotators": ANN, **kwargs})


# ------------------------------------------------------------------ filters


def test_deduplication_keeps_first_occurrences_and_their_definitions():
    concepts = Annotations(labels=["b", "a", "b", "color", "a", "color"],
                           states=[["0"], ["0"], ["0"], ["r", "g"], ["0"], ["r", "g"]])
    filtered = DeduplicateConcepts().filter(concepts)
    assert filtered.labels == ["b", "a", "color"]
    assert filtered.states == [["0"], ["0"], ["r", "g"]]


@pytest.mark.parametrize("concepts", [
    Annotations(labels=["color", "color"], states=[["r", "g"], ["g", "r"]]),
    Annotations(labels=["color", "color"], states=[["r", "g"], ["r", "g", "b"]]),
    Annotations(labels=["color", "color"], cardinalities=[1, 1], types=["binary", "continuous"]),
], ids=["state-order", "cardinality", "type"])
def test_deduplication_refuses_conflicting_definitions(concepts):
    with pytest.raises(ValueError, match="'color' has incompatible definitions"):
        DeduplicateConcepts().filter(concepts)


@pytest.mark.parametrize("threshold, expected", [
    (0.5, [[0.0, 0.5, 0.9], [0.0, 0.0, 0.7]]),     # equal to the threshold: kept
    (-1.0, [[0.2, 0.5, 0.9], [-0.3, 0.1, 0.7]]),   # nothing filtered
    (1.0, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),     # everything filtered
])
def test_threshold_filter_zeroes_scores_below_it(threshold, expected):
    values = torch.tensor([[0.2, 0.5, 0.9], [-0.3, 0.1, 0.7]])
    scores = AnnotatedTensor(values.clone(), binary("a", "b", "c"), axis=-1)
    filtered = ThresholdAnnotationFilter(threshold).filter(scores)
    torch.testing.assert_close(filtered.tensor, torch.tensor(expected))
    assert filtered.annotations is scores.annotations
    torch.testing.assert_close(scores.tensor, values)  # the input is left untouched


def test_threshold_filter_refuses_integer_scores():
    with pytest.raises(TypeError, match="floating-point"):
        ThresholdAnnotationFilter(1).filter(AnnotatedTensor(torch.ones(2, 1, dtype=torch.long), binary("a")))


# ---------------------------------------------------------------- calibrator


def test_centering_removes_a_per_sample_offset():
    scores = torch.randn(5, 4, generator=torch.Generator().manual_seed(0))
    offset = torch.randn(5, 1, generator=torch.Generator().manual_seed(1)) * 10
    calibrator = SigmoidCalibrator(scale=3.0, center=True)
    shifted = calibrator.calibrate(AnnotatedTensor(scores + offset, binary(*"abcd"), axis=-1))
    plain = calibrator.calibrate(AnnotatedTensor(scores, binary(*"abcd"), axis=-1))
    torch.testing.assert_close(shifted.tensor, plain.tensor)
    # the per-concept contrast survives: not everything collapses to 0.5
    assert shifted.tensor.std() > 0.1


def test_standardizing_ignores_per_concept_scale_and_baseline():
    scores = torch.randn(8, 3, generator=torch.Generator().manual_seed(0))
    affine = scores * torch.tensor([0.01, 5.0, 100.0]) + torch.tensor([0.3, -2.0, 50.0])
    calibrator = SigmoidCalibrator(standardize=True)
    torch.testing.assert_close(calibrator.calibrate(AnnotatedTensor(affine, binary(*"abc"))).tensor,
                               calibrator.calibrate(AnnotatedTensor(scores, binary(*"abc"))).tensor,
                               atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("values", [torch.full((4, 2), 0.3), torch.tensor([[0.1, 0.7]])],
                         ids=["constant", "single-sample"])
def test_standardizing_a_constant_concept_gives_the_midpoint_not_nan(values):
    calibrator = SigmoidCalibrator(standardize=True, bias=1.0)
    calibrated = calibrator.calibrate(AnnotatedTensor(values, binary("a", "b")))
    torch.testing.assert_close(calibrated.tensor, torch.sigmoid(torch.ones_like(values)))
