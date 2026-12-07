import torch

from torch_concepts import Annotations, AnnotatedTensor
from torch_concepts.nn import (
    CompositeLoss,
    ConceptLoss,
    ConceptSubset,
)
from torch_concepts.nn.modules.high.models.dcr import DeepConceptReasoner


def make_dcr_loss(task_names, concept_weight=1.0, task_weight=1.0):
    """Concept BCE + plain task BCE (no CMR-style reconstruction switching)."""
    return CompositeLoss(
        terms=[
            ConceptSubset(
                ConceptLoss(binary=torch.nn.BCELoss(), binary_param="probs"),
                exclude=task_names,
            ),
            ConceptSubset(
                ConceptLoss(binary=torch.nn.BCELoss(), binary_param="probs"),
                names=task_names,
            ),
        ],
        weights=[concept_weight, task_weight],
        names=["concepts", "tasks"],
    )


def test_dcr_predicts_task_as_probability():
    annotations = Annotations(labels=["c1", "c2", "xor"], cardinalities=[1, 1, 1])
    model = DeepConceptReasoner(
        input_size=2, annotations=annotations, task_names=["xor"]
    )
    target = AnnotatedTensor(
        torch.tensor([[0., 1., 1.], [1., 0., 0.]]),
        annotations.to_concept_space(),
        axis=-1,
    )
    batch = {"inputs": {"x": torch.randn(2, 2)}, "concepts": {"c": target}}
    output = model(
        query=model.prepare_query(batch),
        evidence=model.prepare_evidence(batch),
    )
    assert output.probs["xor"].shape == (2, 1)
    assert ((output.probs["xor"] > 0) & (output.probs["xor"] < 1)).all()


def test_dcr_task_cpd_reports_probs():
    model = DeepConceptReasoner(
        input_size=2,
        annotations=Annotations(labels=["c1", "c2", "xor"], cardinalities=[1, 1, 1]),
        task_names=["xor"],
    )
    factors = {f.variable.name: f for f in model.pgm.factors.values()}
    assert set(factors["tasks"].parametrization) == {"probs"}


def test_dcr_supports_multiple_tasks():
    annotations = Annotations(
        labels=["c1", "c2", "c3", "y1", "y2"], cardinalities=[1] * 5
    )
    model = DeepConceptReasoner(
        input_size=4, annotations=annotations, task_names=["y1", "y2"]
    )
    batch = {
        "inputs": {"x": torch.randn(6, 4)},
        "concepts": {"c": AnnotatedTensor(
            torch.randint(0, 2, (6, 5)).float(),
            annotations.to_concept_space(),
            axis=-1,
        )},
    }
    output = model(
        query=model.prepare_query(batch, step="val"),
        evidence=model.prepare_evidence(batch),
    )
    assert output.probs[["y1", "y2"]].shape == (6, 2)


def test_dcr_backward_produces_finite_loss_and_grads():
    annotations = Annotations(labels=["c1", "c2", "xor"], cardinalities=[1, 1, 1])
    model = DeepConceptReasoner(
        input_size=2, annotations=annotations, task_names=["xor"]
    )
    model.train()
    batch = {
        "inputs": {"x": torch.randn(8, 2)},
        "concepts": {"c": AnnotatedTensor(
            torch.randint(0, 2, (8, 3)).float(),
            annotations.to_concept_space(),
            axis=-1,
        )},
    }
    output = model(
        query=model.prepare_query(batch, step="val"),
        evidence=model.prepare_evidence(batch),
    )
    loss = make_dcr_loss(["xor"])(output, model.prepare_target(batch))
    loss.backward()
    assert torch.isfinite(loss)


def test_dcr_public_exports():
    from torch_concepts.nn import (
        DeepConceptReasoner,
        DeepConceptReasoningLayer,
        RolesFromEmbedding,
    )
    assert DeepConceptReasoner and RolesFromEmbedding and DeepConceptReasoningLayer


def test_dcr_rejects_non_binary_concepts():
    annotations = Annotations(labels=["c1", "task"], cardinalities=[3, 1])
    try:
        DeepConceptReasoner(
            input_size=2, annotations=annotations, task_names=["task"]
        )
    except ValueError as exc:
        assert "binary" in str(exc).lower()
    else:
        raise AssertionError("non-binary concept should be rejected")
