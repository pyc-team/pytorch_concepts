"""Concepts by name in a PGM: a layer built with annotations is checked against the
order its parents feed when the CPD is built, and annotated evidence and query values
are read by name."""
import pytest
import torch
import torch.nn as nn
from torch.distributions import Bernoulli

from torch_concepts import Annotations, AnnotatedTensor
from torch_concepts.nn import (BayesianNetwork, ConceptVariable, DeterministicInference,
                               LearnablePrior, LinearConceptToConcept, ParametricCPD)


def _plate():
    return ConceptVariable("c", type="binary", members=["a", "b", "d"])


def _names(labels):
    return Annotations(labels=labels, cardinalities=[1] * len(labels), types=["binary"] * len(labels))


def _head(labels):
    return nn.Sequential(LinearConceptToConcept(in_concepts=_names(labels), out_concepts=1), nn.Sigmoid())


def test_cpd_accepts_a_layer_built_in_parent_order():
    c, y = _plate(), ConceptVariable("y", type="binary")
    ParametricCPD(y, Bernoulli, parents=[c], parametrization=_head(["a", "b", "d"]))
    ParametricCPD(y, Bernoulli, parents=[c.member("d"), c.member("a")], parametrization=_head(["d", "a"]))


def test_cpd_rejects_a_layer_built_in_another_order():
    c, y = _plate(), ConceptVariable("y", type="binary")
    with pytest.raises(ValueError, match="parents feed"):
        ParametricCPD(y, Bernoulli, parents=[c], parametrization=_head(["d", "b", "a"]))


def test_cpd_does_not_check_behind_a_custom_aggregate():
    c, y = _plate(), ConceptVariable("y", type="binary")
    reverse = lambda concepts, embeddings: {"concepts": torch.cat(list(concepts.values()), -1).flip(-1)}
    ParametricCPD(y, Bernoulli, parents=[c], parametrization=_head(["d", "b", "a"]), aggregate=reverse)


def _engine():
    c, y = _plate(), ConceptVariable("y", type="binary")
    factors = [ParametricCPD(c, Bernoulli, parametrization={"logits": LearnablePrior(3)}),
               ParametricCPD(y, Bernoulli, parents=[c], parametrization=_head(["a", "b", "d"]))]
    return DeterministicInference(BayesianNetwork(variables=[c, y], factors=factors))


def test_annotated_evidence_is_read_by_name():
    eng = _engine()
    x = torch.tensor([[1., 0., 0.], [0., 1., 1.]])
    expected = eng.query(query=["y"], evidence={"c": x}).params["probs"].tensor
    evidence = {"c": AnnotatedTensor(x[:, [2, 0, 1]], _names(["d", "a", "b"]))}
    assert torch.allclose(eng.query(query=["y"], evidence=evidence).params["probs"].tensor, expected)
    assert isinstance(evidence["c"], AnnotatedTensor)  # the caller's container is untouched
    member = {"a": AnnotatedTensor(x[:, [1, 0]], _names(["b", "a"]))}  # one member, by name
    _, read = eng._validate_containers({}, member)
    assert torch.equal(read["a"], x[:, [0]])


def test_annotated_query_values_are_read_by_name():
    eng = _engine()
    x = torch.rand(2, 3)
    query, _ = eng._validate_containers({"c": AnnotatedTensor(x[:, [1, 2, 0]], _names(["b", "d", "a"]))}, {})
    assert torch.equal(query["c"], x)


def test_annotated_teacher_forcing_target_is_read_by_name():
    c, y = _plate(), ConceptVariable("y", type="binary")
    head = _head(["a", "b", "d"])
    with torch.no_grad():
        head[0].predictor.weight[:] = torch.tensor([[5., 0., 0.]])  # y depends on a only
    factors = [ParametricCPD(c, Bernoulli, parametrization={"logits": LearnablePrior(3)}),
               ParametricCPD(y, Bernoulli, parents=[c], parametrization=head)]
    eng = DeterministicInference(BayesianNetwork(variables=[c, y], factors=factors), p_int=1.0)
    x = torch.tensor([[1., 0., 0.]])  # a=1
    forced = lambda target: eng.query(query={"c": target, "y": None}, evidence={}).params["probs"].tensor[..., -1]
    assert torch.allclose(forced(AnnotatedTensor(x[:, [2, 1, 0]], _names(["d", "b", "a"]))), forced(x))


def test_evidence_from_an_equal_copy_reuses_the_lookup(monkeypatch):
    import pickle
    eng = _engine()
    x = torch.rand(2, 3)
    names = _names(["d", "a", "b"])
    expected = eng.query(query=["y"], evidence={"c": AnnotatedTensor(x, names)}).params["probs"].tensor
    resolved = []
    original = Annotations.resolve
    monkeypatch.setattr(Annotations, "resolve", lambda self, *a, **k: resolved.append(1) or original(self, *a, **k))
    copy = pickle.loads(pickle.dumps(names))
    got = eng.query(query=["y"], evidence={"c": AnnotatedTensor(x, copy)}).params["probs"].tensor
    assert torch.allclose(got, expected) and not resolved
    reordered = AnnotatedTensor(x[:, [1, 2, 0]], _names(["a", "b", "d"]))  # other content: looked up again
    assert torch.allclose(eng.query(query=["y"], evidence={"c": reordered}).params["probs"].tensor, expected)


def test_cpd_error_prints_a_bounded_preview_of_a_large_plate():
    members = [f"m{i}" for i in range(1000)]
    c, y = ConceptVariable("c", type="binary", members=members), ConceptVariable("y", type="binary")
    with pytest.raises(ValueError, match=r"parents feed .*more\).*position 0") as error:
        ParametricCPD(y, Bernoulli, parents=[c], parametrization=_head(members[::-1]))
    assert len(str(error.value)) < 600
