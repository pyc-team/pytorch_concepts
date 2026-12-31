"""Every engine must accept any number of leading (batch-like) dimensions.

Tensors are ``(*leading, *event)``; the event is always the last axis. The
reference for a run with several leading dimensions is the *same* run with those
dimensions flattened into one batch axis: the engines must agree element for
element, and hand back results carrying the original leading shape.
"""
import warnings

import pytest
import torch
import torch.distributions as dist
import torch.nn as nn

from torch_concepts.annotations import Annotations
from torch_concepts.distributions.delta import Delta
from torch_concepts.nn import (
    ConceptBottleneckModel, ImportanceSampling, LearnablePrior, MAPForwardInference,
    PgmpyVariableElimination, RejectionSampling,
)
from torch_concepts.nn.modules.low.priors import FixedPrior
from torch_concepts.nn.modules.mid.factors.cpd import ParametricCPD
from torch_concepts.nn.modules.mid.factors.potential import ParametricPotential
from torch_concepts.nn.modules.mid.graph.bayesian_network import BayesianNetwork
from torch_concepts.nn.modules.mid.graph.markov_network import MarkovNetwork
from torch_concepts.nn.modules.mid.inference.torch.ancestral import (
    AncestralSamplingInference,
)
from torch_concepts.nn.modules.mid.inference.torch.belief_propagation import (
    BeliefPropagation,
)
from torch_concepts.nn.modules.mid.inference.torch.deterministic import (
    DeterministicInference,
)
from torch_concepts.nn.modules.mid.inference.torch.importance_sampling.mutilated_network import (
    MutilatedNetworkProposal,
)
from torch_concepts.nn.modules.mid.variable import ConceptVariable, EmbeddingVariable


# One, two and three leading dimensions, all holding the same 6 observations, so
# every case can be compared against the flattened (6,) run. A size-1 leading
# axis appears in the middle and last: ``(6, 1, *event)`` is evidence with
# leading (6, 1), never a member axis (see ``Variable.from_event``).
LEADINGS = [(6,), (2, 3), (3, 1, 2), (6, 1)]


@pytest.fixture
def net():
    """``x -> g`` (a plate of two binary members) ``-> y`` (binary) and ``n`` (Normal)."""
    torch.manual_seed(0)
    x = EmbeddingVariable("x", size=4)
    g = ConceptVariable("g", members=["m1", "m2"], type="binary")
    y = ConceptVariable("y", type="binary", size=1)
    n = ConceptVariable("n", type="continuous", size=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BayesianNetwork(
            variables=[x, g, y, n],
            factors=[
                ParametricCPD(variable=x, distribution=Delta, parametrization={"value": nn.Identity()}),
                ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(4, 2)}, parents=[x]),
                ParametricCPD(variable=y, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(2, 1)}, parents=[g]),
                ParametricCPD(
                    variable=n,
                    distribution=dist.Normal,
                    parametrization={
                        "loc": nn.Linear(2, 3),
                        "scale": nn.Sequential(nn.Linear(2, 3), nn.Softplus()),
                    },
                    parents=[g],
                ),
            ],
        )


@pytest.fixture
def mrf():
    torch.manual_seed(0)
    a = ConceptVariable("a", type="binary", size=1)
    b = ConceptVariable("b", type="binary", size=1)
    return MarkovNetwork(
        variables=[a, b],
        factors=[
            ParametricPotential(
                scope=[a, b],
                parametrization=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)),
                name="phi_ab",
            )
        ],
    )


@pytest.fixture
def chain():
    """Two binary variables, small enough to enumerate and to sample from."""
    torch.manual_seed(1)
    c1 = ConceptVariable("c1", type="binary", size=1)
    c2 = ConceptVariable("c2", type="binary", size=1)
    return BayesianNetwork(
        variables=[c1, c2],
        factors=[
            ParametricCPD(variable=c1, distribution=dist.Bernoulli, parametrization={"logits": LearnablePrior(1)}),
            ParametricCPD(variable=c2, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(1, 1)}, parents=[c1]),
        ],
    )


def _engine(cls, pgm, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(pgm, **kwargs)


class TestForwardLeadingDims:
    @pytest.mark.parametrize("leading", LEADINGS)
    def test_params_match_the_flattened_run(self, net, leading):
        eng = _engine(DeterministicInference, net, p_int=0.0)
        x = torch.randn(*leading, 4)
        out = eng.query(query=["g", "y", "n"], evidence={"x": x})
        flat = eng.query(query=["g", "y", "n"], evidence={"x": x.reshape(-1, 4)})

        assert out.logits.shape == (*leading, 3)  # m1, m2, y
        assert out.loc.shape == (*leading, 3)  # n
        assert torch.allclose(out.logits.tensor.reshape(-1, 3), flat.logits.tensor)
        assert torch.allclose(out.loc.tensor.reshape(-1, 3), flat.loc.tensor)

    @pytest.mark.parametrize("leading", LEADINGS)
    def test_teacher_forcing_targets_carry_leading_dims(self, net, leading):
        eng = _engine(DeterministicInference, net, p_int=1.0)
        out = eng.query(
            query={"y": torch.rand(*leading, 1).round()},
            evidence={"x": torch.randn(*leading, 4)},
        )
        assert out.logits.shape == (*leading, 1)

    @pytest.mark.parametrize("leading", LEADINGS)
    def test_samples_carry_leading_dims(self, net, leading):
        eng = _engine(AncestralSamplingInference, net, p_int=0.0)
        out = eng.query(query=["y"], evidence={"x": torch.randn(*leading, 4)})
        # Samples cover every variable drawn on the way to y, not just the query.
        assert out.samples.shape == (*leading, 3)
        assert "g" in out.samples and "m1" in out.samples

    def test_gradients_flow_with_several_leading_dims(self, net):
        eng = _engine(DeterministicInference, net, p_int=0.0)
        out = eng.query(query=["y"], evidence={"x": torch.randn(2, 3, 4)})
        out.logits.tensor.sum().backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()
        )

    @pytest.mark.parametrize("leading", LEADINGS)
    def test_ancestral_backward_in_training_mode(self, net, leading):
        # Regression + coverage: in training mode the engine advances its
        # relaxation-temperature buffer, which several relaxed samples (the plate
        # ``g`` and ``y``) share within one query. The loss below flows back
        # through those samples into that buffer, so a backward must succeed for
        # any number of leading dims. (An in-place temperature update used to
        # corrupt this graph and raise an in-place-modification error.)
        eng = _engine(AncestralSamplingInference, net, p_int=0.0)
        eng.train()
        out = eng.query(query=["g", "y", "n"], evidence={"x": torch.randn(*leading, 4)})
        loss = out.logits.tensor.pow(2).mean() + out.loc.tensor.pow(2).mean()
        loss.backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for p in net.parameters()
        )

    def test_a_missing_batch_dimension_is_named(self):
        annotations = Annotations(labels=["c", "y"], cardinalities=[1, 1], types=["binary"] * 2)
        model = ConceptBottleneckModel(input_size=4, annotations=annotations, task_names=["y"])
        x = torch.randn(4)
        assert model(query=["y"], input=x[None]).logits.shape == (1, 1)
        with pytest.raises(ValueError, match="no batch dimension"):
            model(query=["y"], input=x)

    def test_mismatched_leading_shapes_raise(self, net):
        eng = _engine(DeterministicInference, net, p_int=0.0)
        with pytest.raises(ValueError, match="mismatched leading"):
            eng.query(
                query=["y"],
                evidence={"x": torch.randn(2, 3, 4), "g": torch.rand(2, 4, 2)},
            )


class TestBeliefPropagationLeadingDims:
    @pytest.mark.parametrize("leading", LEADINGS)
    def test_undirected_marginals_match_the_flattened_run(self, mrf, leading):
        eng = BeliefPropagation(mrf, iters=8)
        a = torch.rand(*leading, 1).round()
        out = eng.query(query=["b"], evidence={"a": a})
        flat = eng.query(query=["b"], evidence={"a": a.reshape(-1, 1)})
        assert out.probs.shape == (*leading, 1)
        assert torch.allclose(out.probs.tensor.reshape(-1, 1), flat.probs.tensor, atol=1e-5)

    @pytest.mark.parametrize("leading", LEADINGS)
    def test_directed_marginals_match_the_flattened_run(self, chain, leading):
        eng = BeliefPropagation(chain, iters=10)
        ev = torch.rand(*leading, 1).round()
        out = eng.query(query=["c1"], evidence={"c2": ev})
        flat = eng.query(query=["c1"], evidence={"c2": ev.reshape(-1, 1)})
        assert out.probs.shape == (*leading, 1)
        assert torch.allclose(out.probs.tensor.reshape(-1, 1), flat.probs.tensor, atol=1e-5)

    @pytest.mark.parametrize("leading", LEADINGS)
    def test_gradients_flow_with_several_leading_dims(self, chain, leading):
        # The whole message-passing pass is differentiable; a marginal loss must
        # reach the factor parametrizations for any number of leading dims.
        eng = BeliefPropagation(chain, iters=5)
        out = eng.query(query=["c1"], evidence={"c2": torch.rand(*leading, 1).round()})
        out.probs.tensor.pow(2).mean().backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for p in chain.parameters()
        )


class TestEstimatorLeadingDims:
    """The estimators collapse the leading dims internally; the estimate must
    still come back shaped like them."""

    @pytest.mark.parametrize("leading", LEADINGS)
    def test_rejection_sampling(self, chain, leading):
        eng = _engine(RejectionSampling, chain, n_samples=200)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = eng.query(query={"c2": torch.rand(*leading, 1).round()}, evidence={})
        assert out.probabilities.shape == leading

    @pytest.mark.parametrize("leading", LEADINGS)
    def test_importance_sampling(self, chain, leading):
        eng = _engine(
            ImportanceSampling, chain,
            proposal=MutilatedNetworkProposal(chain), n_samples=200,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = eng.query(query={"c2": torch.rand(*leading, 1).round()}, evidence={})
        assert out.probabilities.shape == leading


class TestTrailingSingletonLeading:
    """Evidence ``(5, 1, 3)`` on a single-member variable has leading ``(5, 1)``.

    Regression: it used to be read as the member layout of 5 observations, so
    every engine dropped the trailing 1 from its output.
    """

    @staticmethod
    def _model():
        torch.manual_seed(0)
        x = EmbeddingVariable("x", size=3)
        c = ConceptVariable("c", type="binary", size=1)
        return BayesianNetwork(variables=[x, c], factors=[
            ParametricCPD(x, Delta, {"value": FixedPrior(torch.zeros(3))}),
            ParametricCPD(c, dist.Bernoulli, {"logits": nn.Linear(3, 1)}, parents=[x]),
        ])

    @pytest.mark.parametrize("cls", [
        DeterministicInference, AncestralSamplingInference, MAPForwardInference,
        BeliefPropagation, PgmpyVariableElimination,
    ])
    def test_params_keep_the_singleton(self, cls):
        model = self._model()
        x = torch.randn(5, 3)
        eng = _engine(cls, model)
        out = eng.query(query=["c"], evidence={"x": x.unsqueeze(1)})
        param = next(iter(out.params.values())).tensor
        assert param.shape == (5, 1, 1)
        if cls in (DeterministicInference, BeliefPropagation, PgmpyVariableElimination):
            flat = next(iter(eng.query(query=["c"], evidence={"x": x}).params.values()))
            assert torch.allclose(param.squeeze(1), flat.tensor, atol=1e-6)

    @pytest.mark.parametrize("cls,kwargs", [
        (RejectionSampling, {"n_samples": 50}),
        (ImportanceSampling, {"n_samples": 50}),
    ])
    def test_probabilities_keep_the_singleton(self, cls, kwargs):
        model = self._model()
        if cls is ImportanceSampling:
            kwargs = {**kwargs, "proposal": MutilatedNetworkProposal(model)}
        eng = _engine(cls, model, **kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = eng.query(
                query={"c": torch.ones(5, 1, 1)}, evidence={"x": torch.randn(5, 1, 3)}
            )
        assert out.probabilities.shape == (5, 1)


class TestAnnotatedOutput:
    """The quantity-keyed output: labels, types, and views rather than copies."""

    def test_labels_and_quantities(self, net):
        eng = _engine(DeterministicInference, net, p_int=0.0)
        out = eng.query(query=["g", "y", "n"], evidence={"x": torch.randn(2, 3, 4)})
        assert set(out.quantities) == {"logits", "loc", "scale"}
        assert out.logits.annotations.labels == ["m1", "m2", "y"]
        assert out.loc.annotations.labels == ["n"]

    def test_label_slice_is_a_view_not_a_copy(self, net):
        eng = _engine(DeterministicInference, net, p_int=0.0)
        out = eng.query(query=["g", "y"], evidence={"x": torch.randn(2, 3, 4)})
        whole = out.logits.tensor.untyped_storage().data_ptr()
        assert out.logits["m1"].tensor.untyped_storage().data_ptr() == whole
        assert out.logits["y"].tensor.untyped_storage().data_ptr() == whole

    def test_plate_name_addresses_its_members(self, net):
        eng = _engine(DeterministicInference, net, p_int=0.0)
        out = eng.query(query=["g", "y"], evidence={"x": torch.randn(2, 3, 4)})
        # 'g' is not a label — its members are — but it still slices the block.
        assert "g" not in out.logits.annotations.labels
        assert out.logits["g"].shape == (2, 3, 2)
        assert torch.equal(out.logits["g"].tensor, out.logits["m1", "m2"].tensor)

    def test_split_by_type(self, net):
        eng = _engine(DeterministicInference, net, p_int=0.0)
        out = eng.query(query=["g", "y", "n"], evidence={"x": torch.randn(5, 4)})
        assert out.logits.binary().annotations.labels == ["m1", "m2", "y"]
        assert out.loc.continuous().annotations.labels == ["n"]


class TestAnnotationSurvivesAcrossEngines:
    """Labels must survive the leading-dim round trip for *every* engine that
    returns annotated tensors, not only the deterministic forward pass."""

    @pytest.mark.parametrize("leading", LEADINGS)
    def test_ancestral_labels_survive(self, net, leading):
        eng = _engine(AncestralSamplingInference, net, p_int=0.0)
        out = eng.query(query=["g", "y", "n"], evidence={"x": torch.randn(*leading, 4)})
        assert out.logits.annotations.labels == ["m1", "m2", "y"]
        assert out.samples.annotations.labels == ["m1", "m2", "y", "n"]
        assert out.samples.shape == (*leading, 6)  # m1,m2,y (1 each) + n (3)

    @pytest.mark.parametrize("leading", LEADINGS)
    def test_belief_propagation_labels_survive(self, chain, leading):
        eng = BeliefPropagation(chain, iters=5)
        out = eng.query(query=["c1"], evidence={"c2": torch.rand(*leading, 1).round()})
        assert out.probs.annotations.labels == ["c1"]
        assert out.probs["c1"].shape == (*leading, 1)


class TestPyroVariationalLeadingDims:
    """The Pyro backend collapses the leading dims into one batch axis and
    restores them on the reported tensors."""

    @staticmethod
    def _engine_and_pgm():
        torch.manual_seed(0)
        x = EmbeddingVariable("x", size=3)
        z = ConceptVariable("z", type="binary", size=1)
        y = ConceptVariable("y", type="binary", size=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pgm = BayesianNetwork(
                variables=[x, y, z],
                factors=[
                    # Pyro traces the root (it does not clamp-and-skip observed
                    # roots the way the forward engines do), so the root CPD is
                    # actually called with no args — it needs a real prior.
                    ParametricCPD(variable=x, distribution=Delta, parametrization=LearnablePrior(3)),
                    ParametricCPD(variable=z, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(3, 1)}, parents=[x]),
                    ParametricCPD(variable=y, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(1, 1)}, parents=[z]),
                ],
            )
            guide = ParametricCPD(variable=z, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(3, 1)}, parents=[x])
            from torch_concepts.nn import VariationalInference
            eng = VariationalInference(pgm, latents={"z": guide})
        return eng, pgm

    @pytest.mark.parametrize("leading", [(4,), (2, 3), (3, 1, 2)])
    def test_restore_shapes_and_labels(self, leading):
        eng, _ = self._engine_and_pgm()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = eng.query(query={"y": torch.zeros(*leading, 1), "z": None},
                            evidence={"x": torch.randn(*leading, 3)})
        for tensor in list(out.params.values()) + list(out.guide_params.values()):
            assert tensor.shape[:len(leading)] == leading
            assert hasattr(tensor, "annotations")

    def test_matches_the_flattened_run(self):
        import pyro
        eng, _ = self._engine_and_pgm()
        x = torch.randn(2, 3, 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pyro.set_rng_seed(0); torch.manual_seed(0)
            multi = eng.query(query={"y": torch.zeros(2, 3, 1), "z": None}, evidence={"x": x})
            pyro.set_rng_seed(0); torch.manual_seed(0)
            flat = eng.query(query={"y": torch.zeros(6, 1), "z": None}, evidence={"x": x.reshape(6, 3)})
        for key in multi.params:
            assert torch.allclose(
                multi.params[key].tensor.reshape(6, -1), flat.params[key].tensor, atol=1e-5
            )

    @pytest.mark.parametrize("leading", [(4,), (2, 3)])
    def test_backward_with_leading_dims(self, leading):
        eng, pgm = self._engine_and_pgm()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = eng.query(query={"y": torch.zeros(*leading, 1), "z": None},
                            evidence={"x": torch.randn(*leading, 3)})
        loss = sum(t.tensor.pow(2).mean() for t in out.params.values())
        loss = loss + sum(t.tensor.pow(2).mean() for t in out.guide_params.values())
        loss.backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for p in pgm.parameters()
        )
