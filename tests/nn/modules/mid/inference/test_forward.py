"""Comprehensive tests for DeterministicInference and AncestralSamplingInference.

Covers: construction, basic query, evidence clamping, teacher forcing,
out.params structure, out.samples in ancestral mode, plate queries,
required_variables memoization, and parallelize_levels.
"""
import pytest
import torch
import torch.nn as nn
import torch.distributions as dist

from torch_concepts.nn.modules.mid.variable import ConceptVariable
from torch_concepts.nn.modules.mid.factors.cpd import ParametricCPD
from torch_concepts.nn.modules.mid.graph.bayesian_network import BayesianNetwork
from torch_concepts.nn.modules.mid.inference.torch.deterministic import DeterministicInference
from torch_concepts.nn.modules.mid.inference.torch.ancestral import AncestralSamplingInference
from torch_concepts.nn.modules.low.priors import LearnablePrior, FixedPrior
from torch_concepts.distributions import Delta
from torch_concepts.nn.modules.outputs import InferenceOutput


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------

def _make_simple_model():
    """x (delta root, size=4) -> c (bernoulli, size=2)."""
    x = ConceptVariable("x", type="continuous", size=4)
    c = ConceptVariable("c", type="binary", size=2)
    cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
    cpd_c = ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization=nn.Sequential(nn.Linear(4, 2), nn.Sigmoid()), parents=[x])
    return BayesianNetwork(variables=[x, c], factors=[cpd_x, cpd_c])


def _make_chain_model():
    """x (delta) -> a (bernoulli) -> b (bernoulli)."""
    x = ConceptVariable("x", type="continuous", size=4)
    a = ConceptVariable("a", type="binary", size=2)
    b = ConceptVariable("b", type="binary", size=1)
    cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
    cpd_a = ParametricCPD(variable=a, distribution=dist.Bernoulli, parametrization=nn.Sequential(nn.Linear(4, 2), nn.Sigmoid()), parents=[x])
    cpd_b = ParametricCPD(variable=b, distribution=dist.Bernoulli, parametrization=nn.Sequential(nn.Linear(2, 1), nn.Sigmoid()), parents=[a])
    return BayesianNetwork(variables=[x, a, b], factors=[cpd_x, cpd_a, cpd_b])


def _make_no_param_model():
    """x (delta root, size=4), backed entirely by a fixed (non-learnable) prior."""
    x = ConceptVariable("x", type="continuous", size=4)
    cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
    return BayesianNetwork(variables=[x], factors=[cpd_x])


def _make_plate_model():
    """x (delta) -> g (plate: [m1, m2], bernoulli) -> y (bernoulli)."""
    x = ConceptVariable("x", type="continuous", size=4)
    g = ConceptVariable("g", members=["m1", "m2"], type="binary")
    y = ConceptVariable("y", type="binary", size=1)
    cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
    cpd_g = ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"probs": nn.Sequential(nn.Linear(4, 2), nn.Sigmoid())}, parents=[x])
    cpd_y = ParametricCPD(variable=y, distribution=dist.Bernoulli, parametrization=nn.Sequential(nn.Linear(2, 1), nn.Sigmoid()), parents=[g])
    return BayesianNetwork(variables=[x, g, y], factors=[cpd_x, cpd_g, cpd_y])


# ===========================================================================
# 1. Construction
# ===========================================================================

class TestDeterministicInferenceConstruction:
    def test_basic_construction(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        assert isinstance(eng, DeterministicInference)

    def test_mode_is_deterministic(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        assert eng.mode == "deterministic"

    def test_default_p_int_zero(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        assert eng.p_int == 0.0

    def test_custom_p_int(self):
        m = _make_simple_model()
        eng = DeterministicInference(m, p_int=0.5)
        assert eng.p_int == 0.5

    def test_parallelize_levels_default_false(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        assert eng.parallelize_levels is False


class TestAncestralSamplingInferenceConstruction:
    def test_basic_construction(self):
        m = _make_simple_model()
        eng = AncestralSamplingInference(m)
        assert isinstance(eng, AncestralSamplingInference)

    def test_mode_is_ancestral(self):
        m = _make_simple_model()
        eng = AncestralSamplingInference(m)
        assert eng.mode == "ancestral"

    def test_default_p_int_zero(self):
        # Every engine defaults to never teacher-forcing, so swapping one for
        # another does not silently change the training regime.
        m = _make_simple_model()
        eng = AncestralSamplingInference(m)
        assert eng.p_int == 0.0

    def test_initial_temperature_stored(self):
        m = _make_simple_model()
        eng = AncestralSamplingInference(m, initial_temperature=2.0)
        assert float(eng.temperature) == pytest.approx(2.0)


# ===========================================================================
# 2. Basic query — DeterministicInference
# ===========================================================================

class TestDeterministicQuery:
    def test_returns_inference_output(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        out = eng.query(query=["c"], evidence={})
        assert isinstance(out, InferenceOutput)

    def test_params_key_present(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        out = eng.query(query=["c"], evidence={})
        assert "c" in out.variables

    def test_probs_shape_no_batch(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        out = eng.query(query=["c"], evidence={})
        assert out.probs["c"].shape == (1, 2)

    def test_probs_shape_with_batch(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        B = 5
        out = eng.query(query=["c"], evidence={"x": torch.randn(B, 4)})
        assert out.probs["c"].shape == (B, 2)

    def test_no_samples_in_deterministic_mode(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        out = eng.query(query=["c"], evidence={})
        assert out.samples is None

    def test_probs_in_valid_range(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        out = eng.query(query=["c"], evidence={})
        probs = out.probs["c"]
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_querying_root_returns_value(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        out = eng.query(query=["x", "c"], evidence={})
        assert "x" in out.variables
        assert "x" in out.value

    def test_list_query_format(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        out = eng.query(query=["x", "c"], evidence={})
        assert "x" in out.variables
        assert "c" in out.variables


# ===========================================================================
# 3. Evidence clamping
# ===========================================================================

class TestEvidenceClamping:
    def test_evidence_variable_skips_cpd(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        B = 3
        x_obs = torch.randn(B, 4)
        out = eng.query(query=["c"], evidence={"x": x_obs})
        assert "x" not in out.variables
        assert "c" in out.variables

    def test_evidence_shape_passes_through(self):
        m = _make_chain_model()
        eng = DeterministicInference(m)
        B = 4
        x_obs = torch.randn(B, 4)
        out = eng.query(query=["a", "b"], evidence={"x": x_obs})
        assert out.probs["a"].shape == (B, 2)
        assert out.probs["b"].shape == (B, 1)

    def test_evidence_clamped_in_chain(self):
        m = _make_chain_model()
        eng = DeterministicInference(m)
        B = 2
        a_obs = torch.ones(B, 2)
        out = eng.query(query=["b"], evidence={"a": a_obs})
        assert "b" in out.variables

    def test_query_and_evidence_overlap_accepted(self):
        m = _make_chain_model()
        eng = DeterministicInference(m)
        B = 2
        out = eng.query(query=["a"], evidence={"a": torch.ones(B, 2)})
        assert out is not None


# ===========================================================================
# 3b. _format_evidence — dtype casting, looked up once per query
# ===========================================================================

class TestFormatEvidence:
    def test_floating_evidence_cast_to_param_dtype(self):
        """Float64 evidence is cast to the PGM parameters' dtype (float32)."""
        m = _make_simple_model()
        eng = DeterministicInference(m)
        x = eng.pgm.resolve("x")
        value = torch.randn(3, 4, dtype=torch.float64)
        out = eng._format_evidence(x, value, eng._dtype())
        assert out.dtype == torch.float32

    def test_non_floating_evidence_dtype_preserved(self):
        """Integer evidence (e.g. token ids) is left untouched, only reshaped."""
        m = _make_simple_model()
        eng = DeterministicInference(m)
        x = eng.pgm.resolve("x")
        value = torch.randint(0, 4, (3, 4), dtype=torch.long)
        out = eng._format_evidence(x, value, eng._dtype())
        assert out.dtype == torch.long
        # Read into the member layout the cache holds; the values are untouched.
        assert out.shape == (3, 1, 4)
        assert torch.equal(x.to_event(out), value)

    def test_no_parameters_falls_back_to_default_dtype(self):
        """With no learnable parameters, dtype falls back to the global default."""
        m = _make_no_param_model()
        eng = DeterministicInference(m)
        value = torch.randn(2, 4, dtype=torch.float64)
        out = eng.query(query=["x"], evidence={"x": value})
        assert eng._dtype() == torch.get_default_dtype()
        assert out.params == {}  # fully observed, and the query still runs

    def test_dtype_is_looked_up_once_per_query(self, monkeypatch):
        """The lookup walks the module tree, so it must not run per evidence tensor."""
        eng = DeterministicInference(_make_chain_model())
        calls = []
        lookup = DeterministicInference._dtype
        monkeypatch.setattr(
            DeterministicInference, "_dtype", lambda self: calls.append(1) or lookup(self)
        )
        eng.query(query=["b"], evidence={"x": torch.randn(3, 4), "a": torch.ones(3, 2)})
        assert len(calls) == 1


# ===========================================================================
# 3c. A parametrization must keep every leading dimension
# ===========================================================================

class _LastStep(nn.Module):
    """Written for one batch axis: ``(B, T, D) -> (B, K)``, dropping ``T``."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 2)

    def forward(self, x):
        return self.lin(x[:, -1])


class TestCPDLeadingShape:
    @staticmethod
    def _model(head):
        x = ConceptVariable("x", type="continuous", size=4)
        c = ConceptVariable("c", type="binary", size=2)
        return BayesianNetwork(variables=[x, c], factors=[
            ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))}),
            ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization={"logits": head}, parents=[x]),
        ])

    @pytest.mark.parametrize("cls", [DeterministicInference, AncestralSamplingInference])
    def test_a_dropped_leading_dim_raises(self, cls):
        eng = cls(self._model(_LastStep()))
        with pytest.raises(ValueError, match=r"CPD of 'c' returned 'logits' with leading shape \(3,\)"):
            eng.query(query=["c"], evidence={"x": torch.randn(3, 7, 4)})

    def test_a_head_keeping_the_leading_dims_runs(self):
        eng = DeterministicInference(self._model(nn.Linear(4, 2)))
        out = eng.query(query=["c"], evidence={"x": torch.randn(3, 7, 4)})
        assert out.logits.shape == (3, 7, 2)


# ===========================================================================
# 4. Teacher forcing
# ===========================================================================

class TestTeacherForcing:
    def test_teacher_force_at_p_int_1(self):
        m = _make_simple_model()
        eng = DeterministicInference(m, p_int=1.0)
        B = 3
        gt_c = torch.ones(B, 2)
        out = eng.query(query={"c": gt_c}, evidence={"x": torch.randn(B, 4)})
        assert "c" in out.variables

    def test_teacher_force_no_error_at_p_int_0(self):
        m = _make_simple_model()
        eng = DeterministicInference(m, p_int=0.0)
        B = 3
        gt_c = torch.ones(B, 2)
        out = eng.query(query={"c": gt_c}, evidence={"x": torch.randn(B, 4)})
        assert "c" in out.variables

    @pytest.mark.parametrize("p_int", [0.5, 1.0])
    def test_the_targets_of_all_the_members_are_the_target_of_the_plate(self, p_int):
        m, x, g = _make_plate_model(), torch.randn(64, 4), torch.randint(0, 2, (64, 2)).float()
        engine, probs = DeterministicInference(m, p_int=p_int), []
        for targets in ({"g": g}, {"m2": g[:, 1:], "m1": g[:, :1]}):
            torch.manual_seed(0)
            probs.append(engine.query({**targets, "y": None}, {"x": x}).probs["y"])
        assert torch.equal(*probs)

    def test_the_target_of_a_member_leaves_the_others_predicted(self):
        m, x, m1 = _make_plate_model(), torch.randn(64, 4), torch.ones(64, 1)
        forced = DeterministicInference(m).query(["y"], {"x": x, "m1": m1}).probs["y"]
        free = DeterministicInference(m).query(["y"], {"x": x}).probs["y"]
        out = DeterministicInference(m, p_int=1.0).query({"m1": m1, "y": None}, {"x": x})
        assert torch.equal(out.probs["y"], forced)
        y = DeterministicInference(m, p_int=0.5).query({"m1": m1, "y": None}, {"x": x}).probs["y"]
        is_forced, is_free = (y == forced).flatten(), (y == free).flatten()
        assert (is_forced | is_free).all() and 0 < is_forced.sum() < 64

    def test_targets_for_a_plate_and_its_member_raise(self):
        engine = DeterministicInference(_make_plate_model(), p_int=1.0)
        with pytest.raises(ValueError, match="both the plate 'g' and its member 'm1'"):
            engine.query({"g": torch.ones(3, 2), "m1": torch.ones(3, 1)}, {"x": torch.randn(3, 4)})

    def test_target_and_evidence_on_members_of_a_categorical_plate(self):
        """With two batch dimensions."""
        x = ConceptVariable("x", type="continuous", size=4)
        g = ConceptVariable("g", members=["m1", "m2", "m3"], type="categorical", size=3)
        y = ConceptVariable("y", type="continuous", size=9)  # a copy of g
        engine = DeterministicInference(BayesianNetwork(variables=[x, g, y], factors=[
            ParametricCPD(x, Delta, parametrization={"value": FixedPrior(torch.zeros(4))}),
            ParametricCPD(g, dist.OneHotCategorical, parametrization={"logits": nn.Linear(4, 9)}, parents=[x]),
            ParametricCPD(y, Delta, parametrization={"value": nn.Identity()}, parents=[g]),
        ]), p_int=1.0)
        target, observed = torch.eye(3)[torch.randint(0, 3, (2, 5, 4))]
        out = engine.query({"m3": target, "g": None, "y": None}, {"x": torch.randn(5, 4, 4), "m1": observed})
        predicted = out.logits["m2"].tensor.softmax(-1)
        assert torch.allclose(out.value["y"].tensor, torch.cat([observed, predicted, target], -1))

    def test_a_query_without_targets_raises(self):
        m, x = _make_simple_model(), torch.randn(3, 4)
        engine = DeterministicInference(m, p_int=0.5)
        for query in (["c"], {"c": None}):
            with pytest.raises(ValueError, match="the query holds no target"):
                engine.query(query, {"x": x})
        DeterministicInference(m).query(["c"], {"x": x})


# ===========================================================================
# 5. AncestralSamplingInference — samples
# ===========================================================================

class TestAncestralQuerySamples:
    def test_returns_inference_output(self):
        m = _make_simple_model()
        eng = AncestralSamplingInference(m)
        out = eng.query(query=["c"], evidence={})
        assert isinstance(out, InferenceOutput)

    def test_samples_populated_in_ancestral_mode(self):
        m = _make_simple_model()
        eng = AncestralSamplingInference(m)
        out = eng.query(query=["c"], evidence={})
        assert out.samples is not None

    def test_samples_contain_queried_variable(self):
        m = _make_simple_model()
        eng = AncestralSamplingInference(m)
        out = eng.query(query=["c"], evidence={})
        assert "c" in out.samples

    def test_samples_shape(self):
        m = _make_simple_model()
        eng = AncestralSamplingInference(m)
        B = 4
        out = eng.query(query=["c"], evidence={"x": torch.randn(B, 4)})
        assert out.samples["c"].shape == (B, 2)

    def test_params_also_present_in_ancestral(self):
        m = _make_simple_model()
        eng = AncestralSamplingInference(m)
        out = eng.query(query=["c"], evidence={})
        assert "c" in out.variables


# ===========================================================================
# 6. Plate queries
# ===========================================================================

class TestPlateQueries:
    def test_query_plate_name(self):
        m = _make_plate_model()
        eng = DeterministicInference(m)
        B = 3
        out = eng.query(query=["g"], evidence={"x": torch.randn(B, 4)})
        assert "g" in out.variables
        assert out.probs["g"].shape == (B, 2)

    def test_query_member_name(self):
        m = _make_plate_model()
        eng = DeterministicInference(m)
        B = 3
        out = eng.query(query=["m1"], evidence={"x": torch.randn(B, 4)})
        assert "m1" in out.variables
        assert out.probs["m1"].shape == (B, 1)

    def test_query_both_members(self):
        m = _make_plate_model()
        eng = DeterministicInference(m)
        B = 3
        out = eng.query(query=["m1", "m2"], evidence={"x": torch.randn(B, 4)})
        assert "m1" in out.variables
        assert "m2" in out.variables

    def test_member_probs_shapes(self):
        m = _make_plate_model()
        eng = DeterministicInference(m)
        B = 2
        out2 = eng.query(query=["m1", "m2"], evidence={"x": torch.randn(B, 4)})
        assert out2.probs["m1"].shape == (B, 1)
        assert out2.probs["m2"].shape == (B, 1)

    def test_ancestral_samples_plate(self):
        m = _make_plate_model()
        eng = AncestralSamplingInference(m)
        B = 3
        out = eng.query(query=["g"], evidence={"x": torch.randn(B, 4)})
        assert "g" in out.samples

    def test_member_evidence_partial_observation(self):
        m = _make_plate_model()
        eng = DeterministicInference(m)
        B = 2
        m1_obs = torch.ones(B, 1)
        out = eng.query(query=["g"], evidence={"x": torch.randn(B, 4), "m1": m1_obs})
        assert "g" in out.variables


# ===========================================================================
# 7. Required variables memoization
# ===========================================================================

class TestRequiredVariablesMemoization:
    def test_cache_populated_after_first_call(self):
        m = _make_chain_model()
        eng = DeterministicInference(m)
        eng.query(query=["b"], evidence={})
        assert len(eng._required_cache) > 0

    def test_cache_hit_same_query(self):
        m = _make_chain_model()
        eng = DeterministicInference(m)
        eng.query(query=["b"], evidence={})
        first = dict(eng._required_cache)
        eng.query(query=["b"], evidence={})
        assert len(eng._required_cache) == len(first)

    def test_different_queries_separate_cache_entries(self):
        m = _make_chain_model()
        eng = DeterministicInference(m)
        eng.query(query=["a"], evidence={})
        eng.query(query=["b"], evidence={})
        assert len(eng._required_cache) == 2


# ===========================================================================
# 8. parallelize_levels
# ===========================================================================

class TestParallelizeLevels:
    def test_parallelize_levels_produces_same_shape(self):
        m = _make_chain_model()
        eng_seq = DeterministicInference(m, parallelize_levels=False)
        eng_par = DeterministicInference(m, parallelize_levels=True)
        B = 3
        ev = {"x": torch.randn(B, 4)}
        out_seq = eng_seq.query(query=["b"], evidence=ev)
        out_par = eng_par.query(query=["b"], evidence=ev)
        assert out_seq.probs["b"].shape == out_par.probs["b"].shape

    def test_parallelize_levels_flag_stored(self):
        m = _make_simple_model()
        eng = DeterministicInference(m, parallelize_levels=True)
        assert eng.parallelize_levels is True


# ===========================================================================
# 9. temperature_step() and temperature annealing
# ===========================================================================

class TestTemperatureAnnealing:
    def test_initial_temperature_default_one(self):
        m = _make_simple_model()
        eng = AncestralSamplingInference(m, initial_temperature=1.0)
        assert float(eng.temperature) == pytest.approx(1.0)

    def test_temperature_step_increments_in_ancestral(self):
        m = _make_simple_model()
        eng = AncestralSamplingInference(m, initial_temperature=2.0, annealing="exponential", annealing_rate=0.1)
        t0 = float(eng.temperature)
        eng.temperature_step()
        t1 = float(eng.temperature)
        assert t1 != t0

    def test_temperature_step_noop_in_deterministic(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        t0 = float(eng.temperature)
        eng.temperature_step()
        t1 = float(eng.temperature)
        assert t0 == pytest.approx(t1)


# ===========================================================================
# 10. InferenceOutput model_params alias
# ===========================================================================

class TestInferenceOutputAlias:
    def test_model_params_alias(self):
        m = _make_simple_model()
        eng = DeterministicInference(m)
        out = eng.query(query=["c"], evidence={})
        # model_params alias was removed; params is the canonical field
        assert hasattr(out, 'params')


# ===========================================================================
# Additional imports for rejection / importance sampling tests
# ===========================================================================

from torch_concepts.nn.modules.mid.inference.torch.rejection import RejectionSampling
from torch_concepts.nn.modules.mid.inference.torch.importance_sampling.importance_sampling import (
    ImportanceSampling,
    _soft_match,
)
from torch_concepts.nn.modules.mid.inference.torch.importance_sampling.mutilated_network import MutilatedNetworkProposal
from torch_concepts.nn.modules.mid.inference.torch.importance_sampling.base_proposal import BaseProposal, _stabilize_relaxed
from torch_concepts.distributions import Delta


# ---------------------------------------------------------------------------
# Bernoulli-only model factory (required by rejection / importance sampling)
# ---------------------------------------------------------------------------

def _make_bernoulli_model():
    """a (bernoulli root, size=1) -> b (bernoulli, size=1)."""
    a = ConceptVariable("a", type="binary", size=1)
    b = ConceptVariable("b", type="binary", size=1)
    cpd_a = ParametricCPD(variable=a, distribution=dist.Bernoulli, parametrization={"probs": FixedPrior(torch.tensor([0.5]))})
    cpd_b = ParametricCPD(variable=b, distribution=dist.Bernoulli, parametrization=nn.Sequential(nn.Linear(1, 1), nn.Sigmoid()), parents=[a])
    return BayesianNetwork(variables=[a, b], factors=[cpd_a, cpd_b])


def _make_mixed_model():
    """x (delta root, size=4) -> c (bernoulli, size=1).
    Delta is continuous — useful for testing that query/evidence must be discrete.
    """
    x = ConceptVariable("x", type="continuous", size=4)
    c = ConceptVariable("c", type="binary", size=1)
    cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
    cpd_c = ParametricCPD(variable=c, distribution=dist.Bernoulli, parametrization=nn.Sequential(nn.Linear(4, 1), nn.Sigmoid()), parents=[x])
    return BayesianNetwork(variables=[x, c], factors=[cpd_x, cpd_c])


# ===========================================================================
# 11. RejectionSampling — Construction
# ===========================================================================

class TestRejectionSamplingConstruction:
    def test_basic_construction(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=50)
        assert isinstance(eng, RejectionSampling)

    def test_n_samples_stored(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=100)
        assert eng.n_samples == 100

    def test_warn_low_acceptance_stored(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=50, warn_low_acceptance=0.05)
        assert eng.warn_low_acceptance == pytest.approx(0.05)

    def test_invalid_n_samples_raises(self):
        m = _make_bernoulli_model()
        with pytest.raises(ValueError, match="n_samples must be >= 1"):
            RejectionSampling(m, n_samples=0)

    def test_negative_n_samples_raises(self):
        m = _make_bernoulli_model()
        with pytest.raises(ValueError, match="n_samples must be >= 1"):
            RejectionSampling(m, n_samples=-5)

    def test_repr_contains_name(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=50)
        r = repr(eng)
        assert "RejectionSampling" in r

    def test_repr_contains_n_samples(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=77)
        r = repr(eng)
        assert "77" in r


# ===========================================================================
# 12. RejectionSampling — Query
# ===========================================================================

class TestRejectionSamplingQuery:
    def test_returns_inference_output(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=50)
        out = eng.query(query={"b": torch.tensor([[1.0]])}, evidence={})
        assert isinstance(out, InferenceOutput)

    def test_empty_query_estimates_the_sure_event(self):
        """P(empty event | e) is 1; the device must not be read off the (empty) query."""
        eng = RejectionSampling(_make_bernoulli_model(), n_samples=50)
        out = eng.query(query={}, evidence={"b": torch.tensor([[1.0]])})
        assert torch.allclose(out.probabilities, torch.ones(1))

    def test_probabilities_shape_single_row(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=50)
        out = eng.query(query={"b": torch.tensor([[1.0]])}, evidence={})
        assert out.probabilities.shape == (1,)

    def test_probabilities_shape_batch(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=50)
        B = 3
        out = eng.query(query={"b": torch.ones(B, 1)}, evidence={})
        assert out.probabilities.shape == (B,)

    def test_probabilities_in_valid_range(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=100)
        out = eng.query(query={"b": torch.tensor([[1.0]])}, evidence={})
        assert float(out.probabilities[0]) >= 0.0
        assert float(out.probabilities[0]) <= 1.0

    def test_query_with_evidence(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=100)
        # Query b=1 given a=1
        out = eng.query(
            query={"b": torch.tensor([[1.0]])},
            evidence={"a": torch.tensor([[1.0]])},
        )
        assert out.probabilities.shape == (1,)
        assert float(out.probabilities[0]) >= 0.0

    def test_query_evidence_none_treated_as_empty(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=50)
        # Passing evidence=None should not raise
        out = eng.query(query={"b": torch.tensor([[1.0]])}, evidence=None)
        assert out.probabilities.shape == (1,)

    def test_zero_prob_evidence_warns(self):
        """P(E=e) ≈ 0 when the evidence value can never be matched."""
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=30)
        # 999.0 can never match a Bernoulli sample (0 or 1)
        with pytest.warns(UserWarning, match=r"P\(E=e\) ≈ 0"):
            eng.query(
                query={"a": torch.tensor([[1.0]])},
                evidence={"b": torch.tensor([[999.0]])},
            )

    def test_low_acceptance_rate_warns(self):
        """Acceptance rate warning when very few samples match."""
        m = _make_bernoulli_model()
        # Use tiny n_samples and impossible query so almost no samples match
        eng = RejectionSampling(m, n_samples=10, warn_low_acceptance=1.0)
        with pytest.warns(UserWarning, match="low joint acceptance rate"):
            eng.query(
                query={"b": torch.tensor([[1.0]])},
                evidence={},
            )

    def test_draw_joint_indirectly(self):
        """_draw_joint is exercised whenever query() is called."""
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=50)
        out = eng.query(query={"a": torch.tensor([[1.0]])}, evidence={})
        assert out.probabilities.shape == (1,)

    def test_build_mask_indirectly(self):
        """_build_mask is exercised by multi-variable evidence."""
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=50)
        out = eng.query(
            query={"b": torch.ones(2, 1)},
            evidence={"a": torch.ones(2, 1)},
        )
        assert out.probabilities.shape == (2,)


# ===========================================================================
# 13. RejectionSampling — Validation
# ===========================================================================

class TestRejectionSamplingValidation:
    def test_non_dict_query_raises(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=10)
        with pytest.raises(ValueError, match="requires 'query' to be a dict"):
            eng.query(query=["b"], evidence={})

    def test_non_tensor_query_value_raises(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=10)
        with pytest.raises(ValueError, match="must be a Tensor"):
            eng.query(query={"b": [[1.0]]}, evidence={})

    def test_non_tensor_evidence_value_raises(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=10)
        with pytest.raises(ValueError, match="must be a Tensor"):
            eng.query(query={"b": torch.tensor([[1.0]])}, evidence={"a": 1.0})

    def test_missing_batch_dim_raises(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=10)
        with pytest.raises(ValueError, match="leading batch dimension"):
            eng.query(query={"b": torch.tensor([1.0])}, evidence={})

    def test_mismatched_batch_sizes_raises(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=10)
        with pytest.raises(ValueError, match="mismatched leading"):
            eng.query(
                query={"b": torch.ones(2, 1)},
                evidence={"a": torch.ones(3, 1)},
            )

    def test_unknown_variable_raises(self):
        m = _make_bernoulli_model()
        eng = RejectionSampling(m, n_samples=10)
        with pytest.raises(ValueError, match="unknown variable names"):
            eng.query(query={"z_unknown": torch.tensor([[1.0]])}, evidence={})

    def test_continuous_query_variable_raises(self):
        """Delta is continuous — querying it should raise ValueError."""
        m = _make_mixed_model()
        eng = RejectionSampling(m, n_samples=10)
        with pytest.raises(ValueError, match="not discrete"):
            eng.query(
                query={"x": torch.zeros(1, 4)},
                evidence={},
            )

    def test_continuous_root_evidence_is_clamped(self):
        """Continuous evidence on a root is clamped into the draw, not matched."""
        m = _make_mixed_model()
        eng = RejectionSampling(m, n_samples=10)
        out = eng.query(
            query={"c": torch.tensor([[1.0]])},
            evidence={"x": torch.randn(1, 4)},
        )
        assert out.probabilities.shape == (1,)
        assert 0.0 <= float(out.probabilities[0]) <= 1.0

    def test_continuous_nonroot_evidence_raises(self):
        """Continuous evidence below the roots would be matched exactly: it raises."""
        a = ConceptVariable("a", type="binary", size=1)
        x = ConceptVariable("x", type="continuous", size=4)
        cpd_a = ParametricCPD(variable=a, distribution=dist.Bernoulli, parametrization={"probs": FixedPrior(torch.tensor([0.5]))})
        cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": nn.Linear(1, 4)}, parents=[a])
        m = BayesianNetwork(variables=[a, x], factors=[cpd_a, cpd_x])
        eng = RejectionSampling(m, n_samples=10)
        with pytest.raises(ValueError, match="non-root evidence variable 'x'.*not discrete"):
            eng.query(
                query={"a": torch.tensor([[1.0]])},
                evidence={"x": torch.zeros(1, 4)},
            )


# ===========================================================================
# 14. ImportanceSampling — Construction
# ===========================================================================

class TestImportanceSamplingConstruction:
    def test_basic_construction(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=50)
        assert isinstance(eng, ImportanceSampling)

    def test_n_samples_stored(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=75)
        assert eng.n_samples == 75

    def test_warn_low_ess_stored(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=50, warn_low_ess=0.05)
        assert eng.warn_low_ess == pytest.approx(0.05)

    def test_invalid_n_samples_raises(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        with pytest.raises(ValueError, match="n_samples must be >= 1"):
            ImportanceSampling(m, proposal=proposal, n_samples=0)

    def test_invalid_proposal_type_raises(self):
        m = _make_bernoulli_model()
        with pytest.raises(TypeError, match="BaseProposal subclass"):
            ImportanceSampling(m, proposal="not_a_proposal", n_samples=50)

    def test_repr_contains_name(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=50)
        r = repr(eng)
        assert "ImportanceSampling" in r

    def test_repr_contains_n_samples(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=66)
        r = repr(eng)
        assert "66" in r

    def test_initial_temperature_stored(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=50, initial_temperature=2.0)
        assert eng.initial_temperature == pytest.approx(2.0)

    def test_temperature_buffer_initial(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=50, initial_temperature=3.0)
        assert float(eng.temperature) == pytest.approx(3.0)


# ===========================================================================
# 15. ImportanceSampling — Query
# ===========================================================================

class TestImportanceSamplingQuery:
    def test_evidence_on_a_relaxed_cpd_is_scored_with_the_exact_family(self):
        def probability(family, **kwargs):
            a, b = ConceptVariable("a", type="binary"), ConceptVariable("b", type="binary")
            pgm = BayesianNetwork(variables=[a, b], factors=[
                ParametricCPD(a, dist.Bernoulli, {"probs": FixedPrior(torch.tensor([0.3]))}),
                ParametricCPD(b, family, {"probs": nn.Threshold(0.5, 0.2)}, parents=[a], **kwargs),
            ])
            torch.manual_seed(0)
            engine = ImportanceSampling(pgm, proposal=MutilatedNetworkProposal(pgm), n_samples=50)
            return engine.query({"a": torch.ones(1, 1)}, {"b": torch.zeros(1, 1)}).probabilities

        relaxed = probability(dist.RelaxedBernoulli, dist_kwargs={"temperature": torch.tensor(0.5)})
        assert torch.equal(relaxed, probability(dist.Bernoulli))

    def test_returns_inference_output(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=50)
        out = eng.query(query={"b": torch.tensor([[1.0]])}, evidence={})
        assert isinstance(out, InferenceOutput)

    def test_probabilities_shape_single_row(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=50)
        out = eng.query(query={"b": torch.tensor([[1.0]])}, evidence={})
        assert out.probabilities.shape == (1,)

    def test_probabilities_shape_batch(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=50)
        B = 3
        out = eng.query(query={"b": torch.ones(B, 1)}, evidence={})
        assert out.probabilities.shape == (B,)

    def test_probabilities_in_valid_range(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=100)
        out = eng.query(query={"b": torch.tensor([[1.0]])}, evidence={})
        p = float(out.probabilities[0])
        assert p >= 0.0
        assert p <= 1.0

    def test_step_advances_temperature(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(
            m, proposal=proposal, n_samples=50,
            initial_temperature=2.0, annealing="exponential", annealing_rate=0.5,
        )
        eng.train()
        t0 = float(eng.temperature)
        eng.temperature_step()
        t1 = float(eng.temperature)
        assert t1 != t0

    def test_step_increments_counter(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=50)
        eng.train()
        assert eng._step == 0
        eng.temperature_step()
        assert eng._step == 1

    def test_query_evidence_none_treated_as_empty(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=50)
        out = eng.query(query={"b": torch.tensor([[1.0]])}, evidence=None)
        assert out.probabilities.shape == (1,)

    def test_warn_ess_low(self):
        """_warn_ess fires when the ESS threshold exceeds n_samples."""
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        # warn_low_ess=2.0 means threshold = 2 * n_samples which always exceeds
        # the actual ESS (at most n_samples), so the warning is always emitted.
        eng = ImportanceSampling(m, proposal=proposal, n_samples=10, warn_low_ess=2.0)
        with pytest.warns(UserWarning, match="low effective sample size"):
            eng.query(query={"b": torch.tensor([[1.0]])}, evidence={})


# ===========================================================================
# 16. ImportanceSampling — Validation
# ===========================================================================

class TestImportanceSamplingValidation:
    def test_empty_query_raises(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=10)
        with pytest.raises(ValueError, match="non-empty"):
            eng.query(query={}, evidence={})

    def test_non_dict_query_raises(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=10)
        with pytest.raises(ValueError, match="non-empty"):
            eng.query(query=None, evidence={})

    def test_non_tensor_query_value_raises(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=10)
        with pytest.raises(ValueError, match="must be a Tensor"):
            eng.query(query={"b": [[1.0]]}, evidence={})

    def test_non_tensor_evidence_value_raises(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=10)
        with pytest.raises(ValueError, match="must be a Tensor"):
            eng.query(
                query={"b": torch.tensor([[1.0]])},
                evidence={"a": 1.0},
            )

    def test_overlap_query_evidence_raises(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=10)
        with pytest.raises(ValueError, match="appear in both query and evidence"):
            eng.query(
                query={"b": torch.tensor([[1.0]])},
                evidence={"b": torch.tensor([[1.0]])},
            )

    def test_missing_batch_dim_raises(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=10)
        with pytest.raises(ValueError, match="leading batch dimension"):
            eng.query(query={"b": torch.tensor([1.0])}, evidence={})

    def test_mismatched_batch_sizes_raises(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=10)
        with pytest.raises(ValueError, match="mismatched leading"):
            eng.query(
                query={"b": torch.ones(2, 1)},
                evidence={"a": torch.ones(3, 1)},
            )

    def test_unknown_variable_raises(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=10)
        with pytest.raises(ValueError, match="unknown variable names"):
            eng.query(
                query={"z_unknown": torch.tensor([[1.0]])},
                evidence={},
            )

    def test_continuous_query_variable_raises(self):
        """Querying a continuous (Delta) variable should raise ValueError."""
        m = _make_mixed_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=10)
        with pytest.raises(ValueError, match="not discrete"):
            eng.query(
                query={"x": torch.zeros(1, 4)},
                evidence={},
            )


# ===========================================================================
# 17. MutilatedNetworkProposal
# ===========================================================================

class TestMutilatedNetworkProposal:
    def test_construction(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        assert isinstance(proposal, MutilatedNetworkProposal)
        assert isinstance(proposal, BaseProposal)

    def test_pgm_property(self):
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        assert proposal.pgm is m

    def test_propose_root_variable(self):
        """propose() for a root variable broadcasts params to batch_size."""
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        var_a = m.variables["a"]
        cpd_a = m.factors["a"]
        batch_size = 4
        temperature = torch.tensor(1.0)
        params = proposal.propose(
            variable=var_a,
            parent_values={},
            evidence={},
            batch_size=batch_size,
            temperature=temperature,
            layer_kwargs={},
        )
        assert "probs" in params
        assert params["probs"].shape[0] == batch_size

    def test_propose_non_root_variable(self):
        """propose() for a non-root variable uses parent values."""
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        var_b = m.variables["b"]
        batch_size = 3
        temperature = torch.tensor(1.0)
        # Provide parent values for a (size=1)
        parent_vals = {"a": torch.full((batch_size, 1), 0.5)}
        params = proposal.propose(
            variable=var_b,
            parent_values=parent_vals,
            evidence={},
            batch_size=batch_size,
            temperature=temperature,
            layer_kwargs={},
        )
        assert "probs" in params
        assert params["probs"].shape[0] == batch_size

    def test_sample_via_importance_sampling(self):
        """BaseProposal.sample() is exercised through an IS query call."""
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        eng = ImportanceSampling(m, proposal=proposal, n_samples=20)
        out = eng.query(query={"b": torch.tensor([[1.0]])}, evidence={})
        assert out.probabilities.shape == (1,)

    def test_no_learnable_parameters(self):
        """MutilatedNetworkProposal has no parameters of its own."""
        m = _make_bernoulli_model()
        proposal = MutilatedNetworkProposal(m)
        assert list(proposal.parameters()) == []


# ===========================================================================
# 18. _stabilize_relaxed
# ===========================================================================

class TestStabilizeRelaxed:
    def test_bernoulli_clamps_to_eps(self):
        """Values at 0 / 1 should be nudged inward."""
        sample = torch.tensor([[0.0, 1.0]])  # at the boundary
        out = _stabilize_relaxed(dist.Bernoulli, sample, eps=1e-6)
        assert (out > 0).all()
        assert (out < 1).all()

    def test_bernoulli_interior_unchanged(self):
        """Values strictly inside (0, 1) should not move."""
        sample = torch.tensor([[0.3, 0.7]])
        out = _stabilize_relaxed(dist.Bernoulli, sample, eps=1e-6)
        assert torch.allclose(out, sample)

    def test_onehot_clamps_and_renorms(self):
        """A one-hot sample with a near-zero entry should be renormalised."""
        sample = torch.tensor([[0.0, 0.0, 1.0]])  # two zeros
        out = _stabilize_relaxed(dist.OneHotCategorical, sample, eps=1e-6)
        # All entries must be positive
        assert (out > 0).all()
        # Must sum to 1 along the last dim
        assert torch.allclose(out.sum(dim=-1), torch.ones(out.shape[:-1]))

    def test_continuous_passthrough(self):
        """A Delta (continuous) draw should pass through untouched."""
        sample = torch.tensor([[1.5, -2.0, 0.0]])
        out = _stabilize_relaxed(Delta, sample)
        assert torch.allclose(out, sample)


# ===========================================================================
# 18b. Plate-member soundness of the estimator's internals
# ===========================================================================

class TestSoftMatchOnPlates:
    """``_soft_match`` must *multiply* the per-member matches, not sum them.

    The event of a k-member plate is flat ``(k * width)``, so contracting it
    whole sums the per-member inner products — which reports a "probability" of
    up to ``k`` on a full match, and a spurious ``1.0`` when only one member
    agrees.
    """

    @staticmethod
    def _plate():
        return ConceptVariable(
            "g", members=["m1", "m2", "m3"],
            type="categorical", size=4,
        )

    @staticmethod
    def _onehot(classes):
        """(N, B, 12) with each member one-hot on its given class."""
        t = torch.zeros(2, 5, 12)
        for m, c in enumerate(classes):
            t[..., m * 4 + c] = 1.0
        return t

    def test_full_match_is_one(self):
        g, target = self._plate(), self._onehot([1, 1, 1])
        m = _soft_match(g, target.clone(), target)
        assert torch.allclose(m, torch.ones_like(m)), m
        assert (m <= 1.0).all()

    def test_partial_match_is_zero(self):
        """One member agreeing out of three is not a match at all."""
        g, target = self._plate(), self._onehot([1, 1, 1])
        sample = self._onehot([1, 2, 3])
        m = _soft_match(g, sample, target)
        assert torch.allclose(m, torch.zeros_like(m)), m

    def test_never_exceeds_one(self):
        """The property the sum-contraction violated: it is a probability."""
        torch.manual_seed(0)
        g = self._plate()
        sample = torch.softmax(torch.randn(2, 5, 3, 4), dim=-1).reshape(2, 5, 12)
        m = _soft_match(g, sample, self._onehot([0, 2, 3]))
        assert ((m >= 0.0) & (m <= 1.0)).all(), m

    def test_non_plate_is_unchanged(self):
        """A single-member variable still contracts its one class axis."""
        v = ConceptVariable("v", type="categorical", size=4)
        target = torch.zeros(2, 5, 4)
        target[..., 2] = 1.0
        assert torch.allclose(_soft_match(v, target.clone(), target), torch.ones(2, 5))


class TestStabilizeRelaxedOnPlates:
    """``_stabilize_relaxed`` renormalises *each member's* simplex.

    It is handed the draw in member layout ``(*leading, n_members, width)``, so
    the last axis is one member's simplex. Applied to a flat event it would
    drive every member's mass to ``1/k`` and throw ``log q`` off by tens of nats.
    """

    def test_each_member_sums_to_one(self):
        torch.manual_seed(1)
        sample = torch.softmax(torch.randn(7, 3, 4), dim=-1)  # 3 members x 4 states
        out = _stabilize_relaxed(dist.OneHotCategorical, sample)
        assert out.shape == (7, 3, 4)
        assert torch.allclose(out.sum(dim=-1), torch.ones(7, 3), atol=1e-6)

    def test_boundary_draw_stays_finite(self):
        """The reason the function exists: an exact 0 would make log_prob -inf."""
        sample = torch.zeros(4, 2, 3)  # 2 members x 3 states, each exactly one-hot
        sample[..., 0] = 1.0
        out = _stabilize_relaxed(dist.OneHotCategorical, sample)
        assert (out > 0).all()
        assert torch.allclose(out.sum(dim=-1), torch.ones(4, 2), atol=1e-6)


# ===========================================================================
# 11. BaseInference — direct tests
# ===========================================================================

from torch_concepts.nn.modules.mid.inference.base import BaseInference


class _ConcreteInference(BaseInference):
    """Minimal concrete subclass for testing BaseInference directly."""
    def query(self, query, evidence):
        return InferenceOutput()


class TestBaseInferenceDirect:
    def test_construction_stores_pgm(self):
        m = _make_simple_model()
        eng = _ConcreteInference(m)
        assert eng.pgm is m

    def test_validate_containers_unknown_query(self):
        m = _make_simple_model()
        eng = _ConcreteInference(m)
        with pytest.raises(ValueError, match="unknown query names"):
            eng._validate_containers({"unknown_var": torch.randn(2, 4)}, {})

    def test_validate_containers_unknown_evidence(self):
        m = _make_simple_model()
        eng = _ConcreteInference(m)
        with pytest.raises(ValueError, match="unknown evidence names"):
            eng._validate_containers({}, {"unknown_var": torch.randn(2, 4)})

    def test_validate_containers_non_tensor_evidence(self):
        m = _make_simple_model()
        eng = _ConcreteInference(m)
        with pytest.raises(ValueError, match="must be a Tensor"):
            eng._validate_containers({}, {"x": [1.0, 2.0]})

    def test_validate_containers_nothing_to_do(self):
        m = _make_simple_model()
        eng = _ConcreteInference(m)
        with pytest.raises(ValueError, match="nothing to do"):
            eng._validate_containers({}, {})

    def test_validate_containers_mismatched_batch_sizes(self):
        m = _make_chain_model()
        eng = _ConcreteInference(m)
        with pytest.raises(ValueError, match="mismatched leading"):
            eng._validate_containers(
                {"a": torch.randn(2, 2)},
                {"x": torch.randn(3, 4)}
            )

    def test_normalize_query_list(self):
        result = BaseInference._normalize_query(["x", "c"])
        assert result == {"x": None, "c": None}

    def test_normalize_query_dict(self):
        d = {"x": torch.randn(2, 4), "c": None}
        result = BaseInference._normalize_query(d)
        assert result is d

    def test_call_delegates_to_query(self):
        m = _make_simple_model()
        eng = _ConcreteInference(m)
        out = eng(query=["c"], evidence={})
        assert isinstance(out, InferenceOutput)

    def test_format_repr(self):
        m = _make_simple_model()
        eng = _ConcreteInference(m)
        r = repr(eng)
        assert "_ConcreteInference" in r

    def test_format_repr_with_fields(self):
        m = _make_simple_model()
        eng = _ConcreteInference(m)
        r = eng._format_repr(n_samples=100, annealing="constant")
        assert "n_samples=100" in r
        assert "annealing='constant'" in r

    def test_warn_on_root_with_input_requirement(self):
        """BaseInference warns when a root CPD's parametrization takes inputs."""
        import warnings
        # _make_simple_model has x with FixedPrior(no input) — no warning
        m = _make_simple_model()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _ConcreteInference(m)
        # FixedPrior forward() takes no args → no warning expected
        assert not any("root variables" in str(wi.message) for wi in w)


# ===========================================================================
# 12. make_temperature_schedule and build_distribution utility tests
# ===========================================================================

from torch_concepts.nn.modules.mid.inference.utils import (
    make_temperature_schedule,
)
from torch_concepts.nn.modules.mid.inference.torch.utils import (
    build_relaxed_distribution,
    propagated_value,
)


class TestMakeTemperatureSchedule:
    def test_callable_schedule(self):
        """A callable is returned unchanged."""
        fn = lambda step: 1.0 / (1 + step)
        schedule = make_temperature_schedule(1.0, fn, 0.0)
        assert schedule is fn

    def test_linear_schedule_decreases(self):
        schedule = make_temperature_schedule(2.0, "linear", 0.1)
        assert schedule(0) == pytest.approx(2.0)
        assert schedule(5) < 2.0

    def test_linear_schedule_floor(self):
        """Linear schedule floors at 1e-6."""
        schedule = make_temperature_schedule(1.0, "linear", 10.0)
        assert schedule(100) == pytest.approx(1e-6)

    def test_unknown_annealing_raises(self):
        with pytest.raises(ValueError, match="Unknown annealing schedule"):
            make_temperature_schedule(1.0, "cosine", 0.1)

    def test_exponential_schedule_returns_callable(self):
        schedule = make_temperature_schedule(1.0, "exponential", 0.1)
        assert callable(schedule)
        assert schedule(0) == pytest.approx(1.0)
        assert schedule(10) < 1.0

    @pytest.mark.parametrize("annealing, rate", [("exponential", 0.5), ("linear", 0.5)])
    def test_decay_settles_on_the_final_temperature(self, annealing, rate):
        """Both decays reach a floor and stay there, rather than sliding to zero."""
        schedule = make_temperature_schedule(2.0, annealing, rate, final_temperature=0.1)
        assert schedule(0) == pytest.approx(2.0)
        assert 0.1 < schedule(2) < 2.0                 # still decaying
        assert schedule(500) == pytest.approx(0.1)     # settled
        assert schedule(10_000) == pytest.approx(0.1)  # and stays

    def test_a_callable_schedule_is_not_floored(self):
        """A user-supplied schedule owns its own floor."""
        schedule = make_temperature_schedule(1.0, lambda s: 1e-9, 0.0, final_temperature=0.5)
        assert schedule(3) == pytest.approx(1e-9)

    def test_constant_schedule(self):
        schedule = make_temperature_schedule(0.5, "constant", 0.0)
        assert schedule(0) == pytest.approx(0.5)
        assert schedule(100) == pytest.approx(0.5)


class TestVariableAsEvent:
    """``Variable.as_event`` reads a value in whatever layout it arrives in and
    returns it in event layout — the replacement for the old free function
    ``reshape_value_to_event``."""

    def test_flat_input_reshaped_to_event(self):
        v = ConceptVariable("c", type="continuous", shape=(2, 3))
        assert v.as_event(torch.randn(4, 6)).shape == (4, 2, 3)

    def test_already_event_shaped_passthrough(self):
        """Input already laid out as (*batch, *event) keeps its shape."""
        v = ConceptVariable("c", type="continuous", shape=(2, 3))
        value = torch.randn(4, 2, 3)
        out = v.as_event(value)
        assert out.shape == (4, 2, 3)
        assert torch.equal(out, value)

    def test_multiple_leading_batch_dims_flat(self):
        """A flat (B, T, size) input is expanded to (B, T, *event)."""
        v = ConceptVariable("c", type="continuous", shape=(2, 3))
        assert v.as_event(torch.randn(4, 5, 6)).shape == (4, 5, 2, 3)

    def test_multiple_leading_batch_dims_already_event_shaped(self):
        v = ConceptVariable("c", type="continuous", shape=(2, 3))
        value = torch.randn(4, 5, 2, 3)
        out = v.as_event(value)
        assert out.shape == (4, 5, 2, 3)
        assert torch.equal(out, value)

    def test_single_dim_event_flat_batch(self):
        v = ConceptVariable("c", type="continuous", size=4)
        assert v.as_event(torch.randn(3, 4)).shape == (3, 4)

    def test_no_leading_dims(self):
        """An unbatched value is read just as well as a batched one."""
        v = ConceptVariable("c", type="continuous", shape=(2, 3))
        assert v.as_event(torch.randn(6)).shape == (2, 3)


# ===========================================================================
# 19. build_relaxed_distribution — relaxed-family CPDs
# ===========================================================================

def _cpd(family, type, size=2, members=None, parametrization=None):
    """A CPD of ``family`` over a fresh variable."""
    v = ConceptVariable("v", type=type, size=size, members=members)
    return ParametricCPD(v, family, parametrization or nn.Identity())


class TestBuildRelaxedDistribution:
    _T = torch.tensor(0.5)

    def test_bernoulli_returns_independent(self):
        cpd = _cpd(dist.Bernoulli, "binary")
        d = build_relaxed_distribution(cpd, {"probs": torch.full((1, 2), 0.5)}, self._T)
        assert isinstance(d, dist.Independent)

    def test_relaxed_bernoulli_declared_returns_independent(self):
        """A RelaxedBernoulli CPD yields the same surrogate."""
        cpd = _cpd(dist.RelaxedBernoulli, "binary")
        d = build_relaxed_distribution(cpd, {"probs": torch.full((1, 2), 0.5)}, self._T)
        assert isinstance(d, dist.Independent)

    def test_onehot_categorical_returns_relaxed_onehot(self):
        cpd = _cpd(dist.OneHotCategorical, "categorical", size=3)
        d = build_relaxed_distribution(cpd, {"probs": torch.ones(1, 3) / 3}, self._T)
        # Built per member, then reinterpreted as one event.
        assert isinstance(d, dist.Independent)
        assert isinstance(d.base_dist, dist.RelaxedOneHotCategorical)

    def test_relaxed_onehot_declared_returns_relaxed_onehot(self):
        """A RelaxedOneHotCategorical CPD resolves to the same family."""
        cpd = _cpd(dist.RelaxedOneHotCategorical, "categorical", size=3)
        d = build_relaxed_distribution(cpd, {"probs": torch.ones(1, 3) / 3}, self._T)
        assert isinstance(d, dist.Independent)
        assert isinstance(d.base_dist, dist.RelaxedOneHotCategorical)

    def test_rsample_differentiable_bernoulli(self):
        cpd = _cpd(dist.Bernoulli, "binary")
        probs = torch.full((1, 2), 0.5, requires_grad=True)
        d = build_relaxed_distribution(cpd, {"probs": probs}, self._T)
        s = d.rsample()
        s.sum().backward()
        assert probs.grad is not None

    def test_rsample_differentiable_relaxed_bernoulli(self):
        cpd = _cpd(dist.RelaxedBernoulli, "binary")
        probs = torch.full((1, 2), 0.5, requires_grad=True)
        d = build_relaxed_distribution(cpd, {"probs": probs}, self._T)
        s = d.rsample()
        s.sum().backward()
        assert probs.grad is not None

    def test_categorical_plate_splits_per_member(self):
        """A k-member categorical plate is k independent relaxed simplices, not
        one over the flattened ``k * member_size`` classes."""
        cpd = _cpd(dist.OneHotCategorical, "categorical", size=3, members=["m1", "m2"])
        d = build_relaxed_distribution(cpd, {"logits": torch.zeros(1, 6)}, self._T)
        s = d.rsample()
        assert s.shape == (1, 2, 3)  # member layout: one simplex per member
        # Each member's block is its own simplex (sums to 1); a single 6-way
        # distribution would make the *whole* row sum to 1 instead.
        assert torch.allclose(s.sum(-1), torch.ones(1, 2), atol=1e-4)


# ===========================================================================
# 20. propagated_value — relaxed families resolve via their DistributionSpec
# ===========================================================================

class TestPropagatedValue:
    def test_flat_categorical_plate_params_raise(self):
        """An engine's output is flat; activating it would take one softmax over
        every member's classes, so it is rejected rather than silently mixed."""
        cpd = _cpd(dist.OneHotCategorical, "categorical", size=3, members=["a", "b"])
        with pytest.raises(ValueError, match="member layout"):
            propagated_value(cpd, {"logits": torch.randn(4, 6)}, activate=True)

    def test_bernoulli_probs(self):
        p = torch.tensor([[0.3, 0.7]])
        assert torch.allclose(propagated_value(_cpd(dist.Bernoulli, "binary"), {"probs": p}), p)

    def test_bernoulli_logits_fallback(self):
        lg = torch.zeros(1, 2)
        assert torch.allclose(propagated_value(_cpd(dist.Bernoulli, "binary"), {"logits": lg}), lg)

    def test_relaxed_bernoulli_probs(self):
        """RelaxedBernoulli's spec has primary_param="probs"."""
        p = torch.tensor([[0.4, 0.6]])
        cpd = _cpd(dist.RelaxedBernoulli, "binary")
        assert torch.allclose(propagated_value(cpd, {"probs": p}), p)

    def test_relaxed_onehot_probs(self):
        """RelaxedOneHotCategorical's spec has primary_param="probs"."""
        p = torch.ones(1, 3) / 3
        cpd = _cpd(dist.RelaxedOneHotCategorical, "categorical", size=3)
        assert torch.allclose(propagated_value(cpd, {"probs": p}), p)

    def test_normal_loc(self):
        loc = torch.zeros(1, 2)
        cpd = _cpd(dist.Normal, "continuous", parametrization={"loc": nn.Identity(), "scale": nn.Identity()})
        assert torch.allclose(propagated_value(cpd, {"loc": loc}), loc)

    def test_missing_param_raises(self):
        cpd = _cpd(dist.Normal, "continuous", parametrization={"loc": nn.Identity(), "scale": nn.Identity()})
        with pytest.raises(ValueError, match="cannot propagate a value"):
            propagated_value(cpd, {"scale": torch.ones(1, 2)})

    def test_categorical_plate_logits_normalise_per_member(self):
        """Activating logits uses the plate-aware softmax, not a flat one."""
        cpd = _cpd(dist.OneHotCategorical, "categorical", size=3, members=["a", "b"])
        # Parameters arrive in member layout, as every CPD reports them.
        logits = cpd.variable.to_member(torch.randn(4, 6), "logits")
        probs = propagated_value(cpd, {"logits": logits}, activate=True)
        assert probs.shape == (4, 2, 3)
        assert torch.allclose(probs.sum(-1), torch.ones(4, 2))


# ===========================================================================
# Variable-first params access (ParamsDict)
# ===========================================================================

class TestVariableFirstParams:
    """``out.params[<variable>]`` returns ``{quantity: view}`` for that variable."""

    def _mixed_model(self):
        """x (delta) -> g (plate: [m1, m2], bernoulli) + n (normal) -> y."""
        x = ConceptVariable("x", type="continuous", size=4)
        g = ConceptVariable("g", members=["m1", "m2"], type="binary")
        n = ConceptVariable("n", type="continuous", size=3)
        y = ConceptVariable("y", type="binary", size=1)
        return BayesianNetwork(
            variables=[x, g, n, y],
            factors=[
                ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))}),
                ParametricCPD(variable=g, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(4, 2)}, parents=[x]),
                ParametricCPD(variable=n, distribution=dist.Normal, parametrization={
                    "loc": nn.Linear(4, 3),
                    "scale": nn.Sequential(nn.Linear(4, 3), nn.Softplus()),
                }, parents=[x]),
                ParametricCPD(variable=y, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(5, 1)}, parents=[g, n]),
            ],
        )

    def test_member_label_returns_quantity_views(self):
        out = DeterministicInference(self._mixed_model()).query(
            query=["g", "n", "y"], evidence={"x": torch.zeros(4, 4)})
        p = out.params["m1"]
        assert set(p) == {"logits"}
        assert torch.equal(p["logits"].tensor, out.logits["m1"].tensor)

    def test_multi_quantity_variable(self):
        out = DeterministicInference(self._mixed_model()).query(
            query=["n"], evidence={"x": torch.zeros(4, 4)})
        p = out.params["n"]
        assert set(p) == {"loc", "scale"}
        assert p["loc"].shape == (4, 3)

    def test_plate_name_spans_members(self):
        out = DeterministicInference(self._mixed_model()).query(
            query=["g"], evidence={"x": torch.zeros(4, 4)})
        assert out.params["g"]["logits"].shape == (4, 2)

    def test_views_share_storage(self):
        out = DeterministicInference(self._mixed_model()).query(
            query=["g", "y"], evidence={"x": torch.zeros(4, 4)})
        view = out.params["m1"]["logits"].tensor
        whole = out.logits.tensor
        assert view.untyped_storage().data_ptr() == whole.untyped_storage().data_ptr()

    def test_quantity_first_and_dict_semantics_unchanged(self):
        out = DeterministicInference(self._mixed_model()).query(
            query=["g", "y"], evidence={"x": torch.zeros(4, 4)})
        assert out.params["logits"] is out.logits
        assert "logits" in out.params and "m1" not in out.params
        assert tuple(out.quantities) == tuple(out.params)

    def test_unknown_key_raises(self):
        out = DeterministicInference(self._mixed_model()).query(
            query=["y"], evidence={"x": torch.zeros(4, 4)})
        with pytest.raises(KeyError, match="neither a reported quantity"):
            out.params["nope"]

    def test_leading_dims(self):
        out = DeterministicInference(self._mixed_model()).query(
            query=["g"], evidence={"x": torch.zeros(2, 4, 4)})
        assert out.params["m2"]["logits"].shape == (2, 4, 1)


class TestActivationOverride:
    @staticmethod
    def _model():
        """x (delta) -> a (bernoulli, logits) -> b (bernoulli)."""
        x = ConceptVariable("x", type="continuous", size=4)
        a = ConceptVariable("a", type="binary", size=2)
        b = ConceptVariable("b", type="binary", size=1)
        cpd_x = ParametricCPD(variable=x, distribution=Delta, parametrization={"value": FixedPrior(torch.zeros(4))})
        cpd_a = ParametricCPD(variable=a, distribution=dist.Bernoulli, parametrization={"logits": nn.Linear(4, 2)}, parents=[x])
        cpd_b = ParametricCPD(variable=b, distribution=dist.Bernoulli, parametrization=nn.Sequential(nn.Linear(2, 1), nn.Sigmoid()), parents=[a])
        return BayesianNetwork(variables=[x, a, b], factors=[cpd_x, cpd_a, cpd_b])

    def test_warns_with_default(self):
        with pytest.warns(UserWarning, match=r"Bernoulli -> Sigmoid\(\)"):
            DeterministicInference(self._model())

    def test_override_used_and_silent(self, recwarn):
        m = self._model()
        seen = []
        eng = DeterministicInference(m, activations={"a": lambda t: seen.append(t) or torch.zeros_like(t)})
        assert not any("activated internally" in str(w.message) for w in recwarn)
        eng.query(query=["b"], evidence={"x": torch.randn(3, 4)})
        assert seen
