"""DynamicBayesianNetwork: ``previous()``, the unrolled network, the DBN as
the network of steps 0 and 1, and the errors of a malformed model.

The model has a window ``x`` at step 0 only; a plate ``c``, a hidden state ``h``
and a binary ``y`` at every step, with one CPD of ``y`` in both lists; and a
plate ``u`` from step 1 on. A binary plate ``z``, with an observation ``o`` at
every step, runs the engines that unpack the plates.
"""
import pytest
import torch
import torch.distributions as dist
import torch.nn as nn

from torch_concepts.distributions import Delta
from torch_concepts.nn import (
    BayesianNetwork, BeliefPropagation, ConceptVariable, DeterministicInference, DoIntervention,
    DynamicBayesianNetwork, EmbeddingVariable, FixedPrior, LearnablePrior, ParametricCPD,
    PgmpyVariableElimination, UnrolledInference, intervention, plot_pgm,
)


def _plate(name):
    return ConceptVariable(name, members=[f"{name}_a", f"{name}_b"], type="continuous")


def _cpd(variable, *parents):
    """A FixedPrior at a root, a linear map of the parents otherwise."""
    if not parents:
        return ParametricCPD(variable, Delta, parametrization=FixedPrior(torch.zeros(variable.size)))
    size = sum(p.size for p in parents)
    return ParametricCPD(variable, Delta, parents=list(parents), parametrization=nn.Linear(size, variable.size))


def _model():
    torch.manual_seed(0)
    x = EmbeddingVariable("x", size=3)
    c, u = _plate("c"), _plate("u")
    h = EmbeddingVariable("h", size=2)
    y = ConceptVariable("y", type="binary")
    head = ParametricCPD(y, dist.Bernoulli, parents=[c], parametrization={"logits": nn.Linear(2, 1)})
    return DynamicBayesianNetwork(
        variables=[x, c, h, y, u],
        initial=[_cpd(x), _cpd(c, x), _cpd(h, x, c), head],
        transition=[_cpd(u, c.previous()), _cpd(c, c.previous(), u),
                    _cpd(h, c.previous(), c, h.previous()), head],
    )


# ---------------------------------------------------------------- previous() ----

def test_previous_is_the_variable_one_step_earlier():
    for v in (_plate("c"), EmbeddingVariable("h", shape=(2, 3))):
        p = v.previous()
        assert type(p) is type(v)
        assert (p.name, p.type, p.members, p.shape) == (v.name, v.type, v.members, v.shape)


def test_previous_takes_a_variable_or_a_plate():
    c = _plate("c")
    for handle in (c.previous(), c.member("c_a")):
        with pytest.raises(ValueError, match="previous"):
            handle.previous()


def test_a_member_of_the_step_before_as_a_parent():
    x, c, d = _plate("x"), _plate("c"), ConceptVariable("d", type="continuous")
    dbn = DynamicBayesianNetwork(
        variables=[x, c, d],
        initial=[_cpd(x), _cpd(c, x)],
        transition=[_cpd(c, c.previous()), _cpd(d, c.previous().member("c_a"))],
    )
    bn = dbn.unroll(2)
    parent = bn.factors["d_2"].parents[0]
    assert parent.name == "c_a_1" and parent.plate is bn.variables["c_1"]


def test_each_step_keeps_the_family_of_its_cpd():
    z = ConceptVariable("z", type="binary")
    t = {"temperature": 0.5}
    dbn = DynamicBayesianNetwork(
        variables=[z],
        initial=[
            ParametricCPD(z, dist.RelaxedBernoulli, {"logits": LearnablePrior(1)}, dist_kwargs=t)
        ],
        transition=[
            ParametricCPD(
                z,
                dist.RelaxedBernoulli,
                {"logits": nn.Linear(1, 1)},
                parents=[z.previous()],
                dist_kwargs=t,
            )
        ],
    )
    step = dbn.factors["z_1"]
    assert (step.distribution, step.dist_kwargs) == (dist.RelaxedBernoulli, {"temperature": 0.5})


def test_the_steps_share_their_modules():
    dbn = _model()
    assert dbn.factors["y_0"].parametrization["logits"] is dbn.factors["y_1"].parametrization["logits"]
    assert len(list(dbn.parameters())) == 12  # six linear maps, the head of y counted once


# -------------------------------------------------------- unrolled network ----

def test_unroll():
    dbn = _model()
    bn = dbn.unroll(3)
    assert list(bn.variables) == ["x_0", "c_0", "h_0", "y_0"] + [
        f"{n}_{t}" for t in (1, 2, 3) for n in ("c", "h", "y", "u")]
    assert bn.variables["c_2"].members == ["c_a_2", "c_b_2"]
    assert [p.name for p in bn.factors["c_2"].parents] == ["c_1", "u_2"]
    assert [p.name for p in bn.factors["h_2"].parents] == ["c_1", "c_2", "h_1"]
    assert {id(p) for p in bn.parameters()} == {id(p) for p in dbn.parameters()}
    with pytest.raises(ValueError, match="horizon"):
        dbn.unroll(0)


def test_steps():
    # x at step 0 only, c at every step, v from step 1 on.
    x, c, v = EmbeddingVariable("x", size=3), _plate("c"), _plate("v")
    dbn = DynamicBayesianNetwork(
        [x, c, v],
        initial=[_cpd(x), _cpd(c, x)],
        transition=[_cpd(c, c.previous()), _cpd(v, c)],
    )
    assert [dbn.steps(n, 4) for n in ("x", "c", "v", "v_a")] == [
        range(0, 1), range(0, 5), range(1, 5), range(1, 5)]
    assert dbn.steps("v", 1) == range(1, 2)
    assert list(dbn.unroll(3).variables) == ["x_0", "c_0", "c_1", "v_1", "c_2", "v_2", "c_3", "v_3"]


# ------------------------------------------------ the network of steps 0 and 1 ----

def _parents(bn):
    return {name: [p.name for p in cpd.parents] for name, cpd in bn.factors.items()}


def test_the_dbn_is_the_network_of_steps_0_and_1():
    dbn = _model()
    first = dbn.unroll(1)
    assert isinstance(dbn, BayesianNetwork)
    assert list(dbn.variables) == list(first.variables) == [
        "x_0", "c_0", "h_0", "y_0", "c_1", "h_1", "y_1", "u_1"]
    assert _parents(dbn) == _parents(first)
    assert [v.name for v in dbn.sorted_variables] == [v.name for v in first.sorted_variables]
    # Its names are per step; the names as passed are those of steps() and UnrolledInference.
    assert dbn.resolve("c_a_1") is dbn.variables["c_1"] and "c" not in dbn.queryable_names


def test_a_static_engine_on_the_dbn_gives_steps_0_and_1():
    dbn, x = _model(), torch.randn(5, 3)
    static = DeterministicInference(dbn).query(["c_0", "c_1"], {"x_0": x})
    dynamic = UnrolledInference(dbn).query(["c"], {"x": x}, horizon=1)
    assert torch.allclose(torch.stack([static.value[f"c_{t}"].tensor for t in (0, 1)], 1),
                          dynamic.value["c"].tensor)


def _plated_chain():
    """A binary plate z, of members z_a and z_b, and a binary observation o of it at every step."""
    torch.manual_seed(0)
    z = ConceptVariable("z", members=["z_a", "z_b"], type="binary")
    o = ConceptVariable("o", type="binary")
    emission = ParametricCPD(o, dist.Bernoulli, parents=[z], parametrization={"logits": nn.Linear(2, 1)})
    return DynamicBayesianNetwork(
        variables=[z, o],
        initial=[ParametricCPD(z, dist.Bernoulli, parametrization={"logits": LearnablePrior(2)}), emission],
        transition=[ParametricCPD(z, dist.Bernoulli, parents=[z.previous()], parametrization={"logits": nn.Linear(2, 2)}),
                    emission],
    )


@pytest.mark.parametrize("engine, kwargs", [
    (PgmpyVariableElimination, {}), (BeliefPropagation, {"iters": 10}),
])
def test_an_engine_that_unpacks_the_plates_runs_on_the_dbn(engine, kwargs):
    # Both rebuild the network with one variable per member of a plate.
    dbn, o = _plated_chain(), torch.ones(3, 1)
    static = engine(dbn, **kwargs).query(["z_a_0"], evidence={"o_1": o})
    dynamic = UnrolledInference(dbn, engine, **kwargs).query(["z_a_0"], {"o_1": o}, horizon=1)
    assert torch.allclose(static.probs["z_a_0"].tensor, dynamic.probs["z_a"].tensor[:, 0])


def test_the_state_dict_is_that_of_the_first_steps():
    dbn = _model()
    assert list(dbn.state_dict()) == list(dbn.unroll(1).state_dict())
    with torch.no_grad():
        for p in dbn.parameters():
            p.add_(1.0)
    fresh = _model()
    fresh.load_state_dict(dbn.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(fresh.parameters(), dbn.parameters()))


@pytest.mark.parametrize("name, steps", [("c_0", [0]), ("c_1", [1, 2, 3])])
def test_an_intervention_acts_at_the_steps_of_its_cpd(name, steps):
    # The intervention acts on the module of the CPD that the name has in the network of steps
    # 0 and 1; that of step 1 is the transition, which runs at every later step. UnrolledInference
    # is a target through its pgm.
    dbn, x = _model(), torch.randn(5, 3)
    engine = UnrolledInference(dbn)
    for target in (dbn, engine):
        with intervention(target, DoIntervention(0.0), [name]):
            c = engine.query(["c"], {"x": x}, horizon=3).value["c"].tensor
        assert [t for t in range(4) if (c[:, t] == 0).all()] == steps


def test_an_intervention_on_a_cpd_in_both_lists_acts_at_every_step():
    dbn, x = _model(), torch.randn(5, 3)
    with intervention(dbn, DoIntervention(0.0), ["y_0"]):
        y = UnrolledInference(dbn).query(["y"], {"x": x}, horizon=3).logits["y"].tensor
    assert (y == 0).all()


def test_plot_pgm_draws_the_network_of_the_first_steps(tmp_path):
    pytest.importorskip("matplotlib", reason="plot_pgm needs matplotlib")
    path = tmp_path / "dbn.pdf"
    plot_pgm(_model(), path)
    assert path.read_bytes().startswith(b"%PDF")


# ------------------------------------------------------------------ errors ----

def test_previous_of_a_variable_missing_at_step_0_raises():
    c, u = _plate("c"), _plate("u")
    with pytest.raises(ValueError, match="where it does not exist"):
        DynamicBayesianNetwork([c, u], initial=[_cpd(c)],
                               transition=[_cpd(u, c.previous()), _cpd(c, u.previous())])


def test_previous_parent_in_an_initial_cpd_raises():
    c = _plate("c")
    with pytest.raises(ValueError, match="at step -1"):
        DynamicBayesianNetwork([c], initial=[_cpd(c, c.previous())], transition=[_cpd(c, c.previous())])


def test_cpd_of_another_variable_with_the_same_name_raises():
    c = _plate("c")
    with pytest.raises(ValueError, match="not one of `variables`"):
        DynamicBayesianNetwork([c], initial=[_cpd(c)], transition=[_cpd(_plate("c"), c.previous())])


@pytest.mark.parametrize("parent", [
    lambda: _plate("d"),  # a variable not in `variables`
    lambda: _plate("u"),  # another plate called u
    lambda: _plate("u").member("u_a"),  # a member of it
    lambda: _plate("c").previous(),  # previous() of another plate called c
    lambda: _plate("c").previous().member("c_a"),  # a member of it
    lambda: _plate("d").previous(),  # previous() of a variable not in `variables`
])
def test_a_parent_that_is_not_registered_raises(parent):
    c, u = _plate("c"), _plate("u")
    with pytest.raises(ValueError, match="is not one of `variables`"):
        DynamicBayesianNetwork([c, u], initial=[_cpd(c), _cpd(u)],
                               transition=[_cpd(u), _cpd(c, c.previous(), parent())])


def test_variable_without_a_cpd_raises():
    c, u = _plate("c"), _plate("u")
    with pytest.raises(ValueError, match="no CPD"):
        DynamicBayesianNetwork([c, u], initial=[_cpd(c)], transition=[_cpd(c, c.previous())])


def test_variable_of_step_0_as_a_parent_in_a_transition_cpd_raises():
    x, c = _plate("x"), _plate("c")
    with pytest.raises(ValueError, match="`transition` reads 'x' at step 1"):
        DynamicBayesianNetwork([x, c], initial=[_cpd(x), _cpd(c, x)], transition=[_cpd(c, c.previous(), x)])
    # From step 2 on, x.previous() reads x at step 1, where x does not exist.
    with pytest.raises(ValueError, match="'x' at step 1"):
        DynamicBayesianNetwork([x, c], initial=[_cpd(x), _cpd(c, x)],
                               transition=[_cpd(c, c.previous(), x.previous())])


def test_two_cpds_of_a_variable_in_one_list_raise():
    # The base class rejects them in the network of steps 0 and 1.
    c = _plate("c")
    with pytest.raises(ValueError, match="exactly one factor per variable"):
        DynamicBayesianNetwork([c], initial=[_cpd(c)], transition=[_cpd(c, c.previous()), _cpd(c, c.previous())])


def test_cycle_within_a_step_raises():
    c, u = _plate("c"), _plate("u")
    with pytest.raises(ValueError, match="cycle"):
        DynamicBayesianNetwork([c, u], initial=[_cpd(c)], transition=[_cpd(u, c), _cpd(c, c.previous(), u)])


@pytest.mark.parametrize("variables", [
    [_plate("c"), _plate("c")],
    [_plate("c"), _plate("c_a")],  # a variable named as a member of c
])
def test_duplicate_names_raise(variables):
    with pytest.raises(ValueError, match="must be unique"):
        DynamicBayesianNetwork(variables, initial=[], transition=[])


@pytest.mark.parametrize("variables", [
    [_plate("c"), _plate("c_1")],  # c_1 would also be c at step 1
    [ConceptVariable("b", members=["b_0", "b_1"], type="continuous")],  # b at steps 0 and 1
])
def test_a_name_that_is_another_name_at_a_step_raises(variables):
    with pytest.raises(ValueError, match="that name at step t"):
        DynamicBayesianNetwork(variables, initial=[], transition=[])


def test_a_factor_that_is_not_a_cpd_raises():
    c = _plate("c")
    with pytest.raises(TypeError, match="ParametricCPD"):
        DynamicBayesianNetwork([c], initial=[_cpd(c)], transition=[nn.Linear(2, 2)])
