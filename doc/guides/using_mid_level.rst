.. |pyc_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pyc.svg
   :width: 20px
   :align: middle

.. |pytorch_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pytorch.svg
   :width: 20px
   :align: middle


Interpretable Probabilistic Graphical Models
============================================

The Mid-Level API lets you describe any interpretable deep learning model 
as a **probabilistic graphical model** (PGM): a set of random variables connected by factors.
Different probabilistic inferences can be performed on the PGM. It is the right
entry point if you think in terms of probabilistic or causal models.

.. image:: /_static/img/api_levels/mid_level.png
   :alt: Overview of the PyC Mid-Level API
   :align: center
   :width: 100%

|

A mid-level model is assembled from four building blocks:

- **Variables** — the random variables (concepts, embeddings) that make up the model.
- **Factors** — conditional distributions or potential functions wiring variables together.
- **ProbabilisticModel** — the container that collects variables and factors into a PGM.
- **Inference** — engines that answer queries over the model.

Expand each block below for an explanation and an example. The running example builds a
Concept Bottleneck Model ``input → latent → concepts → task`` as a probabilistic model.


.. dropdown:: Variables
    :icon: workflow

    A :class:`~torch_concepts.Variable` is a random variable in the model. Two concrete kinds are
    provided:

    - :class:`~torch_concepts.ConceptVariable` — an interpretable, named variable (a concept or a
      task). A single call can declare several concepts at once.
    - :class:`~torch_concepts.EmbeddingVariable` — a vector-valued node (e.g. the raw input or a
      latent representation). It is continuous by default.

    A variable is defined by its name, its ``type`` (``"binary"``, ``"categorical"`` or
    ``"continuous"``) and its ``size``, or its ``shape`` if it is multi-dimensional, e.g. an image. The distribution over those values is chosen by
    the variable's CPD (see *Factors* below).

    .. code-block:: python

       import torch_concepts as pyc
       from torch_concepts import EmbeddingVariable, ConceptVariable

       input_var = EmbeddingVariable("input", shape=(3, 224, 224))  # RGB image
       latent_var = EmbeddingVariable("latent", size=64)
       smoking  = ConceptVariable("smoking",  type="binary")
       genotype = ConceptVariable("genotype", type="categorical", size=3)
       tar      = ConceptVariable("tar",      type="continuous")
       cancer   = ConceptVariable("cancer",   type="binary")

    Passing a list of names creates **independent variables** (one node per concept in the
    graph). To group several concepts under a **single node**, use a *plate* variable with
    ``members``. A single factor then covers all of them:

    .. code-block:: python

       # One graph node with two members
       binary_concepts = ConceptVariable("binary_concepts", type="binary",
                                         members=["smoking", "cancer"])

       smoking_handle = binary_concepts.member("smoking")   # parent handle for downstream factors


.. dropdown:: Factors
    :icon: gear

    A factor encodes a relationship over a set of variables and it is the building block that
    gives a PGM its structure. The abstract base class is
    :class:`~torch_concepts.nn.ParametricFactor`; different subclasses encode different kinds of
    relationship (conditional distributions for directed graphs, potential functions for
    undirected ones, etc.).

    :class:`~torch_concepts.nn.ParametricCPD` is a **conditional probability distribution**
    ``p(variable | parents)`` parameterised by a |pyc_logo| PyC or |pytorch_logo| PyTorch module.
    :class:`~torch_concepts.nn.ParametricPotential` is its undirected counterpart, a potential
    function over a set of variables. This guide focuses on CPDs, while
    potentials are covered in the :doc:`Markov network example </auto_examples/mid_level/07_markov_network>`.

    Each ``ParametricCPD`` takes the following arguments:

    - the variable;
    - its distribution, i.e., a ``torch.distributions`` class compatible with the type of the variable,
      such as ``Bernoulli`` for a binary variable, ``OneHotCategorical`` for a categorical one, or
      :class:`~torch_concepts.distributions.Delta` for a deterministic continuous one;
    - its ``parents``, which define the structure of the directed graph;
    - its ``parametrization``, a dictionary that maps each parameter of the distribution to the module
      that computes it (e.g., ``logits`` for a Bernoulli distribution), or a single module if the
      distribution has only one parameter. Variables without parents use a
      prior such as :class:`~torch_concepts.nn.LearnablePrior`.

    A CPD applies **no activation** to the output of these modules, which must therefore be a valid
    value of the parameter, e.g. in ``[0, 1]`` for ``probs`` and positive for ``scale``.
    ``DefaultActivation(variable, param)`` provides the standard activation: a sigmoid for the
    ``probs`` of a binary variable, a softmax for those of a categorical one, a softplus for the
    ``scale`` of a continuous one, and the identity for unconstrained parameters such as ``logits`` or
    ``loc``.

    .. code-block:: python

       from torch.distributions import Bernoulli, OneHotCategorical, Normal
       from torch_concepts.distributions import Delta
       from torch_concepts.nn import (ParametricCPD, LearnablePrior, Sequential, DefaultActivation,
                                      LinearConceptToConcept, LinearEmbeddingToConcept)
       import torch.nn as nn

       # Input —> root, generally provided as evidence at inference time
       input_cpd = ParametricCPD(
            input_var,
            Delta,
            parents=[], 
            parametrization=LearnablePrior(size=1)
        )

       # Latent | Input —> Delta (deterministic backbone)
       latent_cpd = ParametricCPD(
           latent_var,
           Delta,
           parents=[input_var], 
           parametrization=nn.Sequential(nn.Flatten(), nn.Linear(3 * 224 * 224, 64), nn.ReLU())
       )

       # Genotype | Latent —> OneHotCategorical, parametrize logits
       genotype_cpd = ParametricCPD(
           genotype,
           OneHotCategorical,
           parents=[latent_var],
           parametrization={'logits': LinearEmbeddingToConcept(in_embeddings=64, out_concepts=3)},
       )

       # Smoking | Genotype —> Bernoulli, parametrize logits
       smoking_cpd = ParametricCPD(
           smoking,
           Bernoulli,
           parents=[genotype],
           parametrization={'logits': LinearConceptToConcept(in_concepts=3, out_concepts=1)},
       )

       # Tar | Smoking —> Normal, both loc and scale must be parametrized; scale must be positive
       tar_cpd = ParametricCPD(
           tar,
           Normal,
           parents=[smoking],
           parametrization={
               'loc':   LinearConceptToConcept(in_concepts=1, out_concepts=1),
               'scale': Sequential(LinearConceptToConcept(in_concepts=1, out_concepts=1),
                                   DefaultActivation(tar, 'scale')),
           },
       )

       # Cancer | Genotype, Tar —> Bernoulli, parametrize logits
       cancer_cpd = ParametricCPD(
           cancer,
           Bernoulli,
           parents=[genotype, tar],
           parametrization={'logits': LinearConceptToConcept(in_concepts=4, out_concepts=1)},
       )


.. dropdown:: ProbabilisticModel
    :icon: package

    :class:`~torch_concepts.nn.ProbabilisticModel` is the abstract base for probabilistic graphical
    models. For a directed model, instantiate :class:`~torch_concepts.nn.BayesianNetwork`, which
    wires a list of variables to a list of factors (one factor per variable). For an undirected
    one, use :class:`~torch_concepts.nn.MarkovNetwork`.

    .. code-block:: python

       from torch_concepts.nn import BayesianNetwork

       model = BayesianNetwork(
           variables=[input_var, latent_var, genotype, smoking, tar, cancer],
           factors=[input_cpd, latent_cpd, genotype_cpd, smoking_cpd, tar_cpd, cancer_cpd],
       )


.. dropdown:: Inference
    :icon: telescope

    An inference engine computes the variables in ``query`` given the observed values in ``evidence``,
    via ``engine.query(query, evidence)``. |pyc_logo| PyC provides two families of engines, which
    differ in how they treat evidence.

    *Forward engines* evaluate the factors in topological order. Evidence on a variable affects only
    its descendants and is not propagated to its ancestors, which corresponds to an intervention
    ``do(variable = value)``.

    - :class:`~torch_concepts.nn.DeterministicInference` — propagates distribution parameters in
      topological order (a standard deep-learning forward pass). Use this for training and
      point predictions.
    - :class:`~torch_concepts.nn.IndependentInference` — deterministic inference with teacher forcing always enabled.
    - :class:`~torch_concepts.nn.AncestralSamplingInference` — draws a (reparameterised) sample per
      variable in topological order.
    - :class:`~torch_concepts.nn.MAPForwardInference` — propagates the most likely value of each
      variable. This engine is intended for evaluation only.

    *Conditioning engines* compute ``P(query | evidence)``, so evidence on a variable also updates the
    distribution of its ancestors.

    - :class:`~torch_concepts.nn.BeliefPropagation` — differentiable sum-product marginals over any
      factor graph (directed, undirected or mixed). They are exact on trees, if ``iters`` (5 by
      default) is large enough for the messages to cross the graph, and approximate on graphs with
      loops. This engine can be used to train undirected models.
    - :class:`~torch_concepts.nn.PgmpyVariableElimination` — **exact** marginals on any factor
      graph, computed with pgmpy. This engine is intended for evaluation only, as it does not provide
      gradients.
    - :class:`~torch_concepts.nn.RejectionSampling`, :class:`~torch_concepts.nn.ImportanceSampling`
      and the Pyro-backed :class:`~torch_concepts.nn.VariationalInference` — approximate
      alternatives.

    Conditioning and intervening are equivalent when evidence is given only on variables without
    parents, such as the model input. The examples
    :doc:`Seeing versus Doing </auto_examples/mid_level/04_causal_effects>` and
    :doc:`Inference Engines </auto_examples/mid_level/06_inference_engines>` compare them.

    ``query`` accepts a **list** of variable names, or a **dict** that maps names to values. Forward
    engines and ``VariationalInference`` can use these values for teacher forcing, i.e., the descendants
    of a variable are computed from its ground-truth value instead of the predicted one. The variable
    itself is still predicted, so that it can be supervised. The other engines return the probability of
    the given values in ``out.probabilities``. A variable in ``evidence`` is instead fixed to its
    observed value and is not predicted.

    Forward engines and ``VariationalInference`` return the distribution parameters of each variable
    in ``out.params[name]``. ``AncestralSamplingInference`` and ``MAPForwardInference`` also return
    the sampled or most likely values in ``out.samples[name]``. ``RejectionSampling`` and
    ``ImportanceSampling`` return only ``out.probabilities``.
    :class:`~torch_concepts.nn.BeliefPropagation` and
    :class:`~torch_concepts.nn.PgmpyVariableElimination` report marginals as ``probs``: P(x=1) for a
    binary variable, the full distribution for a categorical one.

    .. code-block:: python

       import torch
       from torch_concepts.nn import DeterministicInference

       inference = DeterministicInference(model)

       x = torch.randn(16, 3, 224, 224)
       out = inference.query(query=["genotype", "smoking", "tar", "cancer"], evidence={'input': x})

       genotype_logits = out.params['genotype']['logits']   # (16, 3)
       cancer_logits   = out.params['cancer']['logits']     # (16, 1)


.. dropdown:: Putting it Together: Concept Bottleneck Model
    :icon: rocket

    The blocks above assemble into a full CBM. During training, pass observed concept and task
    values as the query dict. :class:`~torch_concepts.nn.IndependentInference` then computes the
    task from the observed concepts instead of the predicted ones (teacher forcing). In
    ``DeterministicInference``, teacher forcing is applied with probability ``p_int``, which defaults
    to ``0``:

    .. code-block:: python

       import torch
       from torch.distributions import Bernoulli
       from torch_concepts import EmbeddingVariable, ConceptVariable
       from torch_concepts.distributions import Delta
       from torch_concepts.nn import (
           LinearEmbeddingToConcept, LinearConceptToConcept,
           ParametricCPD, BayesianNetwork, IndependentInference, LearnablePrior,
       )

       x_var = EmbeddingVariable("x", size=16)
       c_var = ConceptVariable(["c1", "c2"], type="binary")
       y_var = ConceptVariable("y", type="binary")

       model = BayesianNetwork(
           variables=[x_var, *c_var, y_var],
           factors=[
               ParametricCPD(x_var, Delta, parents=[], parametrization=LearnablePrior(size=1)),
               *ParametricCPD(c_var, Bernoulli, parents=[x_var],   # one CPD per concept
                              parametrization={'logits': LinearEmbeddingToConcept(16, out_concepts=1)}),
               ParametricCPD(y_var, Bernoulli, parents=[*c_var],
                             parametrization={'logits': LinearConceptToConcept(2, out_concepts=1)}),
           ],
       )
       inference = IndependentInference(model)

       # At training time, pass the observed labels in the query for teacher forcing
       x = torch.randn(32, 16)
       c_true = torch.randint(0, 2, (32, 2)).float()
       y_true = torch.randint(0, 2, (32, 1)).float()
       pred = inference.query(query={"c1": c_true[:, 0], "c2": c_true[:, 1], "y": y_true},
                              evidence={"x": x})


Next Steps
----------

- Browse the full :doc:`Mid-Level API reference </modules/mid_level_api>`.
- Drop down to the :doc:`Semantic primitives and Interventions <using_low_level>` to customise the layers behind each factor.
- Move up to the :doc:`Out-of-the-box Models <using_high_level>` for the same models, pre-assembled.
- Browse the :doc:`mid-level examples </auto_examples/mid_level/index>`.
