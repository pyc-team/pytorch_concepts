.. |pyc_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pyc.svg
   :width: 20px
   :align: middle

.. |pytorch_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pytorch.svg
   :width: 20px
   :align: middle


Contributing a New Model
========================

This guide explains how to add a new high-level concept-based model to |pyc_logo| PyC. The worked
example is a *bipartite* model, in which every concept is a parent of every task, such as
:class:`~torch_concepts.nn.ConceptBottleneckModel` and
:class:`~torch_concepts.nn.ConceptEmbeddingModel`.


.. dropdown:: Prerequisites
   :icon: checklist

   Before starting, make sure you are comfortable with:

   - **Python and PyTorch** — the guide assumes you can write a custom ``nn.Module``.
   - **The PyC low-level API** — specifically :class:`~torch_concepts.nn.LinearEmbeddingToConcept`
     and :class:`~torch_concepts.nn.LinearConceptToConcept`. Skim
     :doc:`Using the Low-Level API <using_low_level>` if you haven't.
   - **The PyC mid-level API** — specifically
     :class:`~torch_concepts.nn.BayesianNetwork`,
     :class:`~torch_concepts.nn.ParametricCPD`,
     :class:`~torch_concepts.nn.ConceptVariable`, and
     :class:`~torch_concepts.nn.EmbeddingVariable`. Skim
     :doc:`Using the Mid-Level API <using_mid_level>` if you haven't.
   - **The PyC development setup** — see :doc:`Contributing <contributing>` for
     how to install the library in editable mode and run the tests.

   You do **not** need to understand the inference engine internals — the base class
   handles them.


.. dropdown:: Model Structure
   :icon: code

   A high-level model wraps a mid-level model: a :class:`~torch_concepts.nn.BayesianNetwork` with
   its inference engines. It builds the network from the :class:`~torch_concepts.Annotations`, so
   the same class works for any set of concepts, with any number, types and cardinalities. A model
   that does not support every concept type lists the supported ones in ``supported_concept_types``.

   A new model extends one of the three classes in green, depending on the structure of its
   graph. The base classes are in ``torch_concepts/nn/modules/high/base/``.

   .. figure:: /_static/img/model_base_classes.png
      :alt: Class diagram. GraphModel extends BaseModel. DirectedGraphModel and UndirectedGraphModel,
            which is not implemented yet, extend GraphModel. BipartiteModel and HomogenGraphModel
            extend DirectedGraphModel. A new model extends BipartiteModel and implements _build_model,
            extends HomogenGraphModel and implements build_encoder and build_predictor, or extends
            DirectedGraphModel and implements _resolve_graph and _build_model.
      :align: center
      :width: 100%
      :figclass: sd-mb-4

      Base classes of the high-level models. Each arrow points to the class being extended.
      ``_resolve_graph`` is not needed if the user provides the graph.

   The rest of this guide extends ``BipartiteModel``. The required steps in ``__init__`` are:

   1. Call ``super().__init__(...)`` with keyword arguments, as in the example below.
      The base class sets up the backbone and the annotations.
   2. Build ``self.pgm`` — a :class:`~torch_concepts.nn.BayesianNetwork` whose
      variables and factors describe your model.
   3. Call ``self.setup_inference(inference, inference_kwargs, train_inference, train_inference_kwargs)``
      to create the inference engines.

   **What** ``super().__init__`` **gives you**

   After the ``super().__init__`` call returns, these attributes are available:

   - ``self.input_size`` — raw input dimension.
   - ``self.latent_size`` — backbone output dimension (equals ``input_size`` when no
     backbone is provided).
   - ``self.backbone`` — the backbone ``nn.Module`` (default: ``nn.Identity()``).
   - ``self.concept_annotations`` — the :class:`~torch_concepts.Annotations` object.
   - ``self.intermediate_concept_names`` — concept labels that are *not* task labels.
   - ``self.task_names`` — task label names.
   - ``self.concept_cpd(variable, parents, first, second=None, activate=True, **kwargs)``
     — the CPD of a concept or task variable, in the family this model gives its type
     (see *Configuring Distributions*), so your model works with whatever family a
     user picks. ``first`` is the raw head of the family's main parameter (``logits``,
     ``probs``, ``value`` or ``loc``); ``second`` is the scale head a continuous family
     needs (a layer, or ``"copy"`` for a copy of ``first``). Each head gets its
     parameter's activation. Other keyword arguments, such as ``aggregate``, go to
     :class:`~torch_concepts.nn.ParametricCPD`. For a CPD with a fixed family, such
     as a VAE's guide, call ``ParametricCPD`` directly.
   - ``self.build_concept_variables(names, plate_name)`` — returns a list of
     ``ConceptVariable`` objects for the given concept names. The concepts of the same
     type and cardinality are grouped into a single variable, called a *plate*. If the
     user passes ``plate=False`` to the model, each concept is an individual variable.
   - ``self.build_concept_embedding_variables(names, embedding_size, plate_name)`` —
     returns the variables of the concept embeddings, with one embedding per state of
     each concept. The concepts are grouped as in ``build_concept_variables``, so for the
     same ``names`` element *i* of this list holds the embeddings of the concepts in
     element *i* of the other list.
   - ``self._input_latent_block()`` — returns the first variables and CPDs of the
     network, described below.

   **Building the PGM**

   The network starts with the ``input → latent`` block. The inherited method
   ``self._input_latent_block()`` returns its variables and CPDs, in this order:

   - ``EmbeddingVariable("input", shape=self.input_size)`` — receives raw data as
     evidence.
   - ``EmbeddingVariable("latent", size=self.latent_size)`` — the backbone output.
   - A ``Delta`` :class:`~torch_concepts.nn.ParametricCPD` for ``input`` (a :class:`~torch_concepts.nn.LearnablePrior`).
   - A ``Delta`` :class:`~torch_concepts.nn.ParametricCPD` for ``latent | input`` (``self.backbone``).

   Then create the concept and task variables with the methods above, and define their
   CPDs. By convention, this code is in a method named ``_build_model``, called from
   ``__init__``.

   **Complete worked example**

   The model below gives each concept one embedding per state, and predicts the tasks
   by mixing the concept activations with these embeddings. It is a simplified version of
   :class:`~torch_concepts.nn.ConceptEmbeddingModel`
   (``torch_concepts/nn/modules/high/models/cem.py``) and supports concepts of different
   types and cardinalities. You can use it as a starting point.

   .. code-block:: python

      # torch_concepts/nn/modules/high/models/my_model.py
      from typing import List, Optional, Union

      import torch
      import torch.nn as nn
      from torch.distributions import Bernoulli, OneHotCategorical, Normal

      from torch_concepts.annotations import Annotations
      from torch_concepts.distributions import Delta
      from torch_concepts.nn.modules.low.dense_layers import LinearEmbeddingEncoder
      from torch_concepts.nn.modules.low.encoders.linear import LinearEmbeddingToConcept
      from torch_concepts.nn.modules.low.predictors.mix import MixConceptEmbeddingToConcept
      from torch_concepts.nn.modules.low.sequential import Sequential
      from torch_concepts.nn.modules.mid.inference.base import BaseInference
      from torch_concepts.nn.modules.mid.inference.torch.deterministic import DeterministicInference
      from torch_concepts.nn.modules.mid.graph.bayesian_network import BayesianNetwork
      from torch_concepts.nn.modules.mid.factors.cpd import ParametricCPD
      from torch_concepts.nn.modules.mid.distributions import DEFAULT_DIST_KWARGS
      from torch_concepts.nn.modules.high.base.bipartite import BipartiteModel


      class MyConceptModel(BipartiteModel):
          """Bipartite concept model with concept embeddings.

          Each concept gets a per-state embedding, decoded from the latent
          representation. Tasks are predicted by mixing concept activations with
          those embeddings, following the CEM predictor head.

          Args:
              input_size (int): Dimensionality of raw input features.
              annotations (Annotations): Concept annotations (labels, cardinalities,
                  types).
              task_names (list of str): Subset of annotation labels used as task
                  variables.
              embedding_size (int, optional): Width of each per-state concept embedding.
                  Defaults to ``8``.
              inference (BaseInference, optional): Evaluation inference engine class.
              inference_kwargs (dict, optional): Keyword arguments for the evaluation
                  engine.
              train_inference (BaseInference, optional): Training inference engine class
                  (defaults to ``inference``).
              train_inference_kwargs (dict, optional): Keyword arguments for the
                  training engine.
              lightning (bool, optional): Set True to enable PyTorch Lightning training.
                  Defaults to ``False``.
              plate (bool or None, optional): ``None`` and ``True`` group the concepts
                  of the same type and cardinality into a single variable, called a
                  plate. ``False`` uses one individual variable per concept. Defaults to
                  ``None``.
              **kwargs: Forwarded to :class:`BaseModel` (e.g. ``backbone``,
                  ``latent_size``).
          """

          supported_concept_types = frozenset({"binary", "categorical", "continuous"})
          param_for_discrete_var = "logits"

          variable_distributions = {
              'binary': Bernoulli,
              'categorical': OneHotCategorical,
              'continuous': Normal,
          }
          variable_dist_kwargs = dict(DEFAULT_DIST_KWARGS)

          def __init__(
              self,
              input_size: int,
              annotations: Annotations,
              task_names: Union[List[str], str],
              embedding_size: int = 8,
              inference: Optional[BaseInference] = DeterministicInference,
              inference_kwargs: Optional[dict] = None,
              train_inference: Optional[BaseInference] = None,
              train_inference_kwargs: Optional[dict] = None,
              lightning: bool = False,
              plate: Optional[bool] = None,
              **kwargs,
          ):
              # Step 1 — base class sets up backbone, annotations, sizes, and the
              # bipartite concept -> task graph.
              super().__init__(
                  input_size=input_size,
                  annotations=annotations,
                  task_names=task_names,
                  lightning=lightning,
                  plate=plate,
                  **kwargs,
              )
              self.embedding_size = embedding_size

              # Step 2 — build the Bayesian network.
              self.pgm = self._build_model()

              # Step 3 — create the inference engines.
              self.setup_inference(
                  inference,
                  inference_kwargs,
                  train_inference,
                  train_inference_kwargs,
              )

          def _build_model(self) -> BayesianNetwork:
              """Assemble the PGM: input -> latent -> embeddings -> concepts -> tasks.

              The concepts and their embeddings are grouped in the same way, so
              ``embeddings[i]`` holds the embeddings of ``concepts[i]``.
              """
              input_var, latent_var, input_cpd, latent_cpd = self._input_latent_block()

              concepts = self.build_concept_variables(self.intermediate_concept_names, plate_name="concepts")
              embeddings = self.build_concept_embedding_variables(
                  self.intermediate_concept_names, self.embedding_size, plate_name="embeddings"
              )
              tasks = self.build_concept_variables(self.task_names, plate_name="tasks")

              # latent -> embeddings: one encoder per group.
              emb_cpd = ParametricCPD(
                  variable=embeddings,
                  distribution=Delta,
                  parents=[latent_var],
                  parametrization=[
                      {"value": LinearEmbeddingEncoder(
                          in_features=self.latent_size,
                          out_features=self.embedding_size,
                          n_embeddings=e.shape[0],
                      )}
                      for e in embeddings
                  ],
              )

              # embeddings -> concepts: one score per state embedding, per group.
              concept_cpd = [
                  self.concept_cpd(
                      cvar,
                      parents=[evar],
                      first=Sequential(
                          LinearEmbeddingToConcept(in_embeddings=self.embedding_size, out_concepts=1),
                          nn.Flatten(start_dim=-2),
                      ),
                      second="copy",
                  )
                  for cvar, evar in zip(concepts, embeddings)
              ]

              # concepts + embeddings -> tasks: mix each concept's activation with its
              # embeddings. The custom `aggregate` concatenates the concepts along the
              # last axis and the embeddings along the second-to-last (state) axis.
              ordered_names = [m for cvar in concepts for m in cvar.members]
              mix_axis = self.concept_annotations.subset(ordered_names)

              def mix_parents(concepts, embeddings):
                  return {
                      "concepts": torch.cat(list(concepts.values()), dim=-1),
                      "embeddings": torch.cat(list(embeddings.values()), dim=-2),
                  }

              task_cpd = [
                  self.concept_cpd(
                      tvar,
                      parents=[*concepts, *embeddings],
                      first=MixConceptEmbeddingToConcept(
                          in_concepts=mix_axis,
                          in_embeddings=self.embedding_size,
                          out_concepts=tvar.size,
                      ),
                      second="copy",
                      aggregate=mix_parents,
                  )
                  for tvar in tasks
              ]

              return BayesianNetwork(
                  variables=[input_var, latent_var, *embeddings, *concepts, *tasks],
                  factors=[input_cpd, latent_cpd, *emb_cpd, *concept_cpd, *task_cpd],
              )

   **Instantiating and calling the model**

   .. code-block:: python

      import torch
      import torch_concepts as pyc
      from torch_concepts.nn.modules.high.models.my_model import MyConceptModel

      annotations = pyc.Annotations(
          labels=["smoking", "genotype", "tar", "cancer"],
          cardinalities=[1, 3, 1, 1],
          types=["binary", "categorical", "continuous", "binary"],
      )
      n_features = 64

      model = MyConceptModel(
          input_size=n_features,
          annotations=annotations,
          task_names=["cancer"],
          embedding_size=8,
      )

      x = torch.randn(16, n_features)
      out = model(input=x, query=["smoking", "genotype", "tar", "cancer"])

      # out.params maps each queried name to its distribution parameters.
      smoking_logits = out.params["smoking"]["logits"]   # (16, 1)
      genotype_logits = out.params["genotype"]["logits"] # (16, 3)
      tar_params      = out.params["tar"]                # {'loc': ..., 'scale': ...}
      cancer_logits   = out.params["cancer"]["logits"]   # (16, 1)

   **Changing the training steps**

   With ``lightning=True``, your model inherits the training, validation and test steps. If its
   training needs something different, override ``prepare_query``, ``prepare_evidence`` or
   ``prepare_target`` to change the inputs and targets of a step, or a Lightning method such as
   ``training_step`` to change the step itself. :class:`~torch_concepts.nn.ConceptMemoryReasoner`
   is an example.


.. dropdown:: Configuring Distributions
   :icon: gear

   Each model class carries a ``variable_distributions`` class attribute — a dict that
   maps a concept type string (``'binary'``, ``'categorical'``, ``'continuous'``) to a
   ``torch.distributions`` class. ``self.concept_cpd`` gives each concept or task CPD
   the family this dict holds for the variable's type (from the
   :class:`~torch_concepts.Annotations`), and that family's keyword arguments from
   ``variable_dist_kwargs``.

   **Default distributions** (same as CBM and CEM):

   .. code-block:: python

      variable_distributions = {
          'binary':      Bernoulli,
          'categorical': OneHotCategorical,
          'continuous':  Normal,
      }

   **Override per type at the class level** — for example, to use relaxed
   distributions in your model:

   .. code-block:: python

      from torch.distributions import RelaxedBernoulli, RelaxedOneHotCategorical

      class MyConceptModel(BipartiteModel):
          variable_distributions = {
              'binary':      RelaxedBernoulli,
              'categorical': RelaxedOneHotCategorical,
              'continuous':  Normal,
          }
          variable_dist_kwargs = {
              RelaxedBernoulli:         {'temperature': 0.5},
              RelaxedOneHotCategorical: {'temperature': 0.5},
          }

   **Override per instance** — the user can pass ``variable_distributions`` when they
   construct your model. The instance dict is merged on top of the class dict, so only
   the keys the user specifies change:

   .. code-block:: python

      model = MyConceptModel(
          input_size=64,
          annotations=annotations,
          task_names=["cancer"],
          variable_distributions={"binary": RelaxedBernoulli},
          variable_dist_kwargs={RelaxedBernoulli: {"temperature": 0.7}},
      )

   Your model supports both overrides if its concept and task CPDs are built with
   ``concept_cpd``.


.. dropdown:: Registering the Model
   :icon: package

   Once your model works, register it as follows.

   **1. Module file**

   Create ``torch_concepts/nn/modules/high/models/my_model.py`` with your class.

   **2. Public API export**

   Add two lines to ``torch_concepts/nn/__init__.py`` — the import and the ``__all__``
   entry:

   .. code-block:: python

      # in torch_concepts/nn/__init__.py
      from .modules.high.models.my_model import MyConceptModel

      __all__ = [
          ...
          "MyConceptModel",
      ]

   After this, users can do ``from torch_concepts.nn import MyConceptModel``.

   **3. Conceptarium YAML** (optional, for no-code experiment runs)

   Create ``conceptarium/conf/model/my_model.yaml``:

   .. code-block:: yaml

      defaults:
        - _commons
        - _self_

      model_cls:
        _target_: "torch_concepts.nn.MyConceptModel"
        task_names: ${dataset.default_task_names}
        embedding_size: 8

   The arguments of your model go under ``model_cls``. The file ``_commons.yaml``
   provides the settings shared by all models: inference engines, optimizer,
   scheduler, and latent encoder.

   **4. API reference page**

   Add your model's name to the ``Models`` autosummary table in
   ``doc/modules/high_level_api.rst`` so the class docstring appears in the
   rendered documentation:

   .. code-block:: rst

      .. autosummary::
         :toctree: generated
         :nosignatures:

         ConceptBottleneckModel
         ...
         MyConceptModel

   **5. Tests**

   Add a test in ``tests/`` that constructs your model, runs a forward pass, and
   checks the output shapes. Mirror the existing tests in
   ``tests/nn/modules/high/models/test_cbm.py`` for the expected structure.


Next Steps
----------

- Need a custom layer for your model? See :doc:`Contributing a New Layer <contributing_layer>`.
- Read the full :doc:`High-Level API reference </modules/high_level_api>` to see how
  existing models are documented.
- Explore :doc:`Using the Mid-Level API <using_mid_level>` to understand the Bayesian
  network primitives your PGM is built from.
- Run experiments without code using :doc:`Conceptarium <using_conceptarium>` once your
  YAML file is in place.
- Open a pull request to ``dev`` — see :doc:`Contributing <contributing>` for the
  full workflow.
