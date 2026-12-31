.. |pyc_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pyc.svg
   :width: 20px
   :align: middle

.. |pytorch_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pytorch.svg
   :width: 20px
   :align: middle


Contributing a New Layer
========================

|pyc_logo| PyC layers are the building blocks of the Low-Level API. A concept layer extends
:class:`~torch_concepts.nn.ConceptLayer`, a |pytorch_logo| PyTorch ``nn.Module`` whose
constructor describes the inputs and outputs in terms of concepts and embeddings. A new layer
can be used directly, or inside a :class:`~torch_concepts.nn.ParametricCPD` of the Mid-Level API.

Expand each block below for a step-by-step walkthrough.


.. dropdown:: Layer Interface
    :icon: code

    The constructor of ``ConceptLayer`` accepts three dimension
    descriptors. For the *concept* dimensions you may pass an
    :class:`~torch_concepts.Annotations` object instead of an ``int`` to make the layer
    *semantics-aware*; ``in_embeddings`` is an unannotated feature width, so it is always
    a plain ``int``:

    .. code-block:: python

       class ConceptLayer(ABC, torch.nn.Module):
           def __init__(
               self,
               out_concepts: Union[int, Annotations],
               in_concepts:  Union[int, Annotations] = None,
               in_embeddings: int = None,
           ): ...

    After ``super().__init__(...)`` three resolved-integer attributes are available:

    - ``self.in_concepts_shape``  — ``int`` (or ``None`` if not passed)
    - ``self.in_embeddings_shape`` — ``int`` (or ``None`` if not passed)
    - ``self.out_concepts_shape``  — ``int``

    They are plain integers also when the concept dimensions are given as ``Annotations``,
    so you can pass them to layers such as ``nn.Linear``.

    **Naming convention.** Layer class names follow
    ``<OperationType><InputType>To<OutputType>``, e.g.:

    - ``LinearEmbeddingToConcept`` — linear map from embeddings to concept scores
    - ``LinearConceptToConcept`` — linear map from concept scores to concept scores
    - ``MixConceptEmbeddingToConcept`` — mixes concept scores with their embeddings

    **forward keyword arguments** mirror the input types:
    use ``concepts=`` for concept-score tensors and ``embeddings=`` for embedding tensors.
    ``ParametricCPD`` uses these names to pass each parent to the right argument.


.. dropdown:: Minimal Example
    :icon: stack

    The layer below applies a layer normalization to the concept scores, followed by a
    linear map:

    .. code-block:: python

       # torch_concepts/nn/modules/low/predictors/normed.py
       from typing import Union
       import torch
       import torch.nn as nn
       from torch_concepts import Annotations, AnnotatedTensor
       from torch_concepts.nn.modules.low.base.layer import ConceptLayer


       class NormedConceptToConcept(ConceptLayer):
           """Layer-normalised linear concept predictor.

           Applies layer-norm to the input concept scores before the linear map.
           Useful when concept activations vary widely in scale.

           Args:
               in_concepts:  Input concept dimension (int or Annotations).
               out_concepts: Output concept dimension (int or Annotations).
           """

           def __init__(
               self,
               in_concepts:  Union[int, Annotations],
               out_concepts: Union[int, Annotations],
           ):
               super().__init__(in_concepts=in_concepts, out_concepts=out_concepts)
               self.norm      = nn.LayerNorm(self.in_concepts_shape)
               self.predictor = nn.Linear(self.in_concepts_shape, self.out_concepts_shape)

           def forward(self, concepts: torch.Tensor) -> torch.Tensor:
               x = self.norm(concepts)
               x = self.predictor(x)
               # If out_concepts is Annotations, wrap output as AnnotatedTensor
               return self.annotate(x)

    Instantiation and forward pass:

    .. code-block:: python

       import torch
       import torch_concepts as pyc

       annotations = pyc.Annotations(
           labels=["smoking", "genotype", "tar"],
           cardinalities=[1, 3, 1],
           types=["binary", "categorical", "continuous"],
       )

       # Plain int — no annotation on output
       layer = NormedConceptToConcept(in_concepts=5, out_concepts=2)
       out = layer(concepts=torch.randn(8, 5))   # (8, 2)

       # Annotations for out_concepts — output is an AnnotatedTensor
       layer = NormedConceptToConcept(in_concepts=5, out_concepts=annotations)
       out = layer(concepts=torch.randn(8, 5))   # AnnotatedTensor (8, 5)
       print(out["genotype"])                    # slice by name


.. dropdown:: Semantics-Aware Layers
    :icon: tag

    With an :class:`~torch_concepts.Annotations` object as ``in_concepts`` or
    ``out_concepts``, the layer knows the names and types of its concepts:

    - ``self.in_concepts`` (or ``out_concepts``) holds the full ``Annotations`` object.
    - ``self.in_concepts_shape`` still holds the corresponding integer (``annotations.size``).
    - Call ``self.annotate(x)`` (no arguments) to wrap the output as an
      ``AnnotatedTensor`` — this uses ``self.out_concepts`` if it is an ``Annotations``.
    - With ``in_concepts`` as ``Annotations``, an ``AnnotatedTensor`` passed as ``concepts``
      is read by name: the base class selects the concepts of the layer, in its order, and
      ``forward`` receives a plain tensor. If ``forward`` also takes ``embeddings``, the
      input must have the same concepts in the same order; otherwise an error is raised.

    Use the annotations inside the layer when you need per-concept branching, e.g. grouping
    columns by cardinality or type:

    .. code-block:: python

       class TypeAwareConceptLayer(ConceptLayer):
           def __init__(self, in_concepts: Annotations, out_concepts: int):
               super().__init__(in_concepts=in_concepts, out_concepts=out_concepts)
               # Build one head per concept type, from the columns of that type
               self.binary_idx = in_concepts.type_groups["binary"]["logits_idx"]
               self.binary_head = nn.Linear(len(self.binary_idx), out_concepts)
               # ... other heads

           def forward(self, concepts: torch.Tensor) -> torch.Tensor:
               return self.binary_head(concepts[:, self.binary_idx])

    For a complete example, see :class:`~torch_concepts.nn.MixConceptEmbeddingToConcept`. It
    requires ``Annotations`` for ``in_concepts`` to split the columns by cardinality and
    concept type.


.. dropdown:: Using a Layer inside a ParametricCPD
    :icon: gear

    In a :class:`~torch_concepts.nn.ParametricCPD`, a layer computes a parameter of the
    distribution. Pass it in ``parametrization``, under the name of that parameter:

    .. code-block:: python

       from torch.distributions import Bernoulli
       from torch_concepts import ConceptVariable
       from torch_concepts.nn import ParametricCPD
       from normed import NormedConceptToConcept   # the layer above

       genotype = ConceptVariable("genotype", type="categorical", size=3)
       smoking  = ConceptVariable("smoking", type="binary")

       cpd = ParametricCPD(
           smoking,
           Bernoulli,
           parents=[genotype],
           parametrization={
               "logits": NormedConceptToConcept(in_concepts=3, out_concepts=1),
           },
       )

    The CPD passes the values of concept parents to the layer as ``concepts``, and those of
    embedding parents as ``embeddings``.

    The ``parametrization`` dict key must match the distribution's constructor parameter
    (``logits`` or ``probs`` for ``Bernoulli``/``OneHotCategorical``, ``loc``/``scale`` for
    ``Normal``).


.. dropdown:: Registering the Layer
    :icon: package

    1. **Add the file.** Place your layer under the appropriate subdirectory:

       - ``torch_concepts/nn/modules/low/encoders/`` — if it maps from embeddings
       - ``torch_concepts/nn/modules/low/predictors/`` — if it maps from concept scores
       - Create a new subdirectory if neither fits.

    2. **Export it.** Add the class to ``torch_concepts/nn/__init__.py``:

       .. code-block:: python

          from .modules.low.predictors.normed import NormedConceptToConcept
          __all__ = [..., "NormedConceptToConcept"]

    3. **Document it.** Add the class name to the ``Encoders`` or ``Predictors``
       autosummary table in ``doc/modules/low_level_api.rst``.

    4. **Test it.** Add a test in ``tests/nn/modules/low/`` that checks the output shape
       for both ``int`` and ``Annotations`` inputs, and that ``AnnotatedTensor`` is returned
       when ``out_concepts`` is an ``Annotations``.


Next Steps
----------

- See how layers compose into probabilistic models: :doc:`Contributing a New Model <contributing_model>`.
- Browse the Low-Level API reference: :doc:`Low-Level API </modules/low_level_api>`.
- Check existing layer implementations in ``torch_concepts/nn/modules/low/``.
