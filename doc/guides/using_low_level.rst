.. |pyc_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pyc.svg
   :width: 20px
   :align: middle

.. |pytorch_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pytorch.svg
   :width: 20px
   :align: middle


Semantic primitives and Interventions
======================================

The Low-Level API provides composable building blocks for concept-based neural networks,
using a pure |pytorch_logo| PyTorch interface. It is the right entry point if you are
comfortable with PyTorch and want to assemble interpretable architectures by hand.

.. image:: /_static/img/api_levels/low_level.png
   :alt: Overview of the PyC Low-Level API
   :align: center
   :width: 100%

|

The core building blocks of this API level are:

- **Annotations** — give names and types to the concepts on a tensor axis.
- **Annotated Tensors** — tensors that carry their concept annotations along.
- **PyC layers** — semantics-aware layers that produce concepts.
- **Interventions** — modules to temporarily override layers.
- **Functionals** — evaluation metrics and other stateless operations.

Expand each block below for an explanation and an example of how to use it.


.. dropdown:: Annotations
    :icon: tag

    :class:`~torch_concepts.Annotations` give semantic meaning to the concept dimension of a
    tensor, so that a concept can be referred to by name instead of by column index. They store the
    ordered ``labels``, their ``types`` (``binary``, ``categorical`` or ``continuous``), their
    ``cardinalities`` (``1`` for a binary or continuous concept, the number of classes for a
    categorical one), and optionally the names of the ``states`` of each concept.

    .. code-block:: python

       import torch_concepts as pyc

       annotations = pyc.Annotations(
           labels=["smoking", "genotype", "tar", "cancer"],
           cardinalities=[1, 3, 1, 1],
           types=["binary", "categorical", "continuous", "binary"],
       )

       # Access a single concept's properties by name
       genotype = annotations.concept("genotype")
       print(genotype.cardinality, genotype.type)   # 3 categorical


.. dropdown:: Annotated Tensors
    :icon: package

    An :class:`~torch_concepts.AnnotatedTensor` pairs a plain :class:`torch.Tensor` with an
    :class:`~torch_concepts.Annotations` describing one of its axes. By default this is the
    **last** axis. If the tensor has more than 2 dimensions, ``axis`` must be given explicitly, e.g.
    ``axis=1`` for the concept axis of a ``(batch, concepts, embedding)`` tensor.
    Columns can then be selected **by concept name** or **by type**. The annotation is kept by
    tensor methods and operators that leave the annotated axis unchanged, including ``.to(...)``.
    ``torch.*`` functions and ``torch.nn`` modules return plain tensors.

    .. code-block:: python

       import torch
       import torch_concepts as pyc

       tensor = pyc.AnnotatedTensor(
           data=torch.randn(10, 6),   # (batch_size, sum(cardinalities))
           annotations=annotations,
       )

       smoking     = tensor["smoking"]              # slice by concept name
       two_of_them = tensor["smoking", "tar"]        # slice by several names at once
       binary      = tensor.binary()                 # sub-tensor of binary concepts (or None)
       categorical = tensor.categorical()             # sub-tensor of categorical concepts (or None)

    Several annotated tensors can be concatenated along the annotated axis with
    ``union_with``, which also merges their annotations. An error is raised if a concept appears in
    more than one tensor. With ``strict=False``, the columns of the first tensor are kept instead.
    ``register_plate_label`` assigns one name to a group of concepts, which can then be selected
    together. Each concept in the group can still be selected individually:

    .. code-block:: python

       other_tensor = pyc.AnnotatedTensor(
           data=torch.randn(10, 1),
           annotations=pyc.Annotations(labels=["age"], cardinalities=[1], types=["continuous"]),
       )
       merged = tensor.union_with(other_tensor)   # concat + merge annotations

       tensor.register_plate_label("concepts", ["smoking", "genotype", "tar"])
       tensor["concepts"]   # -> smoking | genotype | tar, as one block
       tensor["genotype"]   # -> still individually addressable


.. dropdown:: PyC layers
    :icon: stack

    Concept layers extend ``ConceptLayer``. They take **concept scores**, **embeddings**, or
    both as input, and return **concept scores**. Passing ``Annotations`` instead of an integer for ``in_concepts`` or
    ``out_concepts`` makes the layer **semantics-aware**: it knows concept names, cardinalities,
    and types, and can annotate its output as an ``AnnotatedTensor``.

    Layer names follow the pattern ``<OperationType><InputType>To<OutputType>``, so
    ``LinearEmbeddingToConcept`` maps embeddings to concepts and
    ``LinearConceptToConcept`` maps concepts to concepts:

    .. code-block:: python

       import torch
       import torch_concepts as pyc

       encoder = pyc.nn.LinearEmbeddingToConcept(in_embeddings=64, out_concepts=5)
       predictor = pyc.nn.LinearConceptToConcept(in_concepts=5, out_concepts=1)

       x = torch.randn(32, 64)
       concepts = encoder(embeddings=x)
       tasks = predictor(concepts=concepts)

    ``MixConceptEmbeddingToConcept`` combines concept activations with concept embeddings, as in
    concept embedding models. It requires ``Annotations`` for ``in_concepts``, because concepts of
    different types are combined with their embeddings in different ways:

    .. code-block:: python

       import torch
       import torch_concepts as pyc
       from torch_concepts.nn import MixConceptEmbeddingToConcept

       annotations = pyc.Annotations(
           labels=["smoking", "genotype", "tar", "cancer"],
           cardinalities=[1, 3, 1, 1],
           types=["binary", "categorical", "continuous", "binary"],
       )
       predictor = MixConceptEmbeddingToConcept(
           in_concepts=annotations,   # type-aware: uses cardinalities and types
           in_embeddings=16,
           out_concepts=1,
       )
       concepts   = torch.rand(32, 6)         # probabilities, (batch, sum(cardinalities))
       embeddings = torch.randn(32, 6, 16)    # (batch, sum(cardinalities), emb_size)
       tasks = predictor(concepts=concepts, embeddings=embeddings)

    ``pyc.nn.Sequential`` extends ``torch.nn.Sequential`` so that its **first module can accept
    multiple inputs** (e.g. ``concepts`` and ``embeddings``). Every subsequent module still
    receives a single tensor. It also accepts an optional ``out_concepts: Annotations``,
    which its ``annotate`` method uses to turn an output into an ``AnnotatedTensor``:

    .. code-block:: python

       annotations = pyc.Annotations(labels=["c1", "c2"], cardinalities=[1, 1])
       pipeline = pyc.nn.Sequential(
           pyc.nn.MixConceptEmbeddingToConcept(in_concepts=annotations, in_embeddings=16, out_concepts=2),
           torch.nn.ReLU(),
           out_concepts=annotations,   # used by annotate()
       )
       concepts   = torch.rand(32, 2)
       embeddings = torch.randn(32, 2, 16)
       out = pipeline(concepts=concepts, embeddings=embeddings)   # first layer takes both inputs
       out = pipeline.annotate(out)                               # AnnotatedTensor

    Graph learners are special layers that discover relationships between concepts:

    .. code-block:: python

       wanda = pyc.nn.WANDAGraphLearner(
           row_labels=['c1', 'c2', 'c3'],
           col_labels=['task A', 'task B', 'task C'],
       )
       print(wanda.weighted_adj.shape)   # learnable adjacency tensor


.. dropdown:: Putting it Together: Concept Bottleneck Model
    :icon: rocket

    A CBM is an encoder feeding a predictor. During training, supervise both
    concept and task predictions:

    .. code-block:: python

       import torch
       import torch.nn.functional as F
       import torch_concepts as pyc

       encoder   = pyc.nn.LinearEmbeddingToConcept(in_embeddings=64, out_concepts=5)
       predictor = pyc.nn.LinearConceptToConcept(in_concepts=5, out_concepts=1)

       x      = torch.randn(32, 64)
       c_true = torch.randint(0, 2, (32, 5)).float()
       y_true = torch.randint(0, 2, (32, 1)).float()

       concepts = encoder(embeddings=x)
       tasks    = predictor(concepts=concepts)
       loss = F.binary_cross_entropy_with_logits(concepts, c_true) \
            + F.binary_cross_entropy_with_logits(tasks, y_true)


.. dropdown:: Interventions
    :icon: tools

    ``InterventionModule`` wraps a layer. The wrapped layer is called in the same way as the
    original one, but returns modified values for the selected concepts.

    - A **strategy** decides *how* to intervene. Two kinds are supported:

      - **Concept strategies** (``ConceptInterventionStrategy``): override the layer's
        *output* concept values — e.g. ``DoIntervention`` (set to a constant) or
        ``GroundTruthIntervention`` (set to ground-truth labels).
      - **Mechanism strategies** (``ModuleInterventionStrategy``): modify the layer's
        *weights and connections* — e.g. ``PositiveWeightsIntervention`` (force positive
        weights, making the layer monotonic).

    - An optional **policy** decides *which* concepts are targeted — e.g. ``UniformPolicy``
      (all, the default), ``UncertaintyInterventionPolicy`` (least certain), ``GradientPolicy``
      (most influential).

    ``GradientPolicy`` ranks concepts by the absolute gradient of a downstream output, e.g. a task,
    with respect to each concept. The gradients are supplied through the ``build_context`` argument.

    An intervention replaces the output of a layer, so the new values must be on the scale of that
    output. The encoder below outputs **logits**, where large positive and large negative values
    correspond to probabilities close to 1 and 0, respectively, and ``0.0`` corresponds to a
    probability of 0.5. Ground-truth labels can be converted with ``torch.logit(labels, eps=1e-6)``.

    .. code-block:: python

       from torch_concepts.nn import InterventionModule, DoIntervention

       intervened = InterventionModule(
           original_module=encoder,
           intervention_strategy=DoIntervention(constants=10.0),   # logit, probability close to 1
           out_concepts_to_intervene_on=[0, 2],   # target concepts 0 and 2
       )
       concepts = intervened(embeddings=x)   # same interface as encoder
       tasks = predictor(concepts=concepts)

    The context manager :func:`~torch_concepts.nn.intervention` applies an intervention to a layer, or
    to a whole model, for the duration of a ``with`` block:

    .. code-block:: python

       from torch_concepts.nn import intervention

       with intervention(encoder, DoIntervention(constants=10.0), [0, 2]):
           tasks = predictor(concepts=encoder(embeddings=x))


.. dropdown:: Functionals
    :icon: zap

    :mod:`torch_concepts.nn.functional` collects **stateless operations** used inside and
    alongside PyC layers: interpretable read-outs, differentiable selection, and post-hoc
    evaluation metrics.

    .. code-block:: python

       from torch_concepts.nn import functional as F

       # NCC: average number of concepts that explain 95% of each prediction
       ncc = F.number_of_contributing_concepts(predictor.predictor.weight, concepts)


Next Steps
----------

- Browse the full :doc:`Low-Level API reference </modules/low_level_api>`.
- Move up to compose layers into :doc:`Interpretable Probabilistic Models <using_mid_level>`.
- Browse the :doc:`low-level examples </auto_examples/low_level/index>`.
