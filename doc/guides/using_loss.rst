.. |pyc_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pyc.svg
   :width: 20px
   :align: middle

.. |pytorch_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pytorch.svg
   :width: 20px
   :align: middle

.. |pl_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/lightning.svg
    :width: 20px
    :align: middle


Losses
======

A loss in |pyc_logo| PyC takes the **whole output** of a model. It can therefore select each
concept by name, apply a different objective to each concept *type*, and combine several terms.

Three classes cover most objectives:

- :class:`~torch_concepts.nn.ConceptLoss` — the loss for concept supervision, with one
  objective per concept **type** (binary, categorical, continuous).
- :class:`~torch_concepts.nn.ConceptSubset` — restricts a loss to a **named
  group** of concepts, e.g. the tasks, so that the group can have its own weight.
- :class:`~torch_concepts.nn.CompositeLoss` — a **weighted sum** of terms, e.g. the
  reconstruction and KL terms of an ELBO.

Expand each block below for an explanation and an example.


.. dropdown:: Inputs of a loss
    :icon: package

    Every loss, built-in or custom, is called as ``loss(input, target=None, model=None)``:

    ::

        input = InferenceOutput  ←  model(query=..., evidence=...)
          ├── params         predicted distribution parameters, by parameter ('logits', 'loc', ...) or by variable name
          ├── guide_params   parameters of the approximate posterior (the guide) in variational inference
          ├── samples        sampled values, by variable name
          └── probabilities  P(query | evidence), one value per query
        target = dict of batch tensors: the concept ground truth under 'c', the inputs under their batch keys ('x')
        model = the module being trained

    A term uses only the arguments it needs. For example, concept supervision compares ``input`` with
    ``target['c']``, a reconstruction term compares ``input`` with ``target['x']``, and a penalty on
    the weights reads ``model``.

    With |pl_logo| Lightning, all three arguments are passed automatically, and ``target`` is built by
    the ``prepare_target(batch)`` method of the model, which can be overridden. In a manual training
    loop, they are passed explicitly. If ``target`` is an :class:`~torch_concepts.AnnotatedTensor`, it
    is interpreted as the ground truth of the concepts, so ``loss_fn(out, c)`` is sufficient for
    concept supervision.

    If a training step calls ``query`` several times, merge the outputs with
    :meth:`~torch_concepts.nn.InferenceOutput.union_with` before computing the loss. If the same
    variable appears in more than one output, rename it first with
    :meth:`~torch_concepts.nn.InferenceOutput.rename_variable`.


.. dropdown:: ConceptLoss
    :icon: flame

    :class:`~torch_concepts.nn.ConceptLoss` is the loss for concept
    supervision. It compares each queried concept with its ground truth, using the
    objective configured for the **type** of the concept.

    .. code-block:: python

       import torch
       from torch_concepts.nn import ConceptLoss

       loss_fn = ConceptLoss(
           binary=torch.nn.BCEWithLogitsLoss(),
           categorical=torch.nn.CrossEntropyLoss(),
           continuous=torch.nn.MSELoss(),
       )

    **Predicted parameter.** The loss is computed on the first parameter found in the output of the
    model: ``logits`` and then ``probs`` for binary and categorical concepts, ``loc`` and then ``value``
    for continuous ones. A specific parameter can be selected with ``binary_param``,
    ``categorical_param`` or ``continuous_param``, for example when the model predicts probabilities:

    .. code-block:: python

       from torch_concepts.nn import NLLProbLoss

       loss_fn = ConceptLoss(categorical=NLLProbLoss(), categorical_param='probs')

    **Several terms for one type.** Each type accepts a list of modules, which are summed with the
    given weights. In this example, a regularizer is added to the binary concepts only:

    .. code-block:: python

       from torch_concepts.nn import ConceptLoss, L1LogitRegularizer

       loss_fn = ConceptLoss(
           binary=[torch.nn.BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.05)],
           binary_weights=[1.0, 0.5],           # L1 on the binary logits only
           categorical=torch.nn.CrossEntropyLoss(),
       )
       # ConceptLoss(binary=[BCEWithLogitsLoss + 0.5*L1LogitRegularizer],
       #             categorical=CrossEntropyLoss)

    **Arguments of a term.** Each term receives only the arguments named in its ``forward``
    signature. The available arguments are ``input``, ``target``, ``padding_mask`` (categorical
    concepts with different numbers of classes) and ``scale`` (continuous concepts):

    .. code-block:: python

       class PenalizeLarge(torch.nn.Module):
           def forward(self, input):          # the target is not needed
               return input.abs().mean()

       loss_fn = ConceptLoss(
           binary=[torch.nn.BCEWithLogitsLoss(), PenalizeLarge()],
       )
       # BCEWithLogitsLoss receives (input, target), PenalizeLarge receives (input)

    **Annotated tensors as input.** ``ConceptLoss`` also accepts the predictions as an
    :class:`~torch_concepts.AnnotatedTensor`, e.g. the output of a low-level layer:
    ``loss_fn(preds, c)``. The other PyC losses need the ``InferenceOutput`` of a model.


.. dropdown:: ConceptSubset
    :icon: filter

    :class:`~torch_concepts.nn.ConceptSubset` restricts a loss to a **named
    group** of concepts. It can be used, for example, to weight tasks differently from the other
    concepts.

    The group is defined by either ``names`` (the concepts to include) or ``exclude`` (the concepts to
    leave out):

    .. code-block:: python

       from torch_concepts.nn import ConceptLoss, ConceptSubset

       tasks = ConceptSubset(
           ConceptLoss(binary=torch.nn.BCEWithLogitsLoss()),
           names=['PropCost'],
       )


.. dropdown:: CompositeLoss
    :icon: stack

    :class:`~torch_concepts.nn.CompositeLoss` is a **weighted sum** of terms
    that each receive the **whole output**. It is used for objectives with several terms, such as an
    ELBO, or a loss with separate weights for concepts and tasks:

    .. math::

        \text{total} = \sum_j w_j \cdot \text{term}_j(\text{whole output})

    **Combining independent terms.** Terms that do not refer to a single concept type, such as a
    global penalty, are defined as a :class:`~torch_concepts.nn.PyCLoss` and added to the
    ``CompositeLoss``:

    .. code-block:: python

       from torch_concepts.nn import CompositeLoss, ConceptLoss, PyCLoss

       class GlobalLogitL1(PyCLoss):
           """L1 penalty on all logits."""
           def forward(self, input, target=None, model=None):
               return 0.01 * input.logits.tensor.abs().mean()

       loss_fn = CompositeLoss(
           terms=[ConceptLoss(binary=torch.nn.BCEWithLogitsLoss(),
                              categorical=torch.nn.CrossEntropyLoss()),
                  GlobalLogitL1()],
           weights=[1.0, 1.0],
           names=['supervision', 'global_l1'],   # used when printing and logging the terms
       )
       # CompositeLoss(supervision + global_l1)

    **Combining groups of concepts.** Concepts and tasks can have separate weights:

    .. code-block:: python

       from torch_concepts.nn import ConceptSubset

       supervision = dict(binary=torch.nn.BCEWithLogitsLoss(),
                          categorical=torch.nn.CrossEntropyLoss())

       loss_fn = CompositeLoss(
           terms=[ConceptSubset(ConceptLoss(**supervision), exclude=['PropCost']),
                  ConceptSubset(ConceptLoss(**supervision), names=['PropCost'])],
           weights=[0.5, 1.0],
           names=['concepts', 'task'],
       )
       # CompositeLoss(0.5*concepts + task)

    :class:`~torch_concepts.nn.WeightedConceptLoss` (concepts vs. tasks) and
    :class:`~torch_concepts.nn.DepthWeightedConceptLoss` (one group per depth
    level of a :class:`~torch_concepts.ConceptGraph`) provide these combinations directly.

    **Nesting.** ``CompositeLoss`` and ``ConceptSubset`` are both a
    :class:`~torch_concepts.nn.PyCLoss` and can be nested:

    - a ``CompositeLoss`` term may itself be a ``CompositeLoss``, a
      ``ConceptSubset`` or a ``ConceptLoss``;
    - a ``ConceptSubset`` may wrap a ``ConceptLoss`` **or** a ``CompositeLoss``;
    - the terms of a ``ConceptLoss`` must be plain |pytorch_logo| ``nn.Module`` losses, and cannot be
      a ``PyCLoss``.

    **Optional and scheduled terms.** An entry of ``terms`` that is ``None`` is ignored, together with
    its weight and name. A term can therefore be made optional, e.g.
    ``OrthogonalityLoss(...) if use_unknown else None``. The ``weights`` can be modified during
    training. For example, the callback :class:`~torch_concepts.nn.LossWeightWarmup` gradually increases
    the weight of a term over the first epochs.

    .. note::

       A penalty listed under several types of a ``ConceptLoss`` is computed separately for each type.
       To compute it once on all concepts, add it to a ``CompositeLoss``.


.. dropdown:: Monitoring and debugging a loss
    :icon: bug

    For a :class:`~torch_concepts.nn.CompositeLoss`,
    :meth:`~torch_concepts.nn.CompositeLoss.breakdown` returns each term's
    **weighted** contribution. The sum of these values is the total loss. Inspecting single terms can
    reveal problems that are not visible in the total, such as a KL term that collapses to zero. The
    example shows the terms of a concept bottleneck VAE (see below), where ``out`` is the output of the
    model for a batch with inputs ``x`` and concepts ``c``:

    .. code-block:: python

       for name, value in loss_fn.breakdown(out, {'x': x, 'c': c}).items():
           print(f"{name:24s} {value.item():.4f}")
       # MSEReconstructionLoss    412.8317
       # KLDivergenceLoss          18.4402
       # ConceptLoss                0.9137
       # OrthogonalityLoss          0.0521

    With |pl_logo| Lightning, the terms of a ``CompositeLoss`` are logged automatically alongside the
    total, as ``{split}_{term_name}_loss`` (e.g. ``train_kl_loss``, ``val_recon_loss``).

    Common errors:

    .. list-table::
       :widths: 38 62
       :header-rows: 1

       * - Error
         - Cause
       * - ``ConceptLoss has terms for [...] but scored nothing``
         - The output contains no parameters, or the target no concepts, of the configured types. Check
           the ``param_for_discrete_var`` attribute of the model and the concepts in the target.
       * - ``KeyError: 'x'`` or ``Label 'x' not found in axis labels``
         - A term needs an entry that is missing from ``target``. In a manual loop, pass
           ``{'x': x, 'c': c}`` instead of ``c`` alone.


.. dropdown:: Putting it together: an ELBO
    :icon: rocket

    The objective of a concept bottleneck VAE has four terms: the reconstruction of the input, the KL
    divergence between the approximate posterior and the prior of the latent ``z``, the supervision of
    the concepts, and an orthogonality penalty between the embeddings of the concepts and the
    ``unknown`` embedding, which captures the information not described by the concepts. In the
    example, ``model``, ``datamodule`` and ``concept_names`` are assumed to be already defined:

    .. code-block:: python

       import torch.nn as nn
       from pytorch_lightning import Trainer
       from torch_concepts.nn import (
           CompositeLoss, ConceptLoss, KLDivergenceLoss,
           LossWeightWarmup, MSEReconstructionLoss, OrthogonalityLoss,
       )

       loss = CompositeLoss(
           terms=[
               MSEReconstructionLoss(variable='input'),
               KLDivergenceLoss(latents=['z']),
               ConceptLoss(categorical=nn.CrossEntropyLoss()),
               OrthogonalityLoss('mixing', 'unknown', len(concept_names)),
           ],
           weights=[1.0, 1.0, 5.0, 1.0],
           names=['recon', 'kl', 'concepts', 'orth'],
       )
       # CompositeLoss(recon + kl + 5.0*concepts + orth)

       trainer = Trainer(max_epochs=100)
       trainer.fit(model, datamodule=datamodule)

    Each term is logged separately, as ``train_recon_loss``, ``train_kl_loss``, etc.


Next Steps
----------

- Browse the loss classes in the :doc:`API reference </modules/nn.loss>`.
- :doc:`Contributing a New Loss <contributing_loss>` — adding a term to the library.
- :doc:`Out-of-the-box Models <using_high_level>` — training with a loss attached.
- See the examples :doc:`Composing Losses </auto_examples/high_level/06_losses>` (per-type
  routing, concept groups and custom terms) and
  :doc:`Concept Bottleneck VAE </auto_examples/high_level/09_concept_bottleneck_vae>` (a full ELBO).
