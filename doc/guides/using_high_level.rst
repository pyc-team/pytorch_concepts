.. |pyc_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pyc.svg
   :width: 20px
   :align: middle

.. |pytorch_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pytorch.svg
   :width: 20px
   :align: middle

.. |pl_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/lightning.svg
    :width: 20px
    :align: middle


Out-of-the-box Models
=====================

The High-Level API provides concept-based models out-of-the-box.
It is the right entry point for users who need a model without assembling it themselves.

Working at this level involves three building blocks:

- **Models** — ready-to-use interpretable concept-based models.
- **Losses & Metrics** — objectives and metrics defined for each concept type.
- **Training** — a manual |pytorch_logo| PyTorch loop, or automatic |pl_logo| Lightning training.

All of them are configured with :class:`~torch_concepts.Annotations`, which describe your
concepts (see :doc:`Annotations <using_low_level>`).

Expand each block below for an explanation and an example.


.. dropdown:: Models
    :icon: rocket

    |pyc_logo| PyC provides ready-to-use interpretable models. Each of them combines a backbone with a
    mid-level probabilistic model.

    - :class:`~torch_concepts.nn.ConceptBottleneckModel` — the standard CBM.
    - :class:`~torch_concepts.nn.ConceptEmbeddingModel` — expressive CBM with concept embeddings (CEM).
    - :class:`~torch_concepts.nn.GraphConceptBottleneckModel` — graph-structured CBM.
    - :class:`~torch_concepts.nn.CausallyReliableConceptBottleneckModel` — causally reliable CBM variant.
    - :class:`~torch_concepts.nn.ConceptMemoryReasoner` — predicts the task with learned logic rules (CMR).
    - :class:`~torch_concepts.nn.DeepConceptReasoner` — predicts the task with a logic rule generated per sample (DCR).
    - :class:`~torch_concepts.nn.ConceptBottleneckVAE` — generative model with a concept bottleneck (CB-VAE).
    - :class:`~torch_concepts.nn.ConditionalVAE` — generative baseline conditioned on the concepts (CVAE).
    - :class:`~torch_concepts.nn.BlackBoxModel` — non-interpretable baseline for comparison.

    All models take an ``input_size``, ``annotations``, and model-specific parameters.
    The ``query`` argument lists the variables to compute. A forward pass returns an
    :class:`~torch_concepts.nn.InferenceOutput` with the predicted parameters: ``out.logits`` for
    binary and categorical variables, ``out.loc`` and ``out.scale`` for normally distributed ones. Each of
    them can be indexed by variable name, e.g. ``out.logits['c1']``.

    .. code-block:: python

       import torch
       import torch_concepts as pyc
       from torch_concepts.nn import ConceptBottleneckModel, MLP

       annotations = pyc.Annotations(
           labels=["smoking", "genotype", "tar", "cancer"],
           cardinalities=[1, 3, 1, 1],
           types=["binary", "categorical", "continuous", "binary"],
       )
       n_features = 64

       model = ConceptBottleneckModel(
           input_size=n_features,
           annotations=annotations,
           task_names=['cancer'],
           backbone=MLP(input_size=n_features, hidden_size=128, n_layers=1),
           latent_size=128,
       )

       x = torch.randn(16, n_features)
       out = model(input=x, query=['smoking', 'genotype', 'tar', 'cancer'])
       smoking_logits = out.params['smoking']['logits']    # (16, 1)
       genotype_logits = out.params['genotype']['logits']  # (16, 3)
       cancer_logits  = out.params['cancer']['logits']     # (16, 1)


.. dropdown:: Losses & Metrics
    :icon: flame

    :class:`~torch_concepts.nn.ConceptLoss` and :class:`~torch_concepts.nn.ConceptMetrics` are
    **type-aware**, i.e., each concept is evaluated with the objective or the metrics configured for its
    type (binary, categorical or continuous).

    **Basic usage.** Pass one loss per type:

    .. code-block:: python

       import torch
       from torch_concepts.nn import ConceptLoss

       loss = ConceptLoss(
           binary=torch.nn.BCEWithLogitsLoss(),
           categorical=torch.nn.CrossEntropyLoss(),
           continuous=torch.nn.MSELoss(),
       )

    Several terms can be combined and weighted for each type, and other terms can be added to concept
    supervision. See :doc:`Losses <using_loss>` for details.

    **Metrics.** :class:`~torch_concepts.nn.ConceptMetrics` takes a dictionary of metrics for each type.
    Any `torchmetrics <https://torchmetrics.readthedocs.io>`_ metric can be used, including custom ones.
    For categorical concepts, pass a ``(MetricClass, kwargs)`` tuple, and ``num_classes`` is set
    automatically from the annotations:

    .. code-block:: python

       from torchmetrics import MeanSquaredError
       from torchmetrics.classification import BinaryAccuracy, BinaryAUROC, MulticlassAccuracy
       from torch_concepts.nn import ConceptMetrics

       metrics = ConceptMetrics(
           annotations=annotations,
           binary={
               'accuracy': BinaryAccuracy(),
               'auroc':    BinaryAUROC(),
           },
           categorical={
               'accuracy': (MulticlassAccuracy, {'average': 'micro'}),
           },
           continuous={'mse': MeanSquaredError()},
           per_concept=True,   # a MetricCollection per individual concept
           summary=True,       # also a MetricCollection per type (SUMMARY-binary_*, ...)
       )


.. dropdown:: Training
    :icon: workflow

    High-level models support two training modes.

    **Manual PyTorch.** Instantiate the model without Lightning and write your own loop:

    .. code-block:: python

       import torch
       from torch_concepts.nn import ConceptBottleneckModel, ConceptLoss, MLP

       model = ConceptBottleneckModel(
           input_size=n_features,
           annotations=annotations,
           task_names=['cancer'],
           backbone=MLP(input_size=n_features, hidden_size=128, n_layers=1),
           latent_size=128,
       )
       loss_fn = ConceptLoss(
           binary=torch.nn.BCEWithLogitsLoss(),
           categorical=torch.nn.CrossEntropyLoss(),
           continuous=torch.nn.MSELoss(),
       )

       # Placeholder data: replace with your own
       x_train = torch.randn(256, n_features)
       labels = torch.stack([            # a (N, 4) tensor, one column per concept
           torch.randint(0, 2, (256,)),  # smoking: 0 or 1
           torch.randint(0, 3, (256,)),  # genotype: class index
           torch.randn(256),             # tar: real value
           torch.randint(0, 2, (256,)),  # cancer: 0 or 1
       ], dim=1)
       c_train = pyc.AnnotatedTensor(labels, annotations.to_concept_space())
       query = ['smoking', 'genotype', 'tar', 'cancer']
       optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

       model.train()
       for epoch in range(500):
           optimizer.zero_grad()
           out = model(input=x_train, query=query)
           loss = loss_fn(out, c_train)
           loss.backward()
           optimizer.step()

    **PyTorch Lightning.** Pass ``lightning=True`` together with a ``loss`` (a |pyc_logo|
    :class:`~torch_concepts.nn.ConceptLoss`, which wraps standard |pytorch_logo| PyTorch losses, or
    another PyC loss), optional ``metrics``, and an optimizer; then hand the model and a datamodule
    to a ``Trainer``:

    .. code-block:: python

       from pytorch_lightning import Trainer
       from torch_concepts.data.base.dataset import ConceptDataset
       from torch_concepts.data.base.datamodule import ConceptDataModule

       dataset = ConceptDataset(x_train, labels, annotations=annotations)
       datamodule = ConceptDataModule(dataset=dataset, batch_size=64)

       model = ConceptBottleneckModel(
           input_size=n_features,
           annotations=annotations,
           task_names=['cancer'],
           backbone=MLP(input_size=n_features, hidden_size=128, n_layers=1),
           latent_size=128,
           lightning=True,
           loss=loss_fn,
           metrics=metrics,
           optim_class=torch.optim.AdamW,
           optim_kwargs={'lr': 0.02},
       )

       trainer = Trainer(max_epochs=100)
       trainer.fit(model, datamodule=datamodule)

    The query is built automatically at each step. During training it includes the ground-truth
    concepts, which engines such as :class:`~torch_concepts.nn.IndependentInference` use for teacher
    forcing. During validation and test the ground-truth concepts are not provided to the model.
    To change this behavior, override ``prepare_query`` or ``prepare_evidence``. Both receive the batch
    and the current split (``step``).


.. dropdown:: Putting It Together: Concept Bottleneck Model
    :icon: package

    A complete, end-to-end Lightning pipeline on a toy dataset with concepts ``A``, ``B`` and
    ``C = NOT B``, and task ``D = A AND C``:

    .. code-block:: python

       import torch
       from pytorch_lightning import Trainer

       from torch_concepts import seed_everything
       from torch_concepts.nn import ConceptBottleneckModel, ConceptLoss, MLP
       from torch_concepts.data import ToyDataset
       from torch_concepts.data.base.datamodule import ConceptDataModule

       seed_everything(42)

       # Data
       dataset = ToyDataset(dataset='checkmark', seed=42, n_gen=10000)
       datamodule = ConceptDataModule(dataset=dataset, batch_size=2048,
                                      val_size=0.1, test_size=0.2, seed=42)
       annotations = dataset.annotations
       n_features = dataset.input_data.shape[1]

       # Type-aware loss
       loss = ConceptLoss(
           binary=torch.nn.BCEWithLogitsLoss(),
           categorical=torch.nn.CrossEntropyLoss(),
       )

       # Model (Lightning mode)
       model = ConceptBottleneckModel(
           input_size=n_features,
           annotations=annotations,
           task_names=['D'],
           backbone=MLP(input_size=n_features, hidden_size=128, n_layers=1),
           latent_size=128,
           lightning=True,
           loss=loss,
           optim_class=torch.optim.AdamW,
           optim_kwargs={'lr': 0.02},
       )

       # Train
       trainer = Trainer(max_epochs=100)
       trainer.fit(model, datamodule=datamodule)

       # Accuracy of each concept and of the task on the test split
       test = datamodule.testset.indices
       c_test = dataset.concepts[test]
       model.eval()
       with torch.no_grad():
           out = model(query=['A', 'B', 'C', 'D'], input=dataset.input_data[test])
       for name in ['A', 'B', 'C', 'D']:
           accuracy = ((out.logits[name] > 0) == c_test[name]).float().mean()
           print(f"{name}: {accuracy:.2f}")

    The task predictor of this model is linear in the concepts. It can therefore represent this task,
    but not nonlinear functions such as the XOR of two concepts, which require a more expressive
    model such as :class:`~torch_concepts.nn.ConceptEmbeddingModel`.


Next Steps
----------

- Browse the full :doc:`High-Level API reference </modules/high_level_api>`.
- Customise the :doc:`Interpretable Probabilistic Models <using_mid_level>` behind these models.
- Run experiments without code using :doc:`Conceptarium <using_conceptarium>`.
