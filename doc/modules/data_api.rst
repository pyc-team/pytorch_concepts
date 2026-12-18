Data
====

Datasets and Lightning data modules for concept-based learning. The docstrings of each class
below document their parameters and behaviour.

Base Classes
------------

See :doc:`Datasets </guides/using_data>` for how to use them, and
:doc:`concept generation </guides/using_generation>` for attaching generated
supervision to a dataset.

.. currentmodule:: torch_concepts.data.base

.. autosummary::
   :toctree: generated
   :template: generation_class.rst
   :nosignatures:

   ConceptDataset
   DynamicConceptDataset

.. autosummary::
   :toctree: generated
   :nosignatures:

   ConceptDataModule

``ConceptDataset.native_annotations`` exposes the declared native schema,
including categorical state names, independently of selected generated ground
truth. ``dataset.annotations`` describes the currently selected supervision;
``native_annotations`` is ``None`` for datasets without native labels. Native
values still use one column of class indices per categorical concept.

.. currentmodule:: torch_concepts.data

Datasets
--------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ToyDataset
   ToyDAGDataset
   BnLearnDataset
   CompletenessDataset
   CelebADataset
   PendulumDataset
   MNISTEvenOddDataset
   MNISTAdditionDataset
   ColorMNISTDataset
   ColorFashionMNISTDataset
   MNISTArithmeticDataset
   DSpritesRegressionDataset
   AWA2Dataset
   CUBDataset
   HAM10000Dataset
   WearDataset
   CBISDDSMDataset
   PneumothoraxDataset

Data Modules
------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ToyDAGDataModule
   BnLearnDataModule
   CompletenessDataModule
   CelebADataModule
   PendulumDataModule
   ColorMNISTDataModule
   ColorFashionMNISTDataModule
   MNISTArithmeticDataModule
   DSpritesRegressionDataModule
   AWA2DataModule
   CUBDataModule
   HAM10000DataModule
   WearDataModule
   CBISDDSMDataModule
   PneumothoraxDataModule

.. currentmodule:: torch_concepts.data.splitters

Splitters
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   RandomSplitter
   NativeSplitter
   CustomSplitter
   FixedIndicesSplitter
   InductiveSplitter
   TransductiveSplitter

Environment
-----------

.. module:: torch_concepts.env

Settings shared by the library, its examples and Conceptarium, read from environment
variables when the module is imported.

.. py:data:: CACHE

   Cache folder for datasets, embeddings and checkpoints: ``$PYC_CACHE`` if set, otherwise
   ``$XDG_CACHE_HOME/pyc``, otherwise ``~/.cache/pyc``. It is created on import.

.. py:data:: DATA_ROOT

   Folder where the examples store datasets; the same as :data:`CACHE`.

.. py:data:: HUGGINGFACEHUB_TOKEN

   Hugging Face token, read from ``HF_TOKEN``, ``HUGGINGFACE_HUB_TOKEN`` or
   ``HUGGINGFACEHUB_TOKEN``. Needed for gated models and datasets.

.. py:data:: OPENAI_API_KEY

   OpenAI API key, read from ``OPENAI_API_KEY``, for OpenAI models in concept generation.
