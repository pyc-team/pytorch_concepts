.. |pyc_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pyc.svg
   :width: 20px
   :align: middle

.. |pytorch_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pytorch.svg
   :width: 20px
   :align: middle


Contributing a New Dataset
==========================

This guide explains how to add a new dataset to |pyc_logo| PyC.
Every dataset in PyC follows the same contract: two file lists and four methods.
``download`` fetches raw files, ``build`` processes them into tensors, ``load_raw``
reads the processed files from disk, and ``load`` adds any final preprocessing before
handing data to the rest of the library. The caching layer in the base class means
each step runs only once per configuration, unless the on-disk files are missing.


.. dropdown:: Dataset Class
   :icon: database

   **Inheritance**

   Every dataset extends :class:`~torch_concepts.data.base.ConceptDataset`, from
   ``torch_concepts.data.base``. The base class owns ``input_data``, ``concepts``, ``annotations``, and ``graph``.
   Your job is to populate them by calling ``super().__init__`` at the end of your
   ``__init__``.

   **The abstract methods and file lists**

   +-------------------------+-------------------------------------------------------+
   | Method / property       | What it must do                                       |
   +=========================+=======================================================+
   | ``raw_filenames``       | Return a list of raw file names (empty if nothing     |
   |                         | needs to be downloaded).                              |
   +-------------------------+-------------------------------------------------------+
   | ``processed_filenames`` | Return a list of processed file names written by      |
   |                         | ``build()``. The base class uses these to decide      |
   |                         | whether ``build()`` needs to run.                     |
   +-------------------------+-------------------------------------------------------+
   | ``download()``          | Fetch raw files into ``self.root_dir``. Use           |
   |                         | ``download_url(url, self.root_dir)`` from             |
   |                         | ``torch_concepts.data.io``.                           |
   +-------------------------+-------------------------------------------------------+
   | ``build()``             | Call ``self.maybe_download()`` if there are raw       |
   |                         | files, read or generate the data, create              |
   |                         | :class:`~torch_concepts.Annotations`, and save        |
   |                         | everything to ``self.processed_paths``.               |
   +-------------------------+-------------------------------------------------------+
   | ``load_raw()``          | Call ``self.maybe_build()``, then load every          |
   |                         | processed file and return                             |
   |                         | ``(inputs, concepts, annotations, graph)``.           |
   +-------------------------+-------------------------------------------------------+
   | ``load()``              | Call ``load_raw()``, add any extra preprocessing,     |
   |                         | return the same four-tuple.                           |
   +-------------------------+-------------------------------------------------------+

   ``maybe_build()`` runs ``build()`` only if this configuration has not been built
   yet, and ``maybe_download()`` runs ``download()`` only if a raw file is missing.

   **Complete worked example**

   The dataset below is a minimal but real example. It generates a synthetic dataset
   with three concept types (binary, categorical, continuous), a downstream task, and
   a causal graph. It can serve as a copy-paste starting point.

   .. code-block:: python

      # torch_concepts/data/datasets/my_dataset.py
      import os
      import logging
      import pandas as pd
      import torch
      from typing import List, Optional

      from torch_concepts.annotations import Annotations
      from torch_concepts.data.base import ConceptDataset
      from torch_concepts.env import DATA_ROOT

      logger = logging.getLogger(__name__)


      class MyDataset(ConceptDataset):
          """Synthetic dataset with mixed concept types.

          Parameters
          ----------
          root : str, optional
              Directory where processed files are stored. Defaults to
              ``~/.cache/pyc/my_dataset`` (or ``$PYC_CACHE/my_dataset``).
          seed : int, default 42
              Seed of the data generation.
          n_gen : int, default 5000
              Number of samples to generate.
          concept_subset : list of str, optional
              If provided, only this subset of concepts is kept after loading.
          """

          # The constructor arguments that change the stored data: each combination
          # of their values gets its own cache folder, root_dir/<hash> (see Caching).
          cache_keys = ("seed", "n_gen")

          def __init__(
              self,
              root: str = None,
              seed: int = 42,
              n_gen: int = 5000,
              concept_subset: Optional[List[str]] = None,
          ):
              self.seed = seed
              self.n_gen = n_gen

              if root is None:
                  root = os.path.join(DATA_ROOT, "my_dataset")
              self.root = root

              input_data, concepts, annotations, graph = self.load()

              super().__init__(
                  input_data=input_data,
                  concepts=concepts,
                  annotations=annotations,
                  graph=graph,
                  concept_names_subset=concept_subset,
                  name="MyDataset",
              )

          # ------------------------------------------------------------------
          # File lists
          # ------------------------------------------------------------------

          @property
          def raw_filenames(self) -> List[str]:
              # Nothing to download — data is generated programmatically.
              return []

          @property
          def processed_filenames(self) -> List[str]:
              return [
                  "inputs.pt",
                  "concepts.h5",
                  "annotations.pt",
                  "graph.h5",
              ]

          # ------------------------------------------------------------------
          # Download (nothing to do for synthetic data)
          # ------------------------------------------------------------------

          def download(self):
              pass  # no remote files

          # ------------------------------------------------------------------
          # Build: generate data, create Annotations, save everything
          # ------------------------------------------------------------------

          def build(self):
              # A generator of its own: the same seed gives the same data,
              # whatever ran before (the global one moves with other code).
              g = torch.Generator().manual_seed(self.seed)

              # --- generate raw tensors -----------------------------------------
              n = self.n_gen

              # binary concept: 0 or 1
              smoker = torch.bernoulli(torch.full((n,), 0.4), generator=g)

              # categorical concept: 3 genotype states (one-hot stored as int index)
              genotype = torch.multinomial(
                  torch.tensor([0.5, 0.3, 0.2]).expand(n, -1),
                  num_samples=1,
                  generator=g,
              ).squeeze(1).float()

              # continuous concept: tar level
              tar = torch.randn(n, generator=g) * 0.5 + smoker * 2.0

              # binary task: cancer risk
              logit = smoker * 1.5 + tar * 0.8 + (genotype == 2).float() * 1.0
              cancer = torch.bernoulli(torch.sigmoid(logit), generator=g)

              # input features: noisy version of the latent signal
              inputs = torch.stack(
                  [smoker, genotype, tar,
                   *torch.randn(3, n, generator=g)],
                  dim=1,
              )

              # concepts tensor: one column per concept/task
              concepts_df = pd.DataFrame({
                  "smoker":   smoker.numpy(),
                  "genotype": genotype.numpy(),
                  "tar":      tar.numpy(),
                  "cancer":   cancer.numpy(),
              })

              # --- build Annotations --------------------------------------------
              # cardinality: 1 = binary or scalar continuous,
              #              K = K-class categorical
              concept_names   = ["smoker", "genotype", "tar", "cancer"]
              cardinalities   = [1, 3, 1, 1]
              types           = ["binary", "categorical", "continuous", "binary"]

              # states: one label per column, i.e. the class names of a
              # categorical concept, and a single label for a binary or
              # continuous one
              states = [
                  ["smoker"],                           # smoker (binary)
                  ["wild-type", "het", "hom"],          # genotype
                  ["tar"],                              # tar (continuous)
                  ["cancer"],                           # cancer (binary)
              ]

              annotations = Annotations(
                  labels=concept_names,
                  cardinalities=cardinalities,
                  types=types,
                  states=states,
              )

              # --- causal graph -------------------------------------------------
              # rows = causes, columns = effects; 1 means "causes"
              graph = pd.DataFrame(
                  [[0, 0, 1, 1],   # smoker -> tar, cancer
                   [0, 0, 0, 1],   # genotype -> cancer
                   [0, 0, 0, 1],   # tar -> cancer
                   [0, 0, 0, 0]],  # cancer (sink)
                  index=concept_names,
                  columns=concept_names,
              )

              # --- save all four components (in self.processed_dir) ---------------
              torch.save(inputs, self.processed_paths[0])
              concepts_df.to_hdf(self.processed_paths[1], key="concepts", mode="w")
              torch.save(annotations, self.processed_paths[2])
              graph.to_hdf(self.processed_paths[3], key="graph", mode="w")

          # ------------------------------------------------------------------
          # Load
          # ------------------------------------------------------------------

          def load_raw(self):
              self.maybe_build()
              logger.info(f"Loading MyDataset from {self.processed_dir}")

              inputs      = torch.load(self.processed_paths[0], weights_only=False)
              concepts    = pd.read_hdf(self.processed_paths[1], "concepts")
              annotations = torch.load(self.processed_paths[2], weights_only=False)
              graph       = pd.read_hdf(self.processed_paths[3], "graph")

              return inputs, concepts, annotations, graph

          def load(self):
              # load_raw already handles all the work for this dataset.
              # Override here if you need to add preprocessing (e.g., normalization,
              # autoencoder embedding extraction) on top of the raw tensors.
              return self.load_raw()

   **Caching: cache_keys and cache_ignore**

   A dataset that takes a ``root`` caches its files there, and every other argument
   of its constructor goes in one of two class attributes:

   - ``cache_keys``: arguments that change the processed files or the inputs the
     dataset serves (and so the embeddings cached from them): a seed, a sample count,
     an image size, the arguments of an autoencoder, a transform applied when items
     are read.
   - ``cache_ignore``: arguments that change neither, e.g. which stored concept is
     the task.

   When in doubt, use ``cache_keys``: a needless key only costs a rebuild, while a
   missing one silently serves data built with other values. ``root``,
   ``concept_subset`` and ``label_descriptions`` go in neither list: ``root`` is
   where the cache lives, and ``build()`` stores every concept, which
   ``ConceptDataset`` subsets after loading. An argument left out of both lists
   raises a warning when the class is defined, and fails
   ``tests/test_dataset_cache.py``.

   The base class records the values of ``cache_keys`` as the constructor receives
   them (``self.build_config``), so they must be plain data: numbers, strings,
   lists, dicts, sets, arrays or tensors, or objects whose ``repr`` shows all their
   settings (e.g. torchvision transforms). A function is recorded by its name and
   source code: editing it rebuilds, but a global it reads is not recorded.
   Each combination of values gets its own folder, ``root_dir/<hash>/``
   (``self.processed_dir``), holding a ``config.json`` with those values;
   ``root_dir/catalogue.json`` lists every folder, so you can find the one you
   need. The base class creates the folder before ``build()`` and writes
   ``config.json`` after it returns, so an interrupted build is redone. For your
   code, this means:

   - Write everything ``build()`` produces, images included, under
     ``self.processed_dir``; ``self.processed_paths`` already point there.
   - Raw files stay in ``root_dir``, shared by every configuration. If a raw file
     depends on an argument (e.g. which network BnLearn downloads), put that
     argument in its file name.
   - ``precompute_embeddings`` caches embeddings in the configuration folder too, as
     ``<backbone.filename>_n<rows>.pt``. They are found by file name alone, so a
     custom or retrained backbone needs a ``filename`` of its own.

   **Downloading a remote file**

   If your dataset comes from a URL, use ``download_url`` from
   ``torch_concepts.data.io`` inside ``download()``:

   .. code-block:: python

      from torch_concepts.data.io import download_url

      @property
      def raw_filenames(self) -> List[str]:
          return ["my_data.csv.gz"]

      def download(self):
          url = "https://example.com/my_data.csv.gz"
          download_url(url, self.root_dir)   # saves to self.root_dir/<filename>

      def build(self):
          self.maybe_download()   # downloads only if a raw file is missing
          ...

   **Verifying the dataset**

   After writing the class, check it interactively before registering it:

   .. code-block:: python

      from torch_concepts.data.datasets.my_dataset import MyDataset

      ds = MyDataset(seed=0, n_gen=200)
      print(ds)
      # MyDataset(n_samples=200, n_features=(6,), n_concepts=4)

      # Concepts are regrouped by type: binary, categorical (fewest states
      # first), continuous. Look them up by name, not by position.
      print(ds.concept_names)
      # ['smoker', 'cancer', 'genotype', 'tar']

      print(ds.annotations.types)
      # ['binary', 'binary', 'categorical', 'continuous']

      sample = ds[0]
      print(sample["inputs"]["x"].shape)   # torch.Size([6])
      print(sample["concepts"]["c"].shape) # torch.Size([4])

      print(ds.graph.to_pandas())
      #           smoker  cancer  genotype  tar
      # smoker       0.0     1.0       0.0  1.0
      # cancer       0.0     0.0       0.0  0.0
      # genotype     0.0     1.0       0.0  0.0
      # tar          0.0     1.0       0.0  0.0


.. dropdown:: DataModule
   :icon: package

   A DataModule wraps a dataset and handles splitting, batching, and dataloaders for
   PyTorch Lightning (and plain PyTorch). Extend
   :class:`~torch_concepts.data.base.ConceptDataModule` from
   ``torch_concepts.data.base.datamodule``.

   Your ``__init__`` only needs to instantiate the dataset and call
   ``super().__init__(dataset=dataset, ...)``. Everything else — ``train_dataloader``,
   ``val_dataloader``, ``test_dataloader``, split logic — is inherited.

   .. code-block:: python

      # torch_concepts/data/datamodules/my_dataset.py
      from ..base.datamodule import ConceptDataModule
      from ..datasets.my_dataset import MyDataset


      class MyDataModule(ConceptDataModule):
          """DataModule for MyDataset.

          Parameters
          ----------
          seed : int
              Random seed for the train/val/test split (independent of the
              generation seed passed to the dataset).
          root : str, optional
              Forwarded to :class:`MyDataset`.
          generation_seed : int, default 42
              Seed forwarded to :class:`MyDataset` for data generation.
          n_gen : int, default 5000
              Number of samples forwarded to :class:`MyDataset`.
          val_size : float or int, default 0.1
              Fraction (float) or absolute count (int) for the validation split.
          test_size : float or int, default 0.2
              Fraction (float) or absolute count (int) for the test split.
          batch_size : int, default 256
              Batch size for all dataloaders.
          workers : int, default 0
              Number of dataloader worker processes.
          **kwargs
              Forwarded to :class:`ConceptDataModule` (e.g. ``max_samples``,
              ``splitter``).
          """

          def __init__(
              self,
              seed: int,
              root: str = None,
              generation_seed: int = 42,
              n_gen: int = 5000,
              val_size: float = 0.1,
              test_size: float = 0.2,
              batch_size: int = 256,
              workers: int = 0,
              **kwargs,
          ):
              dataset = MyDataset(
                  root=root,
                  seed=generation_seed,
                  n_gen=n_gen,
              )

              super().__init__(
                  dataset=dataset,
                  val_size=val_size,
                  test_size=test_size,
                  batch_size=batch_size,
                  workers=workers,
                  seed=seed,
                  **kwargs,
              )

   **Using the DataModule**

   .. code-block:: python

      dm = MyDataModule(seed=1, generation_seed=42, n_gen=5000, batch_size=128)
      dm.setup()

      for batch in dm.train_dataloader():
          x = batch["inputs"]["x"]       # (128, 6)
          c = batch["concepts"]["c"]     # (128, 4)
          break


.. dropdown:: Registering the Dataset
   :icon: code

   Once the dataset and DataModule work locally, register and test them in four steps.

   **1. Module files**

   Place the dataset class in ``torch_concepts/data/datasets/my_dataset.py`` and the
   DataModule in ``torch_concepts/data/datamodules/my_dataset.py``.

   **2. Public API exports**

   Add imports and ``__all__`` entries to ``torch_concepts/data/__init__.py``:

   .. code-block:: python

      # in torch_concepts/data/__init__.py
      from .datasets.my_dataset import MyDataset
      from .datamodules.my_dataset import MyDataModule

      __all__ = [
          ...
          "MyDataset",
          "MyDataModule",
      ]

   After this, users can do ``from torch_concepts.data import MyDataset``.

   **3. API reference page** (optional but recommended)

   Add ``autoclass`` directives to ``doc/modules/data_api.rst`` so the docstrings
   appear in the rendered documentation:

   .. code-block:: rst

      .. autoclass:: torch_concepts.data.MyDataset
         :members:
         :undoc-members:
         :show-inheritance:

      .. autoclass:: torch_concepts.data.MyDataModule
         :members:
         :undoc-members:
         :show-inheritance:

   **4. Tests**

   ``tests/test_dataset_cache.py`` finds every dataset in
   ``torch_concepts/data/datasets/``. It fails until yours classifies every
   constructor argument and is listed in one of two registries:

   - ``BUILD_TWICE``, for a dataset that can be built offline. Its entry is a pair:
     a function that prepares the folder first (e.g. writes small fake raw files),
     or ``None``, and a function that builds a small configuration ``k`` (0 or 1)
     in that folder:

     .. code-block:: python

        "MyDataset": (None, lambda root, k: MyDataset(root=root, seed=k, n_gen=50)),

     The test builds configuration 0 alone, then 0, 1 and 0 again in a shared
     folder, and checks that configuration 0 always gives the same data and
     embeddings.
   - ``FIXED_RAW_FILES``, for a dataset processed without randomness from files
     that need a download.

   Put tests of the dataset's shapes and annotations in ``tests/data/datasets/``,
   like the existing ones. The default test run skips ``tests/data``; run it with
   ``pytest tests/data -o addopts=""``.


Next Steps
----------

- Read the :class:`~torch_concepts.data.base.ConceptDataset` API reference for the
  full list of inherited properties (``n_samples``, ``n_features``, ``concept_names``,
  ``graph``, etc.).
- Explore existing datasets in ``torch_concepts/data/datasets/`` to see how different
  data sources (remote files, bnlearn graphs, real image datasets) are handled.
- See :doc:`Contributing <contributing>` for the full pull-request workflow.
