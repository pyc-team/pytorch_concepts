.. |pyc_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pyc.svg
   :width: 20px
   :align: middle


Contributing a New Dataset
==========================

A |pyc_logo| PyC dataset is a subclass of
:class:`~torch_concepts.data.base.ConceptDataset`. It computes four things and
passes them to ``super().__init__``:

- ``input_data``: the inputs, one row per sample (features or images).
- ``concepts``: the concept values, one column per concept; a categorical
  concept holds its class index.
- ``annotations``: an :class:`~torch_concepts.Annotations` giving each concept's
  name, type and states.
- ``graph`` (optional): the concept graph, a pandas DataFrame indexed by concept
  names, where rows cause columns.

The base class does the rest: it serves samples, selects ``concept_subset``,
and, with a :class:`~torch_concepts.data.base.ConceptDataModule`, splits and
batches the data.

If the data is quick to make, build it **in memory**. If it is slow to make
(downloads, generation, heavy preprocessing), **cache** it: it is then built
once per configuration and read from disk afterwards.


.. dropdown:: In-memory dataset
   :icon: database

   Everything happens in ``__init__``. This synthetic dataset has a binary, a
   categorical and a continuous concept, a binary task and a causal graph:

   .. code-block:: python

      # torch_concepts/data/datasets/my_dataset.py
      import pandas as pd
      import torch

      from ..base.dataset import ConceptDataset
      from ...annotations import Annotations


      class MyDataset(ConceptDataset):
          """Synthetic smokers: smoking and genotype cause cancer.

          Args:
              seed: Seed of the data generation. Default ``42``.
              n_gen: Number of samples. Default ``5000``.
              concept_subset: Optional subset of concept names.
          """

          def __init__(self, seed: int = 42, n_gen: int = 5000, concept_subset=None):
              g = torch.Generator().manual_seed(seed)  # its own: the same seed gives the same data
              smoker = torch.bernoulli(torch.full((n_gen,), 0.4), generator=g)
              genotype = torch.multinomial(torch.tensor([0.5, 0.3, 0.2]), n_gen,
                                           replacement=True, generator=g).float()
              tar = torch.randn(n_gen, generator=g) * 0.5 + 2 * smoker
              cancer = torch.bernoulli(torch.sigmoid(1.5 * smoker + 0.8 * tar + (genotype == 2)),
                                       generator=g)
              noise = torch.randn(n_gen, 3, generator=g)

              labels = ["smoker", "genotype", "tar", "cancer"]
              super().__init__(
                  input_data=torch.cat([torch.stack([smoker, genotype, tar], dim=1), noise], dim=1),
                  concepts=torch.stack([smoker, genotype, tar, cancer], dim=1),
                  annotations=Annotations(
                      labels=labels,
                      types=["binary", "categorical", "continuous", "binary"],
                      cardinalities=[1, 3, 1, 1],
                      states=[["smoker"], ["wild-type", "het", "hom"], ["tar"], ["cancer"]],
                  ),
                  graph=pd.DataFrame([[0, 0, 1, 1],   # smoker -> tar, cancer
                                      [0, 0, 0, 1],   # genotype -> cancer
                                      [0, 0, 0, 1],   # tar -> cancer
                                      [0, 0, 0, 0]],
                                     index=labels, columns=labels),
                  concept_names_subset=concept_subset,
                  name="my_dataset",
              )

   Check it:

   .. code-block:: python

      ds = MyDataset(n_gen=200)
      ds.concept_names              # ['smoker', 'cancer', 'genotype', 'tar']
      ds[0]["inputs"]["x"].shape    # torch.Size([6])
      ds[0]["concepts"]["c"].shape  # torch.Size([4])

   The concepts are reordered by type: binary, categorical, then continuous.
   Look them up by name, not by position.

   :class:`~torch_concepts.data.ColorFashionMNISTDataset` is a real dataset
   written this way.


.. dropdown:: Cached dataset
   :icon: stack

   Split the work between two methods:

   - ``build()`` makes the data and saves it to ``self.processed_paths``.
   - ``load_raw()`` calls ``self.maybe_build()``, which runs ``build()`` only if
     this configuration has not been built yet, then reads the files back.

   The arguments listed in ``cache_keys`` define a configuration (see
   "Choosing cache keys"). Each configuration gets its own folder, so you never
   name folders or hash arguments yourself.

   .. code-block:: python

      import os

      from ...env import DATA_ROOT


      class MyDataset(ConceptDataset):
          cache_keys = ("seed", "n_gen")

          def __init__(self, root: str = None, seed: int = 42, n_gen: int = 5000,
                       concept_subset=None):
              self.root = root or os.path.join(DATA_ROOT, "my_dataset")
              self.seed, self.n_gen = seed, n_gen
              input_data, concepts, annotations, graph = self.load()  # load() calls load_raw()
              super().__init__(input_data=input_data, concepts=concepts,
                               annotations=annotations, graph=graph,
                               concept_names_subset=concept_subset, name="my_dataset")

          @property
          def processed_filenames(self):
              return ["data.pt"]

          def build(self):
              ...  # make input_data, concepts, annotations and graph as above
              torch.save((input_data, concepts, annotations, graph), self.processed_paths[0])

          def load_raw(self):
              self.maybe_build()
              return torch.load(self.processed_paths[0], weights_only=False)

   **Downloads.** List the files to download in ``raw_filenames`` and fetch
   them in ``download()``. Start ``build()`` with ``self.maybe_download()``,
   which runs ``download()`` only if a file is missing:

   .. code-block:: python

      from ..io import download_url

          @property
          def raw_filenames(self):
              return ["my_data.csv.gz"]

          def download(self):
              download_url("https://example.com/my_data.csv.gz", self.root_dir)

          def build(self):
              self.maybe_download()
              ...

   Downloaded files are shared by every configuration. If they depend on an
   argument (e.g. which network BnLearn downloads), put that argument in their
   names.


.. dropdown:: Choosing cache keys
   :icon: file-directory

   A dataset that takes a ``root`` puts each other constructor argument in one
   of two class attributes:

   - ``cache_keys``: arguments that change the data, e.g. a seed, a sample
     count, an image size or a transform.
   - ``cache_ignore``: arguments that don't, e.g. which concept is the task.

   ``root``, ``concept_subset`` and ``label_descriptions`` go in neither. If you
   forget an argument, you get a warning when the class is defined. When in doubt, use ``cache_keys``:
   an extra key only costs a rebuild, while a missing one silently serves data
   built with other values.

   Key values must be plain data (numbers, strings, lists, dicts, arrays,
   tensors), functions, or objects whose ``repr`` shows all their settings, such
   as torchvision transforms. A function is identified by its name and source code.


.. dropdown:: DataModule
   :icon: package

   The DataModule creates the dataset and inherits splits, batching and
   dataloaders from :class:`~torch_concepts.data.base.ConceptDataModule`:

   .. code-block:: python

      # torch_concepts/data/datamodules/my_dataset.py
      from ..base.datamodule import ConceptDataModule
      from ..datasets.my_dataset import MyDataset


      class MyDataModule(ConceptDataModule):
          """:class:`MyDataset`, split into train, validation and test sets.

          Args:
              seed: Seed of the data generation and of the split. Default ``42``.
              root, n_gen: Passed to :class:`MyDataset`.
              **kwargs: Passed to :class:`ConceptDataModule`, e.g. ``batch_size``.
          """

          def __init__(self, seed: int = 42, root: str = None, n_gen: int = 5000, **kwargs):
              dataset = MyDataset(root=root, seed=seed, n_gen=n_gen)
              super().__init__(dataset=dataset, seed=seed, **kwargs)

   .. code-block:: python

      dm = MyDataModule(batch_size=128)
      dm.setup()
      batch = next(iter(dm.train_dataloader()))
      batch["inputs"]["x"].shape    # torch.Size([128, 6])
      batch["concepts"]["c"].shape  # torch.Size([128, 4])


.. dropdown:: Registering and testing
   :icon: checklist

   1. **Files.** Put the dataset in ``torch_concepts/data/datasets/my_dataset.py``
      and the DataModule in ``torch_concepts/data/datamodules/my_dataset.py``.
   2. **Exports.** Import both in ``torch_concepts/data/__init__.py`` and add them
      to ``__all__``.
   3. **API reference.** Add both names to the lists in
      ``doc/modules/data_api.rst``.
   4. **Optional packages.** Import a package that PyC does not install inside
      the method that needs it, and raise an ``ImportError`` that says how to
      install it, as ``BnLearnDataset`` does.
   5. **Conceptarium** (optional). Add a config to run experiments on the
      dataset; see :doc:`using_conceptarium`.
   6. **Tests.** Tests cannot use the network, so replace downloads with small
      fake files or a fake loader, as ``tests/data/datasets/test_fashionmnist.py``
      does. Put them in ``tests/data/datasets/test_my_dataset.py``.

      A dataset that takes a ``root`` also needs an entry in ``BUILD_TWICE`` in
      ``tests/test_dataset_cache.py``, which checks that a configuration gives
      the same data every time it is built:

      .. code-block:: python

         "MyDataset": (None, lambda root, k: MyDataset(root=root, seed=k, n_gen=50)),

      Replace ``None`` with a function that writes fake raw files into
      ``root``, if the dataset needs them. A dataset built without randomness
      from downloaded files goes in ``FIXED_RAW_FILES`` instead.


Next Steps
----------

- The :class:`~torch_concepts.data.base.ConceptDataset` API reference lists
  everything a dataset inherits.
- ``torch_concepts/data/datasets/`` has real examples: downloads (CUB, CelebA),
  optional packages (BnLearn), generated data (Toy, ToyDAG).
- :doc:`Contributing <contributing>` covers the pull-request workflow.
