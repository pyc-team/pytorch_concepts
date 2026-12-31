.. |pyc_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pyc.svg
   :width: 20px
   :align: middle

.. |pytorch_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/pytorch.svg
   :width: 20px
   :align: middle

.. |hydra_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/hydra-head.svg
   :width: 20px
   :align: middle

.. |pl_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/lightning.svg
    :width: 20px
    :align: middle

.. |wandb_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/wandb.svg
   :width: 20px
   :align: middle

.. |conceptarium_logo| image:: https://raw.githubusercontent.com/pyc-team/pytorch_concepts/refs/heads/master/doc/_static/img/logos/conceptarium.svg
   :width: 20px
   :align: middle


Conceptarium
============

|conceptarium_logo| **Conceptarium** is a no-code framework for running large-scale experiments on concept-based models. 
Built on top of |pyc_logo| PyC, |hydra_logo| Hydra, and |pl_logo| PyTorch Lightning, it enables configuration-driven experimentation
without writing Python code.


Design Principles
-----------------

Configuration-Driven Experimentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All the parameters of an experiment are defined in YAML configuration files:

- **Models**: Select and configure a |pyc_logo| PyC model (CBM, CEM, CB-VAE, BlackBoxModel, etc.)
- **Datasets**: Use built-in datasets (CUB-200, CelebA, ...) or add custom ones
- **Training**: Configure optimizer, scheduler, and Lightning Trainer settings
- **Tracking**: Optional logging to |wandb_logo| W&B for visualization and comparison

Large-Scale Sweeps
^^^^^^^^^^^^^^^^^^

Run multiple experiments with a single command using |hydra_logo| Hydra's multi-run capabilities:

.. code-block:: bash

   # 3 datasets × 2 models × 5 seeds = 30 experiments
   python run_experiment.py dataset=celeba,cub,dag_asia model=cbm,cem seed=1,2,3,4,5

A sweep can also be saved in a configuration file, as described in *Running Experiments* below.
The outputs of each run are saved in a separate folder.

Hierarchical Composition
^^^^^^^^^^^^^^^^^^^^^^^^

A configuration inherits the settings listed under ``defaults`` and specifies only what changes:

.. code-block:: yaml

   # conceptarium/conf/my_sweep.yaml
   defaults:
     - _default    # Inherit the base settings
     - _self_      # This file's parameters override

   model:
       model_cls:
           optim_kwargs:
               lr: 0.05 # Override learning rate


Detailed Guides
---------------

.. dropdown:: Installation and Basic Usage
   :icon: rocket
   
   **Installation**
   
   Clone the repository and set up the environment:
   
   .. code-block:: bash
   
      git clone https://github.com/pyc-team/pytorch_concepts.git
      cd pytorch_concepts
      conda env create -f environment.yml
      conda activate pyc
      cd conceptarium
   
   **Basic Usage**
   
   Run a single experiment by giving one dataset and one model:
   
   .. code-block:: bash
   
      python run_experiment.py dataset=celeba model=cbm
   
   Run every combination in the default sweep file, ``conf/sweep.yaml``:
   
   .. code-block:: bash
   
      python run_experiment.py
   
   Run another sweep file, for example ``conf/sweep_blackbox.yaml``:
   
   .. code-block:: bash
   
      python run_experiment.py --config-name sweep_blackbox
   
   Override parameters from command line. The other parameters keep the values in
   ``conf/sweep.yaml``, including its lists of datasets and models:
   
   .. code-block:: bash
   
      # Change dataset
      python run_experiment.py dataset=cub
      
      # Change model
      python run_experiment.py model=cbm
      
      # Change multiple parameters
      python run_experiment.py dataset=celeba model=cbm trainer.max_epochs=100
      
      # Run sweep over multiple values
      python run_experiment.py dataset=celeba,cub model=cbm,blackbox seed=1,2,3,4,5

.. dropdown:: Concept Generation
   :icon: workflow

   The :doc:`concept generation pipeline <using_generation>` discovers
   concepts with an LLM and scores images with CLIP. ``run_experiment.py`` does
   not call the pipeline, so it must be run in a separate script. This example
   configures the pipeline with Hydra.

   The example needs the ``data`` extras of PyC and, for the OpenAI model, the
   environment variable ``OPENAI_API_KEY``. Save this configuration as
   ``concept_pipeline.yaml`` alongside your script:

   .. code-block:: yaml

      _target_: torch_concepts.data.generation.ConceptGenerationPipeline
      generators:
        _target_: torch_concepts.data.generation.generators.LLMConceptGenerator
        llm:
          _target_: torch_concepts.llm_backends.LiteLLMBackend
          model: openai/gpt-4o-mini
        prompt: "List 6 visible binary properties distinguishing {class_names}. Return one per line."
      annotators:
        _target_: torch_concepts.data.generation.annotators.CLIPAnnotator
        model_name: openai/clip-vit-base-patch32
        batch_size: 64
      generator_filter:
        _target_: torch_concepts.data.generation.filters.DeduplicateConcepts
      calibrator:
        _target_: torch_concepts.data.generation.calibrators.SigmoidCalibrator
        scale: 10.0
        bias: -2.5
      calibrated_annotation_filter:
        _target_: torch_concepts.data.generation.filters.ThresholdAnnotationFilter
        threshold: 0.5
      routing: merged

   Instantiate it and attach its outputs to a dataset:

   .. code-block:: python

      from hydra.utils import instantiate
      from omegaconf import OmegaConf
      from torch_concepts.data import ColorMNISTDataset

      dataset = ColorMNISTDataset(train=True)
      pipeline = instantiate(OmegaConf.load("concept_pipeline.yaml"))
      generated = dataset.generate_concepts(
          pipeline,
          class_names=[str(i) for i in range(10)],
          use_as_gt=False,
      )
      print(list(generated))  # ['CLIPAnnotator']

   With ``use_as_gt=False``, the original labels of the dataset are still used
   for training, and the generated scores are available in
   ``dataset.generated_concepts``. With ``use_as_gt=True``, the generated scores
   replace all the original labels, including those of the task. The labels of a
   supervised task must then be added to the training data, and the model, losses
   and task names must be configured for the generated concepts.

   To add the pipeline to a copy of ``run_experiment.py``:

   - Annotate the images after creating the datamodule and before
     ``maybe_precompute_embeddings``, which replaces the images with embeddings.
   - Select the generated concepts before ``datamodule.setup``, which fits the
     scalers, and before creating the metrics and the model.
   - If the prompt uses samples of the dataset, use only training samples: pass
     their indices as ``generation_indices``, which a callable prompt receives as
     ``indices``. The prompt above uses only the class names.

   With several annotators and ``use_as_gt=True``, choose one of the names in
   ``generated.keys()`` with ``generated_gt_name``. See :doc:`using_generation`
   for the other options of the pipeline.

.. dropdown:: Understanding Configurations
   :icon: file-code
   
   **Configuration Structure**
   
   All configurations are stored in ``conceptarium/conf/``:
   
   .. code-block:: text
   
      conf/
      ├── _default.yaml          # Base configuration
      ├── sweep.yaml             # Example sweep configuration
      ├── dataset/               # Dataset configurations
      │   ├── _commons.yaml      # Shared dataset parameters
      │   ├── celeba.yaml        # CelebA dataset
      │   ├── cub.yaml           # CUB-200 dataset
      │   └── ...                
      ├── loss/                  # Loss function configs
      │   ├── standard.yaml      # Type-aware losses
      │   ├── weighted.yaml      # Separate weights for concepts and tasks
      │   └── ...                
      ├── metrics/               # Metric configs
      │   └── standard.yaml      # Type-aware metrics
      └── model/                 # Model configurations
          ├── _commons.yaml      # Shared model parameters
          ├── blackbox.yaml      # Black-box baseline
          ├── cbm.yaml           # Concept bottleneck model
          ├── cem.yaml           # Concept embedding model
          └── ...                
   
   **Configuration Hierarchy**
   
   Configurations use |hydra_logo| Hydra's composition system with ``defaults`` to inherit and override:
   
   .. code-block:: yaml
   
      # conf/model/cbm.yaml
      defaults:
        - _commons              # Inherit common model parameters
        - _self_                # Current file takes precedence

      # Model-specific configuration
      model_cls:
        _target_: torch_concepts.nn.ConceptBottleneckModel
        task_names: ${dataset.default_task_names}
   
   **Priority**: Parameters defined later override earlier ones. ``_self_`` controls where current file's parameters fit in the hierarchy.
   
   **Base Configuration**
   
   The ``_default.yaml`` file contains base settings for all experiments:
   
   .. code-block:: yaml
   
      defaults:
        - dataset: dag_asia
        - model: cbm
        - loss: standard
        - metrics: standard
        - _self_

      seed: 42

      trainer:
        max_epochs: 200
        monitor: "val_loss"
        patience: 20
        logger: null          # "wandb" to log to Weights & Biases

   **Key sections**:

   - ``defaults``: Which dataset, model, loss and metrics configurations to use
   - ``seed``: Random seed for reproducibility
   - ``trainer``: PyTorch Lightning Trainer settings, including the logger

.. dropdown:: Working with Datasets
   :icon: database
   
   **Dataset Configuration Files**
   
   Each dataset has a YAML file in ``conf/dataset/`` that specifies:
   
   1. The datamodule class (``_target_``)
   2. Dataset-specific parameters
   3. Backbone architecture (if needed)
   4. Preprocessing settings
   
   **Example - CUB-200 Dataset**
   
   .. code-block:: yaml
   
      # conf/dataset/cub.yaml
      defaults:
        - _commons
        - _self_

      name: cub

      datamodule:
        _target_: torch_concepts.data.datamodules.cub.CUBDataModule
        image_size: 224
        splitter:                      # use the official train/val/test split
          _target_: torch_concepts.data.splitters.native.NativeSplitter
        label_descriptions: null       # optional {concept name: description}

      default_task_names: [class]

      backbone:
        _target_: torch_concepts.backbone.ImageBackbone
        name: resnet50
        freeze: True
   
   Backbone embeddings are computed once and cached. This is controlled by
   ``precompute_embeddings`` in ``conf/_default.yaml`` (``True`` by default) and
   requires a frozen backbone. The datasets ``colormnist`` and ``fashionmnist``
   have a trainable backbone (``freeze: False``). To use them, set
   ``precompute_embeddings=false``, or ``dataset.backbone.freeze=true``.
   
   **Common Dataset Parameters**
   
   Defined in ``conf/dataset/_commons.yaml``:
   
   .. code-block:: yaml
   
      datamodule:
        batch_size: 512          # Training batch size
        seed: ${seed}            # Seed of the train/val/test split
        val_size: 0.1            # Validation split fraction (not used with NativeSplitter)
        test_size: 0.2           # Test split fraction (not used with NativeSplitter)
        max_samples: null        # null = use all samples
        concept_subset: null     # null = use all concepts
        scalers: null            # Scalers fitted on the training split
      
      backbone: null
   
   **Overriding Dataset Parameters**
   
   From command line:
   
   .. code-block:: bash
   
      # Change batch size
      python run_experiment.py dataset.datamodule.batch_size=256
      
      # Use only specific concepts (keep the task among them)
      python run_experiment.py dataset=celeba 'dataset.datamodule.concept_subset=[Smiling,Young,Attractive]'
      
      # Change validation split
      python run_experiment.py dataset=dag_asia dataset.datamodule.val_size=0.2
   
   In a custom sweep file:
   
   .. code-block:: yaml
   
      # conf/my_sweep.yaml
      defaults:
        - _default
        - _self_
      
      dataset:
        datamodule:
          batch_size: 256
          val_size: 0.2

.. dropdown:: Working with Models
   :icon: cpu
   
   **Model Configuration Files**
   
   Each model has a YAML file in ``conf/model/`` that specifies:

   1. The model class and its arguments, under ``model_cls``
   2. Shared settings inherited from ``_commons.yaml``: inference engines,
      optimizer and scheduler
   3. The latent encoder placed after the dataset's backbone, under
      ``latent_encoder``

   Losses and metrics have their own configuration groups, ``loss`` and ``metrics``.

   **Example - Concept Bottleneck Model**

   .. code-block:: yaml

      # conf/model/cbm.yaml
      defaults:
        - _commons
        - _self_

      model_cls:
        _target_: torch_concepts.nn.ConceptBottleneckModel
        task_names: ${dataset.default_task_names}  # Task variables (from dataset)

   **Example - Black-box Baseline**

   .. code-block:: yaml

      # conf/model/blackbox.yaml
      defaults:
        - _commons
        - _self_

      model_cls:
        _target_: torch_concepts.nn.BlackBoxModel

   **Common Model Parameters**

   Defined in ``conf/model/_commons.yaml``:

   .. code-block:: yaml

      model_cls:
        # Inference engines for evaluation and training
        inference:
          _target_: torch_concepts.nn.DeterministicInference
          _partial_: true
        train_inference: ${model.model_cls.inference}

        # Lightning training
        lightning: true
        optim_class:
          _target_: hydra.utils.get_class
          path: torch.optim.AdamW
        optim_kwargs:
          lr: 0.00075
        scheduler_class:
          _target_: hydra.utils.get_class
          path: torch.optim.lr_scheduler.ReduceLROnPlateau
        scheduler_kwargs:
          factor: 0.1
          min_lr: 1e-6
          patience: 10
          monitor: val_loss

      # Latent encoder after the dataset's backbone (null disables it)
      latent_encoder:
        _target_: torch_concepts.nn.MLP
        hidden_size: 64
        n_layers: 1
        activation: leaky_relu
        dropout: 0.
   
   **Loss Configuration**
   
   Loss functions are type-aware, automatically selecting the appropriate loss based on concept types.
   Loss configurations are in ``conf/loss/``:
   
   **Standard losses** (``conf/loss/standard.yaml``):
   
   .. code-block:: yaml
   
      _target_: torch_concepts.nn.ConceptLoss
      
      binary:
        _target_: torch.nn.BCEWithLogitsLoss
      categorical:
        _target_: torch.nn.CrossEntropyLoss
      continuous:
        _target_: torch.nn.MSELoss
   
   **Weighted losses** (``conf/loss/weighted.yaml``):
   
   .. code-block:: yaml
   
      _target_: torch_concepts.nn.WeightedConceptLoss
      
      concept_weight: 3
      task_weight: 1
      task_names: ${dataset.default_task_names}
      
      binary:
        _target_: torch.nn.BCEWithLogitsLoss
      categorical:
        _target_: torch.nn.CrossEntropyLoss
      continuous:
        _target_: torch.nn.MSELoss
   
   **Metrics Configuration**
   
   Metrics are also type-aware and configured in ``conf/metrics/``:
   
   .. code-block:: yaml
   
      # conf/metrics/standard.yaml
      _target_: torch_concepts.nn.ConceptMetrics
      
      summary: true        # Metrics over all concepts of a type
      per_concept: true    # Metrics of each concept: true, false or a list of names
      
      binary:
        accuracy:
          _target_: torchmetrics.classification.BinaryAccuracy
      categorical:
        accuracy:          # A (class, arguments) pair: the number of classes is added per concept
          - _target_: hydra.utils.get_class
            path: torchmetrics.classification.MulticlassAccuracy
          - average: micro
      continuous:
        mse:
          _target_: torchmetrics.MeanSquaredError
   
   **Overriding Model Parameters**
   
   From command line:
   
   .. code-block:: bash
   
      # Change learning rate
      python run_experiment.py model.model_cls.optim_kwargs.lr=0.001
      
      # Disable per-concept metrics
      python run_experiment.py metrics.per_concept=false

      # Change encoder architecture
      python run_experiment.py model.latent_encoder.hidden_size=256 \
                               model.latent_encoder.n_layers=3

      # Weight concepts and tasks separately
      python run_experiment.py loss=weighted
   
   In a custom sweep file:
   
   .. code-block:: yaml
   
      # conf/my_sweep.yaml
      defaults:
        - _default
        - _self_
      
      model:
        latent_encoder:
          hidden_size: 256
          n_layers: 3
        model_cls:
          optim_kwargs:
            lr: 0.001

      metrics:
        per_concept: true

.. dropdown:: Running Experiments
   :icon: play
   
   **Single Experiment**
   
   Specify one dataset and one model. Without them, ``run_experiment.py`` runs every
   combination listed in ``conf/sweep.yaml``:
   
   .. code-block:: bash
   
      python run_experiment.py dataset=celeba model=cbm
   
   With custom parameters:
   
   .. code-block:: bash
   
      python run_experiment.py \
          dataset=cub \
          model=cem \
          model.model_cls.optim_kwargs.lr=0.001 \
          trainer.max_epochs=100 \
          seed=42
   
   **Multi-Run Sweeps**
   
   Sweep over multiple values using comma-separated lists:
   
   .. code-block:: bash
   
      # Sweep over datasets
      python run_experiment.py dataset=celeba,cub,dag_asia
      
      # Sweep over models
      python run_experiment.py model=cbm,cem,c2bm
      
      # Sweep over hyperparameters
      python run_experiment.py model.model_cls.optim_kwargs.lr=0.0001,0.0005,0.001,0.005
      
      # Sweep over seeds for robustness
      python run_experiment.py seed=1,2,3,4,5
      
      # Combined sweeps
      python run_experiment.py \
          dataset=celeba,cub \
          model=cbm,cem \
          seed=1,2,3
   
   The last command runs 2 × 2 × 3 = 12 experiments.
   
   **Custom Sweep Configuration**
   
   Create a sweep file (``conf/my_sweep.yaml``):
   
   .. code-block:: yaml
   
      defaults:
        - _default
        - _self_
      
      hydra:
        job:
          name: my_sweep
        sweeper:
          params:
            dataset: celeba,cub,dag_asia
            model: cbm,cem
            seed: 1,2,3,4,5
            model.model_cls.optim_kwargs.lr: 0.0001,0.001
      
      # Default overrides
      trainer:
        max_epochs: 500
        patience: 50

      metrics:
        summary: true
        per_concept: true
   
   Run the sweep:
   
   .. code-block:: bash
   
      python run_experiment.py --config-name my_sweep
   
   **Parallel Execution**
   
   Use Hydra's joblib launcher for parallel execution:
   
   .. code-block:: bash
   
      pip install hydra-joblib-launcher
      python run_experiment.py \
          --multirun \
          hydra/launcher=joblib \
          hydra.launcher.n_jobs=4 \
          dataset=celeba,cub \
          model=cbm,cem
   
   Or use SLURM for cluster execution:
   
   .. code-block:: bash
   
      pip install hydra-submitit-launcher
      python run_experiment.py \
          --multirun \
          hydra/launcher=submitit_slurm \
          hydra.launcher.partition=gpu \
          hydra.launcher.gpus_per_node=1 \
          dataset=celeba,cub \
          model=cbm,cem

.. dropdown:: Output Structure
   :icon: file-directory
   
   **Directory Organization**
   
   Experiment outputs are organized by timestamp:
   
   .. code-block:: text
   
      outputs/
      └── multirun/
          └── 2025-11-27/
              └── 14-30-15_my_experiment/
                  ├── 0/                          # First run
                  │   ├── .hydra/                 # Hydra configuration
                  │   │   ├── config.yaml         # Composed configuration
                  │   │   ├── hydra.yaml          # Hydra settings
                  │   │   └── overrides.yaml      # CLI overrides
                  │   ├── checkpoints/            # Model checkpoints
                  │   │   └── epoch=12-step=338.ckpt  # Best model
                  │   └── my_experiment.log       # Console output
                  ├── 1/                          # Second run
                  ├── 2/                          # Third run
                  └── multirun.yaml               # Sweep configuration
   
   **Accessing Results**
   
   Each run directory contains:
   
   - **Checkpoints**: ``checkpoints/epoch=<epoch>-step=<step>.ckpt`` - Model with the lowest value of ``trainer.monitor`` (``val_loss`` by default)
   - **Configuration**: ``.hydra/config.yaml`` - Full configuration used for this run
   - **Console output**: ``<hydra.job.name>.log`` - Messages logged during the run

   Training curves are only saved when the W&B logger is enabled (see below).
   
   Load a checkpoint: rebuild the model from the run's ``.hydra/config.yaml`` the way
   ``run_experiment.py`` does (datamodule, backbone, then ``cfg.model.model_cls``), and
   load the trained weights into it:

   .. code-block:: python

      from pathlib import Path
      import torch

      run_dir = Path("outputs/multirun/2025-11-27/14-30-15_my_experiment/0")   # your run
      checkpoint_path = next((run_dir / "checkpoints").glob("epoch=*.ckpt"))
      checkpoint = torch.load(checkpoint_path, weights_only=False)
      model.load_state_dict(checkpoint['state_dict'])
      model.eval()
   
   **Weights & Biases Integration**
   
   Experiments are logged to W&B when the trainer's logger is set to ``wandb``:

   .. code-block:: yaml

      # In your config or _default.yaml
      trainer:
        logger: wandb
        log_model: false        # Set true to save checkpoints to W&B

   The W&B project and entity are ``PROJECT_NAME`` and ``WANDB_ENTITY`` in
   ``torch_concepts/env.py``.

.. dropdown:: Creating Custom Configurations
   :icon: pencil
   
   **Adding a New Model**
   
   1. **Implement the model** in |pyc_logo| PyC (see :doc:`contributing_model`)
   
   2. **Create configuration file** ``conf/model/my_model.yaml``:
   
      .. code-block:: yaml
   
         defaults:
           - _commons
           - _self_
         
         model_cls:
           _target_: torch_concepts.nn.MyModel
           task_names: ${dataset.default_task_names}
           
           # Model-specific parameters
           my_param: 42
           another_param: hello
   
   3. **Run experiments**:
   
      .. code-block:: bash
   
         python run_experiment.py model=my_model dataset=cub
   
   **Adding a New Dataset**
   
   1. **Implement the dataset and datamodule** (see :doc:`contributing_dataset`)
   
   2. **Create configuration file** ``conf/dataset/my_dataset.yaml``:
   
      .. code-block:: yaml
   
         defaults:
           - _commons
           - _self_
         
         name: my_dataset
         
         datamodule:
           _target_: my_package.MyDataModule
           
           # Dataset-specific parameters
           root: /path/to/data
         
         # Default tasks
         default_task_names: [my_task]
         
         # Backbone (if needed)
         backbone:
           _target_: torch_concepts.backbone.ImageBackbone
           name: resnet50
           freeze: True
   
   3. **Run experiments**:
   
      .. code-block:: bash
   
         python run_experiment.py dataset=my_dataset model=cbm
   
   **Adding Custom Loss/Metrics**
   
   Create ``conf/loss/my_loss.yaml``:
   
   .. code-block:: yaml
   
      _target_: torch_concepts.nn.WeightedConceptLoss
      
      binary:
        _target_: my_package.MyBinaryLoss
        alpha: 0.25
        gamma: 2.0
      categorical:
        _target_: torch.nn.CrossEntropyLoss
        label_smoothing: 0.1
      
      concept_weight: 0.5
      task_weight: 1.0
      task_names: ${dataset.default_task_names}
   
   Use it:
   
   .. code-block:: bash
   
      python run_experiment.py loss=my_loss

.. dropdown:: Advanced Usage
   :icon: gear
   
   **Computed Values**

   Conceptarium registers the resolvers ``math`` (arithmetic), ``cache`` (a path in the
   PyC cache) and ``as_tuple``:

   .. code-block:: yaml

      dataset:
        datamodule:
          batch_size: ${math:"2 ** 9"}        # 512
          root: ${cache:my_dataset}           # <PyC cache>/my_dataset

   **Required Values**

   Hydra's ``???`` marks a value that must be given, for example on the command line:

   .. code-block:: yaml

      # conf/model/my_model.yaml
      defaults:
        - _commons
        - _self_

      model_cls:
        _target_: torch_concepts.nn.ConceptBottleneckModel
        task_names: ???  # Error if not provided
   
   **Experiment Grouping**
   
   Organize related experiments:
   
   .. code-block:: yaml
   
      # conf/ablation_study.yaml
      hydra:
        job:
          name: ablation_${model.latent_encoder.hidden_size}
      
      defaults:
        - _default
        - _self_
      
      model:
        latent_encoder:
          hidden_size: ???  # Must be provided
   
   Run:
   
   .. code-block:: bash
   
      python run_experiment.py \
          --config-name ablation_study \
          model.latent_encoder.hidden_size=64,128,256,512

   Each value has its own output folder, for example ``14-30-15_ablation_64/0``.

.. dropdown:: Best Practices
   :icon: checklist
   
   1. **Use Descriptive Names**
      
      .. code-block:: yaml
   
         hydra:
           job:
             name: ${dataset.name}_seed${seed}
   
   2. **Keep Configs Small**
      
      - Use ``defaults`` to inherit common parameters
      - Only override what's different
   
   3. **Document Custom Parameters**
      
      .. code-block:: yaml
   
         my_parameter: 42  # Controls X behavior, higher = more Y
   
   4. **Version Control Configurations**
      
      - Commit all YAML files to git
      - Tag important configurations
   
   5. **Use Sweeps for Exploration**
      
      - Start with broad sweeps
      - Narrow down based on results
   
   6. **Monitor with W&B**
      
      - Enable W&B logging with ``trainer.logger=wandb``
      - Set ``notes`` to group related runs: it is added to the W&B group name
   
   7. **Save Important Checkpoints**
      
      - Set ``trainer.save_top_k`` to the number of best checkpoints to keep
      - Set ``trainer.save_last=true`` to also keep the last checkpoint

.. dropdown:: Troubleshooting
   :icon: tools
   
   **Common Issues**
   
   **Error: "Could not find 'dataset/your_dataset'"**
   
   - Check that ``conf/dataset/your_dataset.yaml`` exists
   - Verify the filename matches what you're passing to ``dataset=``
   
   **Error: "Error locating target" or "'dict' object has no attribute ..."**
   
   - Ensure your config has ``_target_`` pointing to the class
   - Check for typos in the class path
   
   **Error: "precompute_embeddings=True requires a frozen backbone"**
   
   - Set ``precompute_embeddings=false`` to train the backbone
   - Or freeze it: ``dataset.backbone.freeze=true``
   
   **The validation loss does not improve**
   
   - Check learning rate: try ``model.model_cls.optim_kwargs.lr=0.0001``
   - Increase patience: ``trainer.patience=50``
   - Check your loss configuration
   
   **Experiments running slowly**
   
   - Enable feature precomputation: ``precompute_embeddings=true`` (the default)
   - Increase batch size: ``dataset.datamodule.batch_size=1024``
   - Use more workers: ``+dataset.datamodule.workers=8``
   
   **Out of memory**
   
   - Reduce batch size: ``dataset.datamodule.batch_size=128``
   - Reduce model size: ``model.latent_encoder.hidden_size=64``
   
   **Debugging**
   
   Print the configuration without running. The lists of values in a sweep file are
   not applied, so give the dataset and the model:
   
   .. code-block:: bash
   
      python run_experiment.py --cfg job dataset=celeba model=cbm
   
   Include Hydra's own settings:
   
   .. code-block:: bash
   
      python run_experiment.py --cfg all
   
   Print it with all ``${...}`` references resolved:
   
   .. code-block:: bash
   
      python run_experiment.py --cfg job --resolve


See Also
--------

- :doc:`using_high_level` - High-level API for programmatic usage
- :doc:`contributing_model` - Implementing custom models
- :doc:`contributing_dataset` - Implementing custom datasets
- `Conceptarium README <https://github.com/pyc-team/pytorch_concepts/tree/master/conceptarium/README.md>`_ - Additional documentation
- `Hydra Documentation <https://hydra.cc/>`_ - Advanced configuration patterns
- `PyTorch Lightning <https://lightning.ai/>`_ - Training framework documentation
