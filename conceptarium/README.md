<p align="center">
<img src="../doc/_static/img/conceptarium.png" style="width: 30cm">
<br>

# Conceptarium

<img src="../doc/_static/img/logos/conceptarium.svg" width="20px" align="center"/> Conceptarium is a no-code framework for running large-scale experiments on concept-based models. It is intended for benchmarking and for researchers in other fields who want to use concept-based models without writing code. Conceptarium provides:

- **Configuration-driven experiments**: Use <img src="../doc/_static/img/logos/hydra-head.svg" width="20px" align="center"/> [Hydra](https://hydra.cc/) for flexible YAML-based configuration management and run sequential experiments on multiple <img src="../doc/_static/img/logos/pyc.svg" width="20px" align="center"/> PyC datasets and <img src="../doc/_static/img/logos/pyc.svg" width="20px" align="center"/> PyC models with a single command.

- **Automated training**: Leverage <img src="../doc/_static/img/logos/lightning.svg" width="20px" align="center"/> [PyTorch Lightning](https://lightning.ai/pytorch-lightning) for streamlined training loops

- **Experiment tracking**: Integrated <img src="../doc/_static/img/logos/wandb.svg" width="20px" align="center"/> [Weights & Biases](https://wandb.ai/) logging for monitoring and reproducibility

📚 **Full Documentation**: See the [comprehensive Conceptarium guide](../doc/guides/using_conceptarium.rst) for detailed documentation on:
- Configuration system and hierarchy
- Dataset and model configuration
- Custom losses and metrics
- Concept generation
- Advanced usage patterns
- Troubleshooting

---

# Quick Start

## Installation

Clone the <img src="../doc/_static/img/logos/pyc.svg" width="20px" align="center"/> [PyC](https://github.com/pyc-team/pytorch_concepts) repository:

```bash
git clone https://github.com/pyc-team/pytorch_concepts.git
cd pytorch_concepts
```

Create the [conda](https://docs.conda.io/) environment from the repository root. It installs PyC with the Conceptarium dependencies. Then move to the Conceptarium directory:

```bash
conda env create -f environment.yml
conda activate pyc
cd conceptarium
```



## Configuration

Configure your experiment by editing `conf/sweep.yaml`:

```yaml
defaults:
  - _default
  - _self_

hydra:
  job:
    name: my_experiment
  sweeper:
    params:
      seed: 1,2,3,4,5               # Sweep over multiple seeds for robustness
      dataset: cub,celeba            # One or more datasets
      model: blackbox,cbm            # One or more models

model:
  model_cls:
    optim_kwargs:
      lr: 0.01

metrics:
  summary: true
  per_concept: true

trainer:
  max_epochs: 200
  patience: 20
```

## Running Experiments

Run every combination in `conf/sweep.yaml` (one run per dataset, model and seed):
```bash
python run_experiment.py
```

Run a single experiment by giving one dataset and one model:
```bash
python run_experiment.py dataset=celeba model=cbm seed=1
```

## Custom configurations

You can create as many configuration sweeps as you like. Assign a different name to each, e.g., `conf/your_sweep.yaml`, and run it as follows:

```bash
python run_experiment.py --config-name your_sweep.yaml
```

On top of this, you can also override configurations from command line:
```bash
# Change dataset
python run_experiment.py dataset=cub

# Change learning rate
python run_experiment.py model.model_cls.optim_kwargs.lr=0.01

# Change multiple configurations
python run_experiment.py model=cbm dataset=cub,celeba seed=1,2,3
```

## Output Structure

Results and logging outputs are saved in `conceptarium/outputs/`:

```
outputs/
└── multirun/
    └── YYYY-MM-DD/
        └── HH-MM-SS_my_experiment/
            ├── 0/  # First run
            ├── 1/  # Second run
            └── ...
```

---

# Configuration Details

Conceptarium provides a flexible configuration system based on <img src="../doc/_static/img/logos/hydra-head.svg" width="20px" align="center"/> [Hydra](https://hydra.cc/), enabling easy experimentation across models, datasets, and hyperparameters. All configurations consist of `.yaml` files stored in `conceptarium/conf/`. These can be composed, overridden, and swept over from the command line or other sweep files.


## Configuration Structure

Configuration files are organized in `conceptarium/conf/`:

```
conf/
├── _default.yaml          # Base configuration with defaults
├── sweep.yaml             # Example sweep configuration
├── dataset/               # Dataset configurations
│   ├── _commons.yaml          # Common dataset parameters
│   ├── cub.yaml               # CUB-200-2011 birds dataset
│   ├── celeba.yaml            # CelebA faces dataset
│   └── ...                    # More datasets
├── loss/                  # Loss function configurations
│   ├── standard.yaml          # Standard type-aware losses
│   ├── weighted.yaml          # Weighted type-aware losses
│   └── ...                    # More losses
├── metrics/               # Metric configurations
│   └── standard.yaml          # Type-aware metrics
└── model/                 # Model architectures
    ├── _commons.yaml          # Common model parameters
    ├── blackbox.yaml          # Black-box baseline
    ├── cbm.yaml               # Concept Bottleneck Model
    ├── cem.yaml               # Concept Embedding Model
    └── ...                    # More models
```


## Dataset Configuration (`dataset/*.yaml`)

Dataset configurations specify the dataset class to instantiate, all data-specific parameters, and all necessary preprocessing parameters. An example configuration for the CUB-200-2011 birds dataset is provided below:

```yaml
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
```

### Common Parameters

Default parameters, common to all datasets, are in `_commons.yaml`, under `datamodule`:

- **`batch_size`**: Training batch size (default: 512)
- **`val_size`**: Validation set fraction (default: 0.1). Not used by datasets with an official split, such as CUB and CelebA
- **`test_size`**: Test set fraction (default: 0.2). Not used by datasets with an official split
- **`concept_subset`**: List of specific concepts to use, including the task (default: all)

Override them with their full path, e.g. `dataset.datamodule.batch_size=256`.

---

## Model Configuration (`model/*.yaml`)

Model configurations specify the model class, its arguments, the optimizer and the inference engines. For example, `cbm.yaml`:

```yaml
defaults:
  - _commons
  - _self_

model_cls:
  _target_: torch_concepts.nn.ConceptBottleneckModel
  task_names: ${dataset.default_task_names}
```

### Model Common Parameters

From `_commons.yaml`:

- **`model_cls`**: Arguments of the model class
  - **`inference`**: Inference engine for evaluation
  - **`train_inference`**: Inference engine for training (default: the same)
  - **`optim_class`**, **`optim_kwargs`**: Optimizer and its arguments (default `lr`: 0.00075)
  - **`scheduler_class`**, **`scheduler_kwargs`**: Learning rate scheduler and its arguments
- **`latent_encoder`**: MLP placed after the backbone (`null` disables it)
  - **`hidden_size`**, **`n_layers`**, **`activation`**, **`dropout`**

### Loss Configuration (`loss/standard.yaml`)

Type-aware losses automatically select appropriate loss functions based on variable types:

```yaml
_target_: "torch_concepts.nn.ConceptLoss"

binary:
  _target_: "torch.nn.BCEWithLogitsLoss"
categorical:
  _target_: "torch.nn.CrossEntropyLoss"
continuous:
  _target_: "torch.nn.MSELoss"
```

### Metrics Configuration (`metrics/standard.yaml`)

Type-aware metrics automatically select appropriate metrics based on variable types:

```yaml
_target_: "torch_concepts.nn.ConceptMetrics"

summary: true       # metrics over all concepts of a type
per_concept: true   # metrics of each concept: true, false or a list of names

binary:
  accuracy:
    _target_: "torchmetrics.classification.BinaryAccuracy"
categorical:
  accuracy:         # a (class, arguments) pair: the number of classes is added per concept
    - _target_: "hydra.utils.get_class"
      path: "torchmetrics.classification.MulticlassAccuracy"
    - average: 'micro'
continuous:
  mse:
    _target_: "torchmetrics.MeanSquaredError"
```

---

# Implementation

Conceptarium can be extended with custom models and datasets, as described below.


## Implementing Your Own Model

Create your model in <img src="../doc/_static/img/logos/pyc.svg" width="20px" align="center"/> PyC by following the guidelines given in [the PyC docs](https://pytorch-concepts.readthedocs.io/en/latest/guides/contributing_model.html).

This involves the following steps:
- Create your model (`your_model.py`).
- Create configuration file in `conceptarium/conf/model/your_model.yaml`, targeting the model class.
- Run experiments using your model. 

If your model is compatible with the default configuration structure, you can run experiments directly as follows:

```bash
python run_experiment.py model=your_model dataset=cub
```

Alternatively, create your own sweep file `conf/your_sweep.yaml` containing your model and run:

```bash
python run_experiment.py --config-name your_sweep
```

---

## Implementing Your Own Dataset

Create your dataset in <img src="../doc/_static/img/logos/pyc.svg" width="20px" align="center"/> PyC by following the guidelines given in [the PyC docs](https://pytorch-concepts.readthedocs.io/en/latest/guides/contributing_dataset.html).

This involves the following steps:

- Create the dataset (`your_dataset.py`).
- Create the datamodule (`your_datamodule.py`) wrapping the dataset.
- Create configuration file in `conceptarium/conf/dataset/your_dataset.yaml`, targeting the datamodule class.
- Run experiments using your dataset.

If your dataset is compatible with the default configuration structure, you can run experiments directly as follows:

```bash
python run_experiment.py dataset=your_dataset model=cbm
```

Alternatively, create your own sweep file `conf/your_sweep.yaml` containing your dataset and run:

```bash
python run_experiment.py --config-name your_sweep
```

---
