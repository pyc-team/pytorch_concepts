"""Hydra configuration utilities for extracting metadata and hyperparameters.

This module provides helper functions to parse Hydra/OmegaConf configurations
and extract useful information like class names and hyperparameters for logging.
"""

from omegaconf import DictConfig, OmegaConf

def target_classname(cfg: DictConfig) -> str:
    """Extract the class name from a Hydra configuration's _target_ field.
    
    Args:
        cfg (DictConfig): Configuration with a _target_ field 
            (e.g., "torch_concepts.nn.ConceptBottleneckModel").
    
    Returns:
        str: The class name (e.g., "ConceptBottleneckModel").
        
    Example:
        >>> cfg = OmegaConf.create({"_target_": "torch_concepts.nn.ConceptBottleneckModel"})
        >>> target_classname(cfg)
        'ConceptBottleneckModel'
    """
    name = cfg._target_.split(".")[-1]
    return name

def parse_hyperparams(cfg: DictConfig) -> dict[str, any]:
    """Convert hyperparameters from a configuration to a dict format.
    Extracts commonly logged hyperparameters like model type, dataset,
    learning rate, seed, and other training configuration. Used primarily
    for W&B logging.
    
    Args:
        cfg (DictConfig): Full Hydra configuration with dataset and model sections.
    
    Returns:
        dict[str, any]: Dictionary containing:
            - dataset: Datamodule class name (lowercase, without the "Dataset" suffix)
            - model: Model class name (lowercase)
            - lr: Learning rate
            - seed: Random seed
            - hydra_cfg: Full config as nested dict
            
    Example:
        >>> cfg = OmegaConf.create({
        ...     "dataset": {"datamodule": {"_target_": "torch_concepts.data.CUBDataModule"}},
        ...     "model": {"model_cls": {"_target_": "torch_concepts.nn.ConceptBottleneckModel",
        ...                             "optim_kwargs": {"lr": 0.001}}},
        ...     "seed": 42
        ... })
        >>> parse_hyperparams(cfg)
        {'dataset': 'cubdatamodule', 'model': 'conceptbottleneckmodel',
         'lr': 0.001, 'seed': 42, 'hydra_cfg': {...}}
    """
    hyperparams = {
        "dataset": target_classname(cfg.dataset.datamodule).replace("Dataset", "").lower(),
        "model": target_classname(cfg.model.model_cls).lower(),
        "lr": cfg.model.model_cls.optim_kwargs.lr,
        "seed": cfg.get("seed"),
        "hydra_cfg": OmegaConf.to_container(cfg),
    }
    return hyperparams
