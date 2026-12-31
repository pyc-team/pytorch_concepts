"""PyTorch Lightning Trainer configuration and setup utilities.

This module extends PyTorch Lightning's Trainer class with project-specific
configurations including W&B logging, model checkpointing, and early stopping.
"""

from time import time

from omegaconf import DictConfig
from pytorch_lightning import Trainer as _Trainer_
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.loggers.logger import DummyLogger

from torch_concepts.env import PROJECT_NAME, WANDB_ENTITY
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from conceptarium.hydra import parse_hyperparams
from wandb.sdk.lib.runid import generate_id     
        
def _get_logger(cfg: DictConfig):
    """Create and configure a W&B logger from Hydra config.
    
    Sets up W&B logging with automatic experiment naming and grouping based
    on dataset, model, and hyperparameters.
    
    Args:
        cfg (DictConfig): Full Hydra configuration containing trainer.logger,
            seed, dataset, model, and hyperparameter settings.
    
    Returns:
        WandbLogger: Configured W&B logger instance.
        
    Raises:
        ValueError: If logger type is not "wandb".
        
    Note:
        Run naming format: "seed{seed}.{timestamp}"
        Group format: "{dataset}.{model}.lr{lr}", followed by ".{notes}" if
        ``notes`` is set
    """
    name = f"seed{cfg.get('seed', '')}.{int(time())}"
    group_format = (
        "{dataset}.{model}.lr{lr}"
    )
    group = group_format.format(**parse_hyperparams(cfg))
    if cfg.get("notes") is not None:
        group = f"{group}.{cfg.notes}"
    if cfg.trainer.logger == "wandb":
        logger = WandbLogger(
            project=PROJECT_NAME,
            entity=WANDB_ENTITY,
            log_model=cfg.trainer.get("log_model", False), # Automatically log checkpoints from ModelCheckpoint callback
            id=generate_id(),
            save_dir=HydraConfig.get().runtime.output_dir,
            name=name,
            group=group,
        )
    else:
        raise ValueError(f"Unknown logger {cfg.trainer.logger}")
    return logger


class Trainer(_Trainer_):
    """Extended PyTorch Lightning Trainer with project-specific defaults.
    
    Automatically configures:
    - Model checkpointing (if a metric to monitor is specified)
    - Early stopping (if both the monitored metric and patience are specified)
    - Learning rate monitoring
    - W&B logging (if logger is specified)
    - Device accelerator from config
    
    Args:
        cfg (DictConfig): Hydra configuration containing trainer settings:
            - trainer.monitor: Metric to monitor for checkpointing/early
              stopping. Lower values are considered better.
            - trainer.patience: Early stopping patience (epochs)
            - trainer.save_top_k: Number of best checkpoints to keep (default: 1)
            - trainer.save_last: Also save the last checkpoint (default: False)
            - trainer.save_weights_only: Save the weights without the optimizer
              state (default: True)
            - trainer.logger: Logger type ("wandb" or None for DummyLogger)
            - trainer.log_model: Save checkpoints to W&B (default: False)
            - trainer.callbacks: List of configurations of additional callbacks
            - Other pytorch_lightning.Trainer arguments

            With the W&B logger, the ``dataset``, ``model`` and ``seed``
            sections are also needed to name the run.
            
    Example:
        >>> cfg = OmegaConf.create({
        ...     "trainer": {
        ...         "max_epochs": 100,
        ...         "monitor": "val_loss",
        ...         "patience": 10,
        ...         "logger": None
        ...     }
        ... })
        >>> trainer = Trainer(cfg)
        >>> trainer.fit(model, datamodule=datamodule)
    """
    def __init__(self, cfg: DictConfig):
        callbacks = []
        if cfg.trainer.get("monitor", None) is not None:
            if cfg.trainer.get("patience", None) is not None:
                callbacks.append(
                    EarlyStopping(
                        monitor=cfg.trainer.monitor,
                        patience=cfg.trainer.patience,
                    )
                )
            callbacks.append(
                ModelCheckpoint(
                    dirpath="checkpoints",
                    every_n_epochs=None,
                    monitor=cfg.trainer.monitor,
                    save_top_k=cfg.trainer.get("save_top_k", 1),
                    mode="min",
                    save_last=cfg.trainer.get("save_last", False),
                    save_weights_only=cfg.trainer.get("save_weights_only", True),
                )
            )
        callbacks.append(
            LearningRateMonitor(
                logging_interval="step",
            )
        )
        # Extra callbacks straight from the config.
        for callback_cfg in cfg.trainer.get("callbacks") or []:
            callbacks.append(instantiate(callback_cfg, _convert_="all"))

        # logger selection and setup
        if cfg.trainer.get("logger") is not None:
            logger = _get_logger(cfg)
        else:
            logger = DummyLogger()

        trainer_kwargs = {
            k: v
            for k, v in cfg.trainer.items()
            if k not in ["monitor", "patience", "logger", "log_model", "save_top_k", "save_last", "save_weights_only", "callbacks"]
        }
        super().__init__(
            callbacks=callbacks,
            logger=logger,
            **trainer_kwargs,
        )
