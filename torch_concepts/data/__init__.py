"""
Data module for concept-based datasets.

This module provides dataset classes and utilities for working with concept-annotated
data, including various benchmark datasets (MNIST, CelebA, CUB, etc.) and custom
concept datasets.
"""

# Submodules
from . import base
from . import datasets
from . import datamodules
from . import generation
from . import preprocessing
from . import scalers
from . import splitters

# Utilities
from . import utils

# IO utilities
from . import io

# Re-export datasets for convenient access
from .datasets.bnlearn import BnLearnDataset
from .datasets.toy import ToyDataset, CompletenessDataset
from .datasets.categorical_toy_dag import ToyDAGDataset
from .datasets.celeba import CelebADataset
from .datasets.pendulum import PendulumDataset
from .datasets.mnist import MNISTEvenOddDataset, MNISTAdditionDataset, MNISTArithmeticDataset
from .datasets.colormnist import ColorMNISTDataset
from .datasets.fashionmnist import ColorFashionMNISTDataset
from .datasets.dsprites_regression import DSpritesRegressionDataset
from .datasets.awa2 import AWA2Dataset
from .datasets.cub import CUBDataset
from .datasets.ham10000 import HAM10000Dataset
from .datasets.wear import WearDataset
from .datasets.cbis_ddsm import CBISDDSMDataset
from .datasets.pneumothorax import PneumothoraxDataset
from .datasets.concept_benchmark import RobotsDataset, SudokuDataset

# Re-export datamodules for convenient access
from .datamodules.bnlearn import BnLearnDataModule
from .datamodules.categorical_toy_dag import ToyDAGDataModule
from .datamodules.completeness import CompletenessDataModule
from .datamodules.celeba import CelebADataModule
from .datamodules.pendulum import PendulumDataModule
from .datamodules.colormnist import ColorMNISTDataModule
from .datamodules.fashionmnist import ColorFashionMNISTDataModule
from .datamodules.mnist_arithmetic import MNISTArithmeticDataModule
from .datamodules.dsprites_regression import DSpritesRegressionDataModule
from .datamodules.awa2 import AWA2DataModule
from .datamodules.cub import CUBDataModule
from .datamodules.ham10000 import HAM10000DataModule
from .datamodules.wear import WearDataModule
from .datamodules.cbis_ddsm import CBISDDSMDataModule
from .datamodules.pneumothorax import PneumothoraxDataModule
from .datamodules.concept_benchmark import RobotsDataModule, SudokuDataModule

__all__ = [
    # Submodules
    "base",
    "datasets",
    "datamodules",
    "generation",
    "preprocessing",
    "scalers",
    "splitters",

    "utils",
    "io",

    # Datasets
    "BnLearnDataset",
    "ToyDataset",
    "CompletenessDataset",
    "ToyDAGDataset",
    "CelebADataset",
    "PendulumDataset",
    "MNISTEvenOddDataset",
    "MNISTAdditionDataset",
    "ColorMNISTDataset",
    "ColorFashionMNISTDataset",
    "MNISTArithmeticDataset",
    "DSpritesRegressionDataset",
    "AWA2Dataset",
    "CUBDataset",
    "HAM10000Dataset",
    "WearDataset",
    "CBISDDSMDataset",
    "PneumothoraxDataset",
    "RobotsDataset",
    "SudokuDataset",

    # DataModules
    "BnLearnDataModule",
    "ToyDAGDataModule",
    "CompletenessDataModule",
    "CelebADataModule",
    "PendulumDataModule",
    "ColorMNISTDataModule",
    "ColorFashionMNISTDataModule",
    "MNISTArithmeticDataModule",
    "DSpritesRegressionDataModule",
    "AWA2DataModule",
    "CUBDataModule",
    "HAM10000DataModule",
    "WearDataModule",
    "CBISDDSMDataModule",
    "PneumothoraxDataModule",
    "RobotsDataModule",
    "SudokuDataModule",
]
