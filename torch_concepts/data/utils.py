"""
Data utility functions for tensor manipulation and transformation.

This module provides utility functions for data processing, including tensor
conversion and image colorization.
"""
import copy
import os
import numpy as np
import pandas as pd
import logging
from collections.abc import Mapping
from typing import Sequence, Union
import torch
from torch import Tensor

from ..tensor import AnnotatedTensor

# Re-export for backward compatibility – the canonical definition lives in
# torch_concepts.utils so that nn modules can import it without pulling in
# the data package.
from ..utils import ensure_list

logger = logging.getLogger(__name__)


def files_exist(files: Sequence[str]) -> bool:
    """
    Check if all files in a sequence exist.

    Args:
        files: Sequence of file paths to check.

    Returns:
        bool: True if all files exist, False otherwise.
              Returns True for empty sequences (vacuous truth).
    """
    files = ensure_list(files)
    return all([os.path.exists(f) for f in files])

def parse_tensor(data: Union[np.ndarray, pd.DataFrame, Tensor, list],
                name: str,
                precision: Union[int, str]) -> Tensor:
    """
    Convert input data to torch tensor with appropriate format.

    Supports conversion from numpy arrays, pandas DataFrames, or existing tensors.

    Args:
        data: Input data as numpy array, DataFrame, Tensor, list.
        name: Name of the data (for error messages).
        precision: Desired numerical precision (16, 32, or 64).

    Returns:
        Tensor: Converted tensor with specified precision.

    Raises:
        TypeError: If data is not in a supported format.
    """
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)
        return convert_precision(data, precision)
    elif isinstance(data, pd.DataFrame):
        data = torch.tensor(data.values)
        return convert_precision(data, precision)
    elif isinstance(data, Tensor):
        return convert_precision(data, precision)
    elif isinstance(data, list):
        data = data
        return data
    else:
        raise TypeError(f"{name} must be np.ndarray, \
            pd.DataFrame, torch.Tensor or a list of filenames, got {type(data)}.")
    

def convert_precision(tensor: Tensor,
                       precision: Union[int, str]) -> Tensor:
    """
    Convert tensor to specified precision.

    Args:
        tensor: Input tensor.
        precision: Target precision ("float16", "float32", or "float64", or 16, 32, 64).

    Returns:
        Tensor: Tensor converted to specified precision.

    Raises:
        ValueError: If precision is not one of the supported values.
    """
    if precision in ("float32", 32):
        tensor = tensor.to(torch.float32)
    elif precision in ("float64", 64):
        tensor = tensor.to(torch.float64)
    elif precision in ("float16", 16):
        tensor = tensor.to(torch.float16)
    else:
        raise ValueError(
            f"Unsupported precision {precision!r}; expected 16, 32, 64 "
            "or 'float16', 'float32', 'float64'."
        )
    return tensor

def resolve_size(size: Union[int, float], n_samples: int) -> int:
    """Convert size specification to absolute number of samples.
    
    Args:
        size: Either an integer (absolute count) or float (fraction in [0, 1]).
        n_samples: Total number of samples in dataset.
        
    Returns:
        int: Absolute number of samples.
        
    Raises:
        ValueError: If fractional size is not in [0, 1] or absolute size is negative.
        TypeError: If size is neither int nor float.
    """
    if isinstance(size, float):
        if not 0.0 <= size <= 1.0:
            raise ValueError(f"Fractional size must be in [0, 1], got {size}")
        return int(size * n_samples + 1e-9)  # 0.29 * 100 is 28.999999999999996
    
    elif isinstance(size, int):
        if size < 0:
            raise ValueError(f"Absolute size must be non-negative, got {size}")
        return size
    
    else:
        raise TypeError(f"Size must be int or float, got {type(size).__name__}")
        
def concat_datasets(*datasets):
    """Concatenate concept datasets row-wise into a single one.

    All datasets must annotate the same concepts in the same order — typically
    several configurations of the *same* dataset that differ only in how they
    were generated (e.g. train and test populations built under different
    generative parameters, so a splitter can hand one population to each split).
    Row order is preserved dataset by dataset, which is what an index-based
    splitter needs to tell the populations apart.

    Args:
        *datasets: Two or more ``ConceptDataset`` instances.

    Returns:
        ConceptDataset: A new dataset object holding the concatenated rows. It
        shares its metadata (annotations, graph, scalers) with the first input;
        only ``input_data`` and ``concepts`` are new tensors.

    Raises:
        ValueError: If fewer than two datasets are given, or if their concept
            annotations, input feature shapes or precisions disagree.

    Example:
        >>> import torch
        >>> from torch_concepts.data import ToyDataset
        >>> from torch_concepts.data.utils import concat_datasets
        >>>
        >>> a = ToyDataset(dataset='xor', n_gen=100, seed=0)
        >>> b = ToyDataset(dataset='xor', n_gen=50, seed=1)
        >>> concat_datasets(a, b).n_samples
        150
    """
    if len(datasets) < 2:
        raise ValueError(
            f"concat_datasets: needs at least two datasets, got {len(datasets)}."
        )
    reference = datasets[0]
    # The rows are stacked into one annotated tensor, so everything describing a
    # row -- the concept axis, the feature shape, the dtype -- has to line up.
    # ``states`` is checked too: same labels with different state names would
    # silently mean different things in the merged concept columns.
    signature = lambda d: (
        list(d.annotations.labels),
        list(d.annotations.cardinalities),
        list(d.annotations.types),
        [list(s) for s in d.annotations.states],
        tuple(d.n_features),
        d.precision,
    )
    fields = ('concept labels', 'cardinalities', 'concept types', 'concept states',
              'input feature shape', 'precision')
    for other in datasets[1:]:
        for field, expected, got in zip(fields, signature(reference), signature(other)):
            if expected != got:
                raise ValueError(
                    f"concat_datasets: every dataset must agree on its {field}; "
                    f"{reference.name} has {expected}, {other.name} has {got}."
                )
    if any(d.embs_precomputed != reference.embs_precomputed for d in datasets[1:]):
        raise ValueError(
            "concat_datasets: cannot mix datasets whose inputs are precomputed "
            "embeddings with datasets holding raw inputs."
        )

    merged = copy.copy(reference)  # shallow: annotations and graph are shared
    merged._cache_args = {"parts": [d.build_config for d in datasets]}  # its own cache folder
    merged.input_data = torch.cat([d.input_data for d in datasets])
    # Annotated, so ``set_concepts`` matches the columns by name instead of
    # re-permuting stored data.
    merged.set_concepts(AnnotatedTensor(
        torch.cat([d.concepts.tensor for d in datasets]),
        reference.concepts.annotations,
        axis=-1,
    ))
    return merged

def colorize(images, colors):
    """
    Colorize grayscale images based on specified colors.

    Converts grayscale images to RGB by assigning the intensity to one
    of three color channels (red, green, or blue).

    Args:
        images: Tensor of shape (N, H, W) containing grayscale images.
        colors: Tensor of shape (N) containing color labels (0=red, 1=green, 2=blue).

    Returns:
        Tensor: Colored images of shape (N, 3, H, W).

    Raises:
        AssertionError: If colors contain values other than 0, 1, or 2.
    """
    assert ((colors >= 0) & (colors <= 2)).all(), "colors must be 0, 1, or 2 (red, green, blue)."
    N = images.shape[0]
    colored_images = torch.zeros((N, 3, images.shape[1], images.shape[2]), dtype=images.dtype, device=images.device)
    indices = torch.arange(N)
    colored_images[indices, colors, :, :] = images
    return colored_images


#: Colour name -> the RGB channel ``colorize`` moves the intensity into.
CHANNELS = {'red': 0, 'green': 1, 'blue': 2}


def assign_colors(labels: Tensor, colors: Sequence[str],
                  coloring: Union[str, Mapping], seed: int) -> Tensor:
    """One colour per image, as an index into ``colors``.

    Args:
        labels: Integer class of each image, shape ``(N,)``.
        colors: Colour names, each one of :data:`CHANNELS`.
        coloring: ``'random'`` to draw the colours uniformly (seeded by
            ``seed``), or a ``{colour: classes}`` map that fixes the colour of
            each class. Every class in ``labels`` must appear in the map.
        seed: Seed of the random draw.

    Returns:
        Tensor: Shape ``(N,)``, the position of each image's colour in ``colors``.
    """
    unknown = [c for c in colors if c not in CHANNELS]
    if unknown:
        raise ValueError(f"unknown colors {unknown}; pick from {list(CHANNELS)}.")
    if coloring == 'random':
        return torch.randint(len(colors), (len(labels),),
                             generator=torch.Generator().manual_seed(seed))
    if not isinstance(coloring, Mapping):
        raise TypeError("`coloring` must be 'random' or a {colour: classes} map, "
                        f"got {type(coloring).__name__}.")
    color_ids = torch.full((len(labels),), -1, dtype=torch.long)
    for index, color in enumerate(colors):
        assigned = torch.isin(labels, torch.tensor(list(coloring.get(color, [])), dtype=torch.long))
        if (color_ids[assigned] >= 0).any():
            twice = sorted(labels[assigned & (color_ids >= 0)].unique().tolist())
            raise ValueError(f"`coloring` gives classes {twice} more than one colour.")
        color_ids[assigned] = index
    if (color_ids < 0).any():
        missing = sorted(labels[color_ids < 0].unique().tolist())
        raise ValueError(f"`coloring` assigns no colour to classes {missing}: "
                         "every class present must appear under exactly one colour.")
    return color_ids
