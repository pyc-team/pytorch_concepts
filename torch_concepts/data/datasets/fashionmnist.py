"""FashionMNIST clothes, tinted with one colour each.

The images come from ``torchvision.datasets.FashionMNIST``, which downloads and
caches the raw files, so nothing extra is written to disk.
"""
import os
from typing import List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd
import torch
from torchvision.datasets import FashionMNIST

from ..base.dataset import ConceptDataset
from ..utils import CHANNELS, assign_colors, colorize
from ...annotations import Annotations
from ...env import DATA_ROOT


def load_fashion_mnist(root: str, train: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load raw FashionMNIST, downloading it on first use.

    Returns:
        Tuple of ``(images, classes)``: images of shape ``(N, 28, 28)`` scaled to
        ``[0, 1]``, and their integer class labels of shape ``(N,)``.
    """
    data = FashionMNIST(root=root, train=train, download=True)
    return data.data.float() / 255.0, data.targets.long()


class ColorFashionMNISTDataset(ConceptDataset):
    """FashionMNIST clothes tinted with one colour each.

    Concepts:
        ``clothing``: 10-way categorical, the item (``FashionMNIST.classes``).
        ``color``: categorical over ``colors``, the tint of the item.

    Whether the colour depends on the item is up to ``coloring``, and is
    deliberately *not* in the concept graph: an item-to-colour map in training
    and another at test time builds a distribution shift.

    Args:
        root: Directory FashionMNIST is downloaded to. Defaults to
            ``~/.cache/pyc/fashionmnist`` (or ``$PYC_CACHE/fashionmnist``).
        train: Whether to use the FashionMNIST train split. Default ``True``.
        colors: Colour names to tint with, in concept-value order, among
            ``'red'``, ``'green'`` and ``'blue'``. Default ``('red', 'green')``.
        coloring: ``'random'`` (default) draws each colour uniformly; a dict
            ``{colour: [classes]}``, e.g. ``{'red': range(5), 'green': range(5, 10)}``,
            fixes the colour of every item class.
        seed: Seed for the random colour assignment. Default ``42``.
        concept_subset: Optional subset of concept names.

    Example:
        >>> from torch_concepts.data import ColorFashionMNISTDataset
        >>> dataset = ColorFashionMNISTDataset()                   # doctest: +SKIP
        >>> dataset.n_features, dataset.concept_names              # doctest: +SKIP
        ((3, 28, 28), ['color', 'clothing'])
    """

    cache_keys = ("train", "colors", "coloring", "seed")

    def __init__(
        self,
        root: str = None,
        train: bool = True,
        colors: Sequence[str] = ('red', 'green'),
        coloring: Union[str, Mapping[str, Sequence[int]]] = 'random',
        seed: int = 42,
        concept_subset: Optional[List[str]] = None,
    ):
        self.root = root or os.path.join(DATA_ROOT, 'fashionmnist')
        images, classes = load_fashion_mnist(self.root, train)
        color_ids = assign_colors(classes, colors, coloring, seed)
        channels = torch.tensor([CHANNELS[c] for c in colors])[color_ids]

        labels = ['clothing', 'color']
        super().__init__(
            input_data=colorize(images, channels),                # (N, 3, 28, 28)
            concepts=torch.stack([classes, color_ids], dim=1),
            annotations=Annotations(
                labels=labels,
                states=[list(FashionMNIST.classes), list(colors)],
                cardinalities=[10, len(colors)],
                types=['categorical', 'categorical'],
            ),
            graph=pd.DataFrame(0, index=labels, columns=labels),
            concept_names_subset=concept_subset,
            name="fashionmnist",
        )
