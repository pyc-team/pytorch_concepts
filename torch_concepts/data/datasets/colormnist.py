from typing import Dict, List, Optional, Sequence, Union

import pandas as pd
import torch

from .mnist import default_root, load_mnist
from ..base.dataset import ConceptDataset
from ..utils import CHANNELS, assign_colors, colorize
from ...annotations import Annotations


class ColorMNISTDataset(ConceptDataset):
    """MNIST digits tinted with one colour each.

    Concepts:
        ``digit``: 10-way categorical, the digit drawn in the image.
        ``parity``: binary, 1 when the digit is even.
        ``color``: categorical over ``colors``, the tint of the digit.

    ``parity`` is a deterministic function of ``digit``, which the concept graph
    records as the single edge ``digit -> parity``. Whether ``color`` depends on
    the digit is up to ``coloring`` and is deliberately *not* in the graph. This
    could be used to build a distribution shift between the train and test splits.

    Args:
        root: Directory MNIST is downloaded to. Defaults to ``~/.cache/pyc/mnist`` (or ``$PYC_CACHE/mnist``).
        train: Whether to use the MNIST train split. Default ``True``.
        colors: Colour names to tint with, in concept-value order. Each must be
            one of ``'red'``, ``'green'``, ``'blue'``. Default ``('red', 'green')``.
        coloring: How a colour is assigned to each image.

            * ``'random'`` (default): drawn uniformly, independent of the digit —
              the unbiased setting.
            * a dict ``{colour: [digits]}``: the colour is *determined* by the
              digit, e.g. ``{'red': [0, 1, 2, 3, 4], 'green': [5, 6, 7, 8, 9]}``.
              Every digit must appear exactly once. Build a distribution shift by
              instantiating the train and test splits with different maps.
        seed: Seed for the random colour assignment. Default ``42``.
        concept_subset: Optional subset of concept names.

    Example:
        >>> from torch_concepts.data import ColorMNISTDataset
        >>>
        >>> # Unbiased: colour says nothing about the digit.
        >>> dataset = ColorMNISTDataset()                          # doctest: +SKIP
        >>> dataset.n_features                                     # doctest: +SKIP
        (3, 28, 28)
        >>>
        >>> # Shortcut: low digits are red, high digits green in training...
        >>> train = ColorMNISTDataset(                             # doctest: +SKIP
        ...     train=True,
        ...     coloring={'red': range(5), 'green': range(5, 10)},
        ... )
        >>> # ...and the other way round at test time.
        >>> test = ColorMNISTDataset(                              # doctest: +SKIP
        ...     train=False,
        ...     coloring={'red': range(5, 10), 'green': range(5)},
        ... )
    """

    cache_keys = ("train", "colors", "coloring", "seed")

    def __init__(
        self,
        root: str = None,
        train: bool = True,
        colors: Sequence[str] = ('red', 'green'),
        coloring: Union[str, Dict[str, Sequence[int]]] = 'random',
        seed: int = 42,
        concept_subset: Optional[List[str]] = None,
    ):
        self.root = root or default_root('mnist')
        images, digits = load_mnist(self.root, train)
        color_ids = assign_colors(digits, colors, coloring, seed)

        labels = ['digit', 'parity', 'color']
        graph = pd.DataFrame(0, index=labels, columns=labels)
        graph.loc['digit', 'parity'] = 1

        # ``colorize`` needs the RGB channel, while the concept value is the
        # position in ``colors`` (so its cardinality follows the palette).
        channels = torch.tensor([CHANNELS[c] for c in colors])[color_ids]

        super().__init__(
            input_data=colorize(images, channels),                # (N, 3, 28, 28)
            concepts=torch.stack(
                [digits, (digits % 2 == 0).long(), color_ids], dim=1
            ),
            annotations=Annotations(
                labels=labels,
                cardinalities=[10, 1, len(colors)],
                types=['categorical', 'binary', 'categorical'],
            ),
            graph=graph,
            concept_names_subset=concept_subset,
            name="colormnist",
        )
