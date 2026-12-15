"""Greyscale MNIST datasets with concept annotations.

These datasets wrap ``torchvision.datasets.MNIST``, which already downloads and
caches the raw IDX files, so nothing extra is written to disk: the images are
assembled in memory and handed to :class:`ConceptDataset`.

See Also
--------
torch_concepts.data.ColorMNISTDataset : the colorized variant
"""
import os
from typing import List, Optional, Sequence, Tuple

import pandas as pd
import torch
import torch.nn.functional as F

from torchvision.datasets import MNIST

from ..base.dataset import ConceptDataset
from ...annotations import Annotations
from ...env import DATA_ROOT


def load_mnist(root: str, train: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load raw MNIST, downloading it on first use.

    Args:
        root: Directory torchvision downloads MNIST into.
        train: Whether to use the train split (else the test split).

    Returns:
        Tuple of ``(images, digits)``: images of shape ``(N, 28, 28)`` scaled to
        ``[0, 1]``, and their integer digit labels of shape ``(N,)``.
    """
    mnist = MNIST(root=root, train=train, download=True)
    return mnist.data.float() / 255.0, mnist.targets.long()


def default_root(name: str) -> str:
    """``~/.cache/pyc/<name>``, or ``$PYC_CACHE/<name>``."""
    return os.path.join(DATA_ROOT, name)


class MNISTEvenOddDataset(ConceptDataset):
    """MNIST with the digit as a concept and its parity as the task.

    Concepts:
        ``digit``: 10-way categorical, the digit drawn in the image.
        ``parity``: binary, 1 when the digit is even.

    ``parity`` is a deterministic function of ``digit``, which the concept graph
    records as the single edge ``digit -> parity``.

    Args:
        root: Directory MNIST is downloaded to. Defaults to ``~/.cache/pyc/mnist`` (or ``$PYC_CACHE/mnist``).
        train: Whether to use the MNIST train split. Default ``True``.
        concept_subset: Optional subset of concept names.

    Example:
        >>> from torch_concepts.data import MNISTEvenOddDataset
        >>> dataset = MNISTEvenOddDataset()                   # doctest: +SKIP
        >>> dataset.n_features, dataset.concept_names         # doctest: +SKIP
        ((1, 28, 28), ['parity', 'digit'])
    """

    cache_keys = ("train",)

    def __init__(
        self,
        root: str = None,
        train: bool = True,
        concept_subset: Optional[List[str]] = None,
    ):
        self.root = root or default_root('mnist')
        images, digits = load_mnist(self.root, train)

        labels = ['digit', 'parity']
        graph = pd.DataFrame(0, index=labels, columns=labels)
        graph.loc['digit', 'parity'] = 1

        super().__init__(
            input_data=images.unsqueeze(1),                       # (N, 1, 28, 28)
            concepts=torch.stack([digits, (digits % 2 == 0).long()], dim=1),
            annotations=Annotations(
                labels=labels,
                cardinalities=[10, 1],
                types=['categorical', 'binary'],
            ),
            graph=graph,
            concept_names_subset=concept_subset,
            name="MNISTEvenOddDataset",
        )


class MNISTAdditionDataset(ConceptDataset):
    """Pairs of MNIST digits side by side, with their sum as the task.

    Image ``i`` is paired with image ``-i`` (i.e. the ``i``-th from the end) and
    the two are concatenated horizontally into a ``(1, 28, 56)`` image.

    Concepts:
        ``first_digit``, ``second_digit``: 10-way categorical, the two digits.
        ``sum``: 19-way categorical, their sum (0 to 18).

    The concept graph records that both digits determine the sum. For the
    partially-annotated variant of this task, hide the second digit with
    ``concept_subset=['first_digit', 'sum']``.

    Args:
        root: Directory MNIST is downloaded to. Defaults to ``~/.cache/pyc/mnist`` (or ``$PYC_CACHE/mnist``).
        train: Whether to use the MNIST train split. Default ``True``.
        concept_subset: Optional subset of concept names.

    Example:
        >>> from torch_concepts.data import MNISTAdditionDataset
        >>> dataset = MNISTAdditionDataset()                  # doctest: +SKIP
        >>> dataset.n_features                                # doctest: +SKIP
        (1, 28, 56)
    """

    cache_keys = ("train",)

    def __init__(
        self,
        root: str = None,
        train: bool = True,
        concept_subset: Optional[List[str]] = None,
    ):
        self.root = root or default_root('mnist')
        images, digits = load_mnist(self.root, train)
        # Pair each image with its mirror-index partner, so the two operands are
        # different images without drawing any randomness.
        first, second = images, images.flip(0)
        first_digit, second_digit = digits, digits.flip(0)

        labels = ['first_digit', 'second_digit', 'sum']
        graph = pd.DataFrame(0, index=labels, columns=labels)
        graph.loc[['first_digit', 'second_digit'], 'sum'] = 1

        super().__init__(
            input_data=torch.cat([first, second], dim=-1).unsqueeze(1),  # (N, 1, 28, 56)
            concepts=torch.stack(
                [first_digit, second_digit, first_digit + second_digit], dim=1
            ),
            annotations=Annotations(
                labels=labels,
                cardinalities=[10, 10, 19],
                types=['categorical', 'categorical', 'categorical'],
            ),
            graph=graph,
            concept_names_subset=concept_subset,
            name="MNISTAdditionDataset",
        )


OPERATORS = ('+', '-', 'x', '/')


def _operator_glyphs() -> torch.Tensor:
    """``+``, ``-``, ``x`` and ``/`` as 28x28 strokes, drawn without a font so that
    every machine draws the same images."""
    glyphs = torch.zeros(4, 28, 28)
    glyphs[0, 13:15, 6:22] = glyphs[0, 6:22, 13:15] = 1      # +
    glyphs[1, 13:15, 6:22] = 1                               # -
    rows = torch.arange(6, 22)
    for shift in (0, 1):                                     # 2-pixel diagonals
        glyphs[2, rows, rows + shift] = 1                    # x
        glyphs[2, rows, 27 - rows - shift] = 1
        glyphs[3, rows, 27 - rows - shift] = 1               # /
    return glyphs


class MNISTArithmeticDataset(ConceptDataset):
    """Equations of two MNIST digits, with their result as a regression task.

    Each image reads ``first op second``. The digits are paired as in
    :class:`MNISTAdditionDataset` (image ``i`` with image ``-i``), after dropping
    zeros so that nothing is divided by zero, and the operator cycles through
    ``operators`` with the index. The ``(28, 84)`` equation is served padded to a
    square ``(3, 84, 84)`` image, which ImageNet backbones resize and center-crop
    whole.

    Concepts:
        ``first_digit``, ``second_digit``: continuous, the two digits (1 to 9).
        ``result``: continuous, the value of the equation.

    Args:
        root: Directory MNIST is downloaded to. Defaults to ``~/.cache/pyc/mnist`` (or ``$PYC_CACHE/mnist``).
        train: Whether to use the MNIST train split. Default ``True``.
        operators: The operators to use, among ``'+'``, ``'-'``, ``'x'`` and
            ``'/'``. Default: all four.
        concept_subset: Optional subset of concept names.
        label_descriptions: Optional ``{concept: description}`` map, kept as is.

    Example:
        >>> from torch_concepts.data import MNISTArithmeticDataset
        >>> dataset = MNISTArithmeticDataset()                # doctest: +SKIP
        >>> dataset.n_features                                # doctest: +SKIP
        (3, 84, 84)
    """

    cache_keys = ("train", "operators")

    def __init__(
        self,
        root: str = None,
        train: bool = True,
        operators: Sequence[str] = OPERATORS,
        concept_subset: Optional[List[str]] = None,
        label_descriptions: Optional[dict] = None,
    ):
        if not operators or not set(operators) <= set(OPERATORS):
            raise ValueError(f"operators must be chosen among {OPERATORS}, got {operators!r}")
        self.root = root or default_root('mnist')
        self.label_descriptions = label_descriptions
        images, digits = load_mnist(self.root, train)
        images, first = images[digits != 0], digits[digits != 0].float()
        second = first.flip(0)
        chosen = torch.tensor([OPERATORS.index(op) for op in operators])
        operator = chosen[torch.arange(len(first)) % len(chosen)]   # index into OPERATORS
        results = torch.stack([first + second, first - second, first * second, first / second], 1)

        labels = ['first_digit', 'second_digit', 'result']
        graph = pd.DataFrame(0, index=labels, columns=labels)
        graph.loc[['first_digit', 'second_digit'], 'result'] = 1

        super().__init__(
            input_data=torch.cat(
                [images, _operator_glyphs()[operator], images.flip(0)], dim=-1
            ).unsqueeze(1),                                                # (N, 1, 28, 84)
            concepts=torch.stack(
                [first, second, results.gather(1, operator[:, None]).squeeze(1)], dim=1
            ),
            annotations=Annotations(
                labels=labels,
                cardinalities=[1, 1, 1],
                types=['continuous', 'continuous', 'continuous'],
            ),
            graph=graph,
            concept_names_subset=concept_subset,
            name="MNISTArithmeticDataset",
        )

    def __getitem__(self, item):
        sample = super().__getitem__(item)
        if not self.embs_precomputed:  # square and 3-channel, as ImageNet backbones expect
            x = F.pad(sample['inputs']['x'], (0, 0, 28, 28))               # (1, 84, 84)
            sample['inputs']['x'] = torch.cat([x] * 3, dim=-3)
        return sample

    @property
    def n_features(self) -> tuple:
        return tuple(self[0]['inputs']['x'].shape)

    @property
    def shape(self) -> tuple:
        return (self.n_samples, *self.n_features)
