"""Greyscale MNIST datasets with concept annotations.

The raw files are downloaded and cached by ``torchvision.datasets.MNIST``. The
images are assembled in memory, and no processed files are written to disk.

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

    Image ``i`` of the ``N`` MNIST images is paired with image ``N - 1 - i``, and
    the two are concatenated horizontally into a ``(1, 28, 56)`` image. Each image
    is used once, so there are ``N // 2`` samples.

    Concepts:
        ``first_digit``, ``second_digit``: 10-way categorical, the two digits.
        ``sum``: 19-way categorical, their sum (0 to 18).

    In the concept graph, both digits are parents of the sum. To study
    incomplete concepts, remove the second digit with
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
        # Pair image i with image N - 1 - i, using each image once.
        half = len(images) // 2
        first, second = images[:half], images.flip(0)[:half]
        first_digit, second_digit = digits[:half], digits.flip(0)[:half]

        labels = ['first_digit', 'second_digit', 'sum']
        graph = pd.DataFrame(0, index=labels, columns=labels)
        graph.loc[['first_digit', 'second_digit'], 'sum'] = 1

        super().__init__(
            input_data=torch.cat([first, second], dim=-1).unsqueeze(1),  # (N // 2, 1, 28, 56)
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

    Each image reads ``first op second``. The images of the digit 0 are removed,
    to avoid divisions by zero, and the others are paired as in
    :class:`MNISTAdditionDataset`. The operator cycles through ``operators`` with
    the sample index. The ``(28, 84)`` image of the equation is padded to a square
    and repeated over three channels, ``(3, 84, 84)``, the format expected by
    ImageNet backbones.

    Concepts:
        ``first_digit``, ``second_digit``: continuous, the two digits (1 to 9).
        ``result``: continuous, the value of the equation.

    Args:
        root: Directory MNIST is downloaded to. Defaults to ``~/.cache/pyc/mnist`` (or ``$PYC_CACHE/mnist``).
        train: Whether to use the MNIST train split. Default ``True``.
        operators: The operators to use, among ``'+'``, ``'-'``, ``'x'`` and
            ``'/'``. Default: all four.
        concept_subset: Optional subset of concept names.
        label_descriptions: Optional dictionary mapping concept names to descriptions.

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
        images, digits = images[digits != 0], digits[digits != 0].float()
        half = len(images) // 2
        first, second = digits[:half], digits.flip(0)[:half]
        chosen = torch.tensor([OPERATORS.index(op) for op in operators])
        operator = chosen[torch.arange(len(first)) % len(chosen)]   # index into OPERATORS
        results = torch.stack([first + second, first - second, first * second, first / second], 1)

        labels = ['first_digit', 'second_digit', 'result']
        graph = pd.DataFrame(0, index=labels, columns=labels)
        graph.loc[['first_digit', 'second_digit'], 'result'] = 1

        super().__init__(
            input_data=torch.cat(
                [images[:half], _operator_glyphs()[operator], images.flip(0)[:half]], dim=-1
            ).unsqueeze(1),                                                # (N // 2, 1, 28, 84)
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
