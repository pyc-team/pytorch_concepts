"""
Linear predictor modules for concept-based models.

This module provides linear prediction layers that transform concept
representations into new concept representations using a linear layer.
"""
from typing import Union

import torch

from torch_concepts import Annotations, AnnotatedTensor
from ..base.layer import BaseConceptLayer

from ....functional import prune_linear_layer


class LinearConceptToConcept(BaseConceptLayer):
    """
    Linear concept predictor.

    This predictor transforms input concept representations into other concept
    representations using a linear layer. No activation is applied to the output,
    which is usually interpreted as logits.

    Attributes:
        in_concepts (int or Annotations): Input concepts, as given.
        out_concepts (int or Annotations): Output concepts, as given.
        predictor (nn.Linear): The linear layer.

    Args:
        in_concepts: Number of input concept representations, or their annotations.
        out_concepts: Number of output concept representations, or their annotations.
        *args: Additional arguments for torch.nn.Linear.
        **kwargs: Additional keyword arguments for torch.nn.Linear.

    Example:
        >>> import torch
        >>> from torch_concepts.nn import LinearConceptToConcept
        >>>
        >>> # Create predictor
        >>> predictor = LinearConceptToConcept(
        ...     in_concepts=10,
        ...     out_concepts=5
        ... )
        >>>
        >>> # Forward pass
        >>> in_concepts = torch.rand(2, 10)  # batch_size=2, in_concepts=10
        >>> out_concepts = predictor(in_concepts)
        >>> print(out_concepts.shape)
        torch.Size([2, 5])

    References:
        Koh et al. "Concept Bottleneck Models", ICML 2020.
        https://arxiv.org/pdf/2007.04612
    """

    def __init__(
        self,
        in_concepts: Union[int, Annotations],
        out_concepts: Union[int, Annotations],
        *args,
        **kwargs,
    ):
        """
        Initialize the predictor.

        Args:
            in_concepts: Number of input concept representations.
            out_concepts: Number of output concept representations.
        """
        super().__init__(
            in_concepts=in_concepts,
            out_concepts=out_concepts,
        )
        # To init the linear, we use the resolved widths
        # as in/out_concepts may be counts or Annotations.
        self.predictor = torch.nn.Linear(
            self.in_concepts_shape,
            self.out_concepts_shape,
            *args,
            **kwargs,
        )

    def forward(
        self,
        concepts: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through the predictor.

        Args:
            concepts: Input concepts of shape (..., in_concepts).

        Returns:
            torch.Tensor: Predicted concepts (e.g. logits) of shape (..., out_concepts).
        """
        return self.predictor(concepts)

    @property
    def named_weight(self) -> AnnotatedTensor:
        """The weights, one column per input concept (per state if categorical), sliceable by
        name: ``layer.named_weight["round"]``. Needs ``in_concepts`` given as Annotations."""
        if not isinstance(self.in_concepts, Annotations):
            raise ValueError("named_weight needs the layer built with in_concepts as Annotations, not a count.")
        return AnnotatedTensor(self.predictor.weight, self.in_concepts)

    def prune(self, mask: torch.Tensor):
        """
        Remove the input features where the mask is False/0.

        The pruned layer reads its input by position, even if it was built with
        ``in_concepts`` as Annotations.

        Args:
            mask: Binary mask of shape (in_concepts,) indicating which
                  features to keep (True/1) or remove (False/0).

        Example:
            >>> import torch
            >>> from torch_concepts.nn import LinearConceptToConcept
            >>>
            >>> predictor = LinearConceptToConcept(in_concepts=10, out_concepts=5)
            >>>
            >>> # Prune first 3 features
            >>> mask = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=torch.bool)
            >>> predictor.prune(mask)
            >>>
            >>> # Now only accepts 7 input features
            >>> concepts = torch.randn(2, 7)
            >>> output = predictor(concepts)
            >>> print(output.shape)
            torch.Size([2, 5])
        """
        self.in_concepts = sum(mask.int())
        self.predictor = prune_linear_layer(self.predictor, mask, dim=0)
