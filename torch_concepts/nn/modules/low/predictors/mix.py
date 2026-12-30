import torch
import torch.nn as nn
import numpy as np

from torch_concepts import Annotations
from ..base.layer import BaseConceptLayer
from ....functional import grouped_concept_exogenous_mixture, replace_expand_cols
from typing import List, Union


class MixConceptEmbeddings(nn.Module):
    """Mix the state embeddings of each concept, weighted by the state probabilities.

    A binary concept with probability :math:`\\hat{c}_i` has one input embedding. A
    learned layer (``Linear(m, 2m) + LeakyReLU``, with ``m = in_embeddings``) maps it
    to a positive embedding :math:`w^+_i` and a negative embedding :math:`w^-_i`. The
    output is :math:`\\hat{c}_i w^+_i + (1 - \\hat{c}_i) w^-_i`, as in "Concept
    Embedding Models" (Espinosa Zarlenga et al., NeurIPS 2022).

    A categorical concept has one input embedding per state. The output is their sum,
    weighted by the state probabilities. The embedding of a continuous concept is
    multiplied by its value.

    Args:
        in_concepts: Annotations of the input concepts. Their types and
            cardinalities define which embeddings are mixed together.
        in_embeddings: Number of embedding features per state.

    Example:
        >>> import torch
        >>> from torch_concepts import Annotations
        >>> from torch_concepts.nn import MixConceptEmbeddings
        >>>
        >>> in_ann = Annotations(labels=['digit', 'color'], cardinalities=[10, 2])
        >>> layer = MixConceptEmbeddings(in_concepts=in_ann, in_embeddings=16)
        >>>
        >>> concepts = torch.rand(4, 12)          # (batch, 10 + 2 state probabilities)
        >>> embeddings = torch.randn(4, 12, 16)   # (batch, states, m)
        >>> layer(concepts=concepts, embeddings=embeddings).shape
        torch.Size([4, 2, 16])
    """

    def __init__(
        self,
        in_concepts: Annotations,
        in_embeddings: int,
    ):
        super().__init__()
        self.in_concepts = in_concepts
        self.in_embeddings = in_embeddings
        self.in_embeddings_shape = in_embeddings
        # find positions of concepts with cardinality 1 for Bernoulli to Categorical splitting
        self.cardinalities_expanded = torch.tensor(in_concepts.cardinalities)
        self.binary_mask = torch.from_numpy(np.array(in_concepts.types) != 'continuous')
        cumsum = torch.cumsum(self.cardinalities_expanded, dim=0)
        start_positions = cumsum - self.cardinalities_expanded
        bernoulli_mask = (self.cardinalities_expanded == 1) & self.binary_mask
        self.mask_cardinality_1 = start_positions[bernoulli_mask]
        self.cardinalities_expanded[bernoulli_mask] = 2

        self.bernoulli_to_categorical_embedding_splitter = torch.nn.Sequential(
            torch.nn.Linear(self.in_embeddings_shape, self.in_embeddings_shape*2),
            torch.nn.LeakyReLU(),
            torch.nn.Unflatten(-1, (-1, self.in_embeddings_shape)),
        )

    def forward(
        self,
        concepts: torch.Tensor,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the mixed embedding of each concept.

        Args:
            concepts: Concept probabilities of shape ``(batch, n_states)``, where
                ``n_states`` is the sum of the cardinalities.
            embeddings: State embeddings of shape ``(batch, n_states, in_embeddings)``.

        Returns:
            torch.Tensor: Mixed embeddings of shape ``(batch, n_concepts, in_embeddings)``.
        """
        if len(self.mask_cardinality_1) > 0:
            embeddings_split = self.bernoulli_to_categorical_embedding_splitter(embeddings[:, self.mask_cardinality_1])
            concepts_split = torch.cat([
                concepts[:, self.mask_cardinality_1[:, None]],
                1 - concepts[:, self.mask_cardinality_1[:, None]],
            ], dim=-1)
            embeddings = replace_expand_cols(embeddings, self.mask_cardinality_1, embeddings_split)
            concepts  = replace_expand_cols(concepts,  self.mask_cardinality_1, concepts_split)
        return grouped_concept_exogenous_mixture(
            embeddings,
            concepts,
            groups=list(self.cardinalities_expanded),
        )


class MixConceptEmbeddingToConcept(BaseConceptLayer):
    """
    Concept predictor that mixes concept probabilities with embeddings.

    This predictor implements the Concept Embedding Model (CEM) task predictor.
    :class:`MixConceptEmbeddings` computes one mixed embedding per concept, and a
    linear layer maps the concatenated mixed embeddings to the output concepts.

    Attributes:
        in_concepts (Annotations): Input concepts.
        in_embeddings (int): Number of embedding features per concept state.
        out_concepts (int or Annotations): Output concepts, as given.
        mixture (MixConceptEmbeddings): Mixture of the embeddings of each concept.
        predictor (nn.Linear): Linear layer applied to the mixed embeddings.

    Args:
        in_concepts: Annotations of the input concepts. Their types and
            cardinalities define which embeddings are mixed together.
        in_embeddings: Number of embedding features per concept state.
        out_concepts: Number of output concepts, or their annotations.
        bias: Whether the linear layer has a bias (default: True).

    Example:
        >>> import torch
        >>> from torch_concepts.nn import MixConceptEmbeddingToConcept
        >>> from torch_concepts import Annotations
        >>>
        >>> # Create predictor: 3 concepts (cardinalities 3, 4, 3), 10 embedding dims, 2 outputs
        >>> in_ann = Annotations(labels=['color', 'shape', 'size'], cardinalities=[3, 4, 3])
        >>> predictor = MixConceptEmbeddingToConcept(
        ...     in_concepts=in_ann,
        ...     in_embeddings=10,
        ...     out_concepts=2,
        ... )
        >>>
        >>> # Generate random inputs
        >>> concepts = torch.rand(4, 10)  # batch_size=4, state probabilities (3+4+3=10)
        >>> embeddings = torch.randn(4, 10, 10)  # (batch, total_cardinality, emb_size)
        >>>
        >>> # Forward pass
        >>> output = predictor(concepts=concepts, embeddings=embeddings)
        >>> print(output.shape)
        torch.Size([4, 2])

    References:
        Espinosa Zarlenga et al. "Concept Embedding Models: Beyond the
        Accuracy-Explainability Trade-Off", NeurIPS 2022.
        https://arxiv.org/abs/2209.09056
    """
    def __init__(
        self,
        in_concepts: Annotations,
        in_embeddings: int,
        out_concepts: Union[int, Annotations],
        bias: bool = True,
        **kwargs,
    ):
        super().__init__(
            in_concepts=in_concepts,
            in_embeddings=in_embeddings,
            out_concepts=out_concepts,
        )
        self.mixture = MixConceptEmbeddings(
            in_concepts=in_concepts,
            in_embeddings=in_embeddings,
        )
        self.predictor = torch.nn.Linear(
            self.in_embeddings_shape * len(in_concepts.cardinalities),
            self.out_concepts_shape,
            bias=bias,
        )

    def forward(
        self,
        concepts: torch.Tensor,
        embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through the predictor.

        Args:
            concepts: Concept probabilities of shape ``(batch_size, n_states)``, where
                ``n_states`` is the sum of the cardinalities of ``in_concepts``.
            embeddings: Concept embeddings of shape ``(batch_size, n_states, in_embeddings)``.

        Returns:
            torch.Tensor: Output concepts of shape (batch_size, out_concepts).
        """
        # For concepts with cardinality 1, split the Bernoulli probability into a categorical distribution
        c_mix = self.mixture(concepts, embeddings)  # (batch, n_groups, in_embeddings)
        c_mix = c_mix.flatten(start_dim=1)      # (batch, n_groups * in_embeddings)
        return self.predictor(c_mix)



class MixSumConceptEmbeddingToConcept(BaseConceptLayer):
    """Like :class:`MixConceptEmbeddingToConcept`, but the mixed embeddings are summed
    over the concepts instead of concatenated.

    The linear layer therefore has ``in_embeddings`` inputs, whatever the number of
    concepts.

    Args:
        in_concepts: Annotations of the input concepts. Their types and
            cardinalities define which embeddings are mixed together.
        in_embeddings: Number of embedding features per state.
        out_concepts: Number of output concepts, or their annotations.
        bias: Whether the linear layer has a bias (default: True). With ``False``
            the output is a sum of one linear term per concept.
    """

    def __init__(
        self,
        in_concepts: Annotations,
        in_embeddings: int,
        out_concepts: Union[int, Annotations],
        bias: bool = True,
        **kwargs
    ):
        super().__init__(
            in_concepts=in_concepts,
            in_embeddings=in_embeddings,
            out_concepts=out_concepts,
        )
        self.mixture = MixConceptEmbeddings(
            in_concepts=in_concepts,
            in_embeddings=in_embeddings,
        )
        self.predictor = torch.nn.Linear(
            self.in_embeddings_shape, self.out_concepts_shape, bias=bias,
        )

    def forward(self, concepts: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        c_mix = self.mixture(concepts, embeddings)  # same as CEM-layer (batch, n_groups, in_embeddings)
        c_mix = c_mix.sum(dim=1)                # (batch, in_embeddings)
        return self.predictor(c_mix)
