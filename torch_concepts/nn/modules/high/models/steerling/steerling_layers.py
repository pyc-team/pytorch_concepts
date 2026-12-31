"""Steerling concept layers.

``SteerlingEmbeddingToConcept`` wraps the official Steerling ``ConceptHead`` and
adapts it to the PyC ``ConceptLayer`` interface, mapping transformer hidden
states to dense concept logits and exposing the concept embeddings.

``SteerlingConceptEmbeddingMixer`` maps concept weights (the sigmoid of the logits)
and concept embeddings to a latent feature. The feature is the weighted sum of the
embeddings of the top-k concepts.

``SteerlingResidualCorrection`` computes the difference between the hidden state and
its reconstruction from the concepts.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from torch_concepts.nn.modules.low.base.layer import BaseConceptLayer

logger = logging.getLogger(__name__)


def _import_concept_head():
    try:
        import steerling.models.interpretable.concept_head as _ch
        from steerling.models.interpretable.concept_head import ConceptHead
        # # Allow dense logits for all heads (including >50k unknown concepts).
        # _ch.LARGE_CONCEPT_THRESHOLD = float("inf")
        return ConceptHead
    except ImportError as exc:
        raise ImportError(
            "SteerlingEmbeddingToConcept requires the `steerling` package. "
            "Install it with: pip install steerling  (requires Python >= 3.13)"
        ) from exc


class SteerlingEmbeddingToConcept(BaseConceptLayer):
    """PyC wrapper around Steerling's embedding-to-concept head.

    Args:
        in_embeddings: Size of the transformer hidden states.
        out_concepts: Number of concepts.
        **kwargs: Arguments of Steerling's ``ConceptHead``.
    """

    def __init__(
        self,
        in_embeddings: int = 4096,
        out_concepts: int = 33732,
        **kwargs
    ):
        super().__init__(in_embeddings=in_embeddings, out_concepts=out_concepts)

        ConceptHead = _import_concept_head()

        # Initialize the ConceptHead with the resolved kwargs
        self.head: nn.Module = ConceptHead(
            n_embd=in_embeddings, 
            n_concepts=out_concepts, 
            **kwargs
        )

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def embeddings(
        self,
        idxs: torch.Tensor | list[int] | int | None = None,
        cat_factorized: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return concept embeddings for downstream mixing.

        Args:
            idxs: Concept indices to select. ``None`` returns all
                ``out_concepts`` (padding rows excluded).
            cat_factorized: Only affects the factorized layout. When ``True``,
                return ``coef`` and ``basis`` packed into a single tensor
                (concatenated along the concept axis) so a downstream mixer can
                unpack them; when ``False`` (default) return them as a tuple.

        Returns:
            Dense layout: ``(out_concepts, in_embeddings)``.
            Factorized layout, ``cat_factorized=False``: ``(coef, basis)`` with
            shapes ``(out_concepts, rank)`` and ``(in_embeddings, rank)``; the
            full embedding is ``coef @ basis.T``.
            Factorized layout, ``cat_factorized=True``: packed
            ``(out_concepts + in_embeddings, rank)`` where rows ``[:out_concepts]``
            are ``coef`` and rows ``[out_concepts:]`` are ``basis``.
        """
        idxs = slice(self.out_concepts) if idxs is None else idxs
        if self.head.factorize:
            coef = self.head.embedding_coef.weight[idxs]
            basis = self.head.embedding_basis.weight
            if cat_factorized:
                return torch.cat([coef, basis], dim=0)
            return coef, basis
        return self.head.concept_embedding.weight[idxs]

    def embeddings_shape(self, cat_factorized: bool = False) -> torch.Size:
        """Shape of :meth:`embeddings`, computed without allocating the tensor.

        Args:
            cat_factorized: Same meaning as in :meth:`embeddings`. Required to be
                ``True`` for a factorized head (the ``cat_factorized=False`` case
                returns a ``(coef, basis)`` tuple, which has no single shape).

        Returns:
            The shape :meth:`embeddings` would return.
        """
        if self.head.factorize:
            in_embeddings, rank = self.head.embedding_basis.weight.shape
            if not cat_factorized:
                raise ValueError(
                    "embeddings_shape is undefined for a factorized head with "
                    "cat_factorized=False: embeddings() returns a (coef, basis) tuple."
                )
            return torch.Size((self.out_concepts + in_embeddings, rank))
        return torch.Size((self.out_concepts, self.head.concept_embedding.weight.shape[1]))

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Compute dense raw concept logits.

        The logits are clamped to ``[-15, 15]``. The configuration of the head selects
        how they are computed:

        - ``use_attention=False, factorize=False``: linear layer.
        - ``use_attention=False, factorize=True``: linear layer with a weight of rank
          ``r``. The full ``(C, D)`` weight is never allocated.
        - ``use_attention=True``: scaled dot product between a projection of the input
          and the concept embeddings. The full ``(C, D)`` embedding matrix is allocated
          even when ``factorize=True``.

        The linear layers compute the logits in the dtype of the model (``bfloat16`` by
        default), whereas Steerling computes them in ``float32``. The values can
        therefore differ from those of Steerling by rounding.

        Args:
            embeddings: Input embeddings (transformer hidden states) with shape
                ``(batch, in_embeddings)`` or ``(batch, sequence, in_embeddings)``.

        Returns:
            Dense logits with shape ``(batch, out_concepts)`` for 2-D input or
            ``(batch, sequence, out_concepts)`` for 3-D input.
        """
        squeeze = embeddings.dim() == 2
        if squeeze:
            embeddings = embeddings.unsqueeze(1)

        if self.head.use_attention:
            # Embeddings of the concepts, distinct from the input `embeddings`.
            concept_embeddings = self.head._get_embedding_weight()[:self.out_concepts]
            query = self.head.concept_query_projection(embeddings)
            logits = self.head.blocked_logits(
                query,
                concept_embeddings,
                block_size=int(self.head.block_size),
            ).to(embeddings.dtype)
        elif self.head.factorize:
            # Score in rank-r space instead of materializing the full (C, D) predictor
            # weight: logits = embeddings @ (up @ down).T = (embeddings @ down.T) @ up.T.
            down_w = self.head.predictor_down.weight              # (r, D)
            up_w = self.head.predictor_up.weight[:self.out_concepts]  # (C, r)
            h_r = embeddings @ down_w.T                           # (B, T, r)
            logits = (h_r @ up_w.T).clamp(-15, 15)                # (B, T, C)
        else:
            logits = self.head.concept_predictor(embeddings)[..., :self.out_concepts].clamp(-15, 15)

        return logits.squeeze(1) if squeeze else logits


class SteerlingConceptEmbeddingMixer(nn.Module):
    r"""Reconstruct a latent feature from concept weights and concept embeddings.

    Computes ``features = topk(weights) @ embeddings``, as Steerling's ``ConceptHead``.
    The weights are concept activations, i.e. the sigmoid of the concept logits. The
    module has no parameters of its own.

    Two embedding layouts are accepted in :meth:`forward`:

    Dense (``head.factorize == False``):
        ``embeddings`` has shape ``(C, D)``.

    Packed factorized (``head.factorize == True``):
        ``embeddings`` is the packed tensor ``(C + D, R)`` from the encoder's
        ``embeddings(cat_factorized=True)``: rows ``[:C]`` are the coefficients
        ``coef`` ``(C, R)`` and rows ``[C:]`` are the basis ``(D, R)``. The embedding
        of concept ``i`` is ``coef[i] @ basis.T``.

    Args:
        n_concepts: Number of concepts ``C`` (used to split the packed factorized
            embedding).
        head: The Steerling ``ConceptHead`` that gives the embedding layout
            (``factorize``) and the number of top-k concepts (``topk_features``, or
            ``topk`` if it is ``None``).
    """

    def __init__(self, n_concepts: int, head: nn.Module):
        super().__init__()
        self.n_concepts = n_concepts
        self.head = head

    def _feature_k(self) -> int | None:
        """Number of concepts that contribute to the feature.

        ``topk_features`` of the head, or ``topk`` if it is ``None``. If both are
        ``None``, all concepts contribute.
        """
        if self.head.topk_features is not None:
            return self.head.topk_features  
        else:
            return self.head.topk

    def forward(
        self,
        concepts: torch.Tensor,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct the latent feature from concept weights and embeddings.

        Only the embeddings of the top-k concepts are read, and the full ``(C, D)``
        matrix of a factorized head is never allocated.

        Args:
            concepts: Concept weights (activation already applied) with shape
                ``(*leading, C)`` for any number of leading dimensions.
            embeddings: Dense ``(C, D)`` or packed factorized ``(C + D, R)`` tensor.

        Returns:
            Reconstructed latent features with shape ``(*leading, D)``.
        """
        # In the PGM, the embeddings have an extra leading dimension.
        embeddings = embeddings.reshape(embeddings.shape[-2:])
        factorize = self.head.factorize
        if factorize:
            coef = embeddings[: self.n_concepts]    # (C, R)
            basis = embeddings[self.n_concepts :]   # (D, R)
            out_dtype = coef.dtype
        else:
            E = embeddings                          # (C, D)
            out_dtype = E.dtype

        weights = concepts.to(out_dtype)
        C = weights.size(-1)

        k = self._feature_k()
        if k is not None and k < C:
            # Sparse path: keep only the top-k weights and gather their embeddings.
            w_sel, topi = torch.topk(weights, k, dim=-1)   # (*leading, k)
            if factorize:
                coef_sel = coef[topi]                       # (*leading, k, R)
                wc = torch.einsum("...k,...kr->...r", w_sel, coef_sel)
                features = wc @ basis.T                     # (*leading, D)
            else:
                E_sel = E[topi]                             # (*leading, k, D)
                features = torch.einsum("...k,...kd->...d", w_sel, E_sel)
        else:
            # No top-k: dense weighted sum over all concepts.
            if factorize:
                features = (weights @ coef) @ basis.T
            else:
                features = weights @ E

        return features



class SteerlingResidualCorrection(nn.Module):
    r"""Residual between a target tensor and the sum of its reconstruction parts.

    The input is a list ``[target, *parts]``, where the sum of the ``n_terms`` parts
    approximates ``target``. The output is a correction :math:`\varepsilon`, to be used
    as ``h_bar = sum(parts) + epsilon``. The choice of :math:`\varepsilon` sets both the
    value of ``h_bar`` and the gradient that each part receives.

    In Steerling, ``target`` is the hidden state ``h`` of the backbone and the parts are
    the reconstructions ``k_hat`` (known concepts) and ``u_hat`` (unknown concepts).

    :math:`\varepsilon` is the sum of two terms:

    1.  A residual term selected by ``residual_mode``:

        - ``"block_parts"``: :math:`\varepsilon = \text{target} - \sum_i p_i`.
          Then ``h_bar == target``, and the gradient flows only through ``target``.
        - ``"keep_parts"``: :math:`\varepsilon = \text{target} - \sum_i p_i.\mathrm{detach}()`.
          Then ``h_bar == target``, and the gradient flows through ``target`` and
          through the parts.
        - ``"off"``: :math:`\varepsilon = 0`. Then ``h_bar == sum(parts)``, and
          ``target`` is ignored.

    2.  Optional stop-gradient terms. For each index ``i`` in ``stop_grad_parts``,
        :math:`p_i.\mathrm{detach}() - p_i` is added to :math:`\varepsilon`. This term
        is zero and cancels the gradient of ``h_bar`` with respect to :math:`p_i`.
        It is meant for the modes ``"keep_parts"`` and ``"off"``.

    Args:
        input_size (int): Feature size of ``target`` and each part.
        n_terms (int): Number of reconstruction parts (excludes ``target``).
        residual_mode (str): ``"block_parts"``, ``"keep_parts"``, or ``"off"``.
            Defaults to ``"block_parts"``.
        stop_grad_parts (sequence of int, optional): Indices into ``parts`` that
            receive a stop-gradient term. Defaults to none.

    Input / output:
        - Input: an ordered sequence ``[target, *parts]`` of ``n_terms + 1`` tensors,
          each of shape ``(*, input_size)``.
        - Output: :math:`\varepsilon` of shape ``(*, input_size)``.

    Behavior table (``n_terms=2``), where ``h_bar = sum(parts) + epsilon``:

    +-------------------+--------------------+-----------------+-----------------+---------------------------------------+
    | ``residual_mode`` | ``stop_grad_parts``| grad ``part[0]``| grad ``part[1]``| value of ``h_bar``                    |
    +===================+====================+=================+=================+=======================================+
    | ``"block_parts"`` | ``()``             | 0               | 0               | ``target``                            |
    +-------------------+--------------------+-----------------+-----------------+---------------------------------------+
    | ``"keep_parts"``  | ``()``             | 1               | 1               | ``target``                            |
    +-------------------+--------------------+-----------------+-----------------+---------------------------------------+
    | ``"keep_parts"``  | ``(1,)``           | 1               | 0               | ``target``                            |
    +-------------------+--------------------+-----------------+-----------------+---------------------------------------+
    | ``"keep_parts"``  | ``(0,)``           | 0               | 1               | ``target``                            |
    +-------------------+--------------------+-----------------+-----------------+---------------------------------------+
    | ``"off"``         | ``()``             | 1               | 1               | ``part[0] + part[1]`` (target unused) |
    +-------------------+--------------------+-----------------+-----------------+---------------------------------------+
    | ``"off"``         | ``(1,)``           | 1               | 0               | ``part[0] + part[1].detach()``        |
    +-------------------+--------------------+-----------------+-----------------+---------------------------------------+

    For ``n_terms=1`` only the ``stop_grad_parts=()`` rows apply
    (``"block_parts"`` → grad 0, ``"keep_parts"`` → grad 1, ``"off"`` → grad 1 with
    ``h_bar == part``).

    Example:
        >>> agg = SteerlingResidualCorrection(input_size=4, n_terms=1, residual_mode="block_parts")
        >>> target = torch.randn(2, 4)
        >>> part = torch.randn(2, 4, requires_grad=True)
        >>> epsilon = agg([target, part])
        >>> y = part + epsilon
        >>> torch.allclose(y, target)
        True
    """

    _RESIDUAL_MODES = ("block_parts", "keep_parts", "off")

    def __init__(
        self,
        input_size: int,
        n_terms: int,
        residual_mode: str = "block_parts",
        stop_grad_parts=None,
    ):
        super().__init__()
        if n_terms < 1:
            raise ValueError(f"n_terms must be >= 1, got {n_terms}.")
        if residual_mode not in self._RESIDUAL_MODES:
            raise ValueError(
                f"residual_mode must be one of {self._RESIDUAL_MODES}, got {residual_mode!r}."
            )
        self.input_size = input_size
        self.n_terms = n_terms
        self.residual_mode = residual_mode
        self.stop_grad_parts = tuple(stop_grad_parts) if stop_grad_parts else ()
        for idx in self.stop_grad_parts:
            if not 0 <= idx < n_terms:
                raise ValueError(
                    f"stop_grad_parts index {idx} out of range [0, {n_terms})."
                )

    def forward(
        self, 
        inputs: list[torch.Tensor]
    ) -> torch.Tensor:
        """Compute :math:`\\varepsilon` from ``[target, *parts]``.

        Args:
            inputs: Ordered sequence of ``n_terms + 1`` tensors. ``inputs[0]`` is the
                reconstruction ``target``; ``inputs[1:]`` are the ``parts``.

        Returns:
            The correction :math:`\\varepsilon` of shape ``(*, input_size)``.
        """
        target, *parts = inputs
        if len(parts) != self.n_terms:
            raise ValueError(
                f"Expected target + {self.n_terms} parts, got {len(inputs)} inputs."
            )
        if self.residual_mode == "block_parts":
            epsilon = target - sum(parts)
        elif self.residual_mode == "keep_parts":
            epsilon = target - sum(p.detach() for p in parts)
        else:  # "off"
            epsilon = torch.zeros_like(target)
        for idx in self.stop_grad_parts:
            epsilon = epsilon + (parts[idx].detach() - parts[idx])
        return epsilon
