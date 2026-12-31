"""Steerling transformer backbone for text feature extraction.

``CausalDiffusionTextBackbone`` wraps the official Steerling causal-diffusion
transformer and maps token ids to hidden states.

By default the backbone builds the Steerling-8B architecture from the Hub
config and exposes the matching tokenizer. The weights are randomly initialised:
:class:`SteerlingLowLevelModel` loads the pretrained weights.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from .steerling_configs import (
    DEFAULT_MODEL_ID,
    SteerlingConfigSource,
    resolve_steerling_configs,
)
from .steerling_utils import get_steerling_tokenizer

logger = logging.getLogger(__name__)


def _import_steerling_transformer():
    """Lazily import Steerling model/config classes."""
    try:
        from steerling.models.causal_diffusion import CausalDiffusionLM
        from steerling.configs.causal_diffusion import CausalDiffusionConfig
        return CausalDiffusionLM, CausalDiffusionConfig
    except ImportError as exc:
        raise ImportError(
            "CausalDiffusionTextBackbone requires the `steerling` package. "
            "Install it with: pip install steerling  (requires Python >= 3.13)"
        ) from exc


def _causal_diffusion_config_fields(CausalDiffusionConfig: type) -> set[str]:
    """Return fields accepted by the upstream pydantic config class."""
    if hasattr(CausalDiffusionConfig, "model_fields"):
        return set(CausalDiffusionConfig.model_fields)  # Pydantic v2
    if hasattr(CausalDiffusionConfig, "__fields__"):
        return set(CausalDiffusionConfig.__fields__)     # Pydantic v1
    return set()  # unknown version: accept anything


def _to_causal_diffusion_config_kwargs(
    CausalDiffusionConfig: type,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Strip HF wrapper metadata before constructing ``CausalDiffusionConfig``."""
    config = dict(config)
    if config.get("model_type") == "steerling":
        config["model_type"] = "causal_diffusion"  # HF name → upstream name
    if config.get("interpretable") == True:
        config["interpretable"] = False  # HF bool → upstream bool
    fields = _causal_diffusion_config_fields(CausalDiffusionConfig)
    filtered = {key: value for key, value in config.items() if key in fields}
    # print filtered-out keys for debugging
    ignored_keys = set(config) - set(filtered)
    if ignored_keys:
        logger.debug(
            "Ignoring model keys not accepted by CausalDiffusionConfig: %s",
            sorted(ignored_keys),
        )
    return filtered


class CausalDiffusionTextBackbone(nn.Module):
    """Steerling text backbone.

    The layer wraps ``steerling.models.causal_diffusion.CausalDiffusionLM`` and
    returns final hidden states with shape ``(batch, sequence, n_embd)``.

    Args:
        config: Transformer config. If omitted, it is read from ``config_source``.
        vocab_size: Vocabulary size of the transformer.
        tokenizer_model_id: Hugging Face model id or local path of the tokenizer.
        config_model_id: Hugging Face Hub model id of the config. Used only when
            ``config`` is omitted.
        config_source: ``"hub"`` (default) reads the config from the Hub.
            ``"steerling"`` uses the defaults of the installed ``steerling`` package.
            Used only when ``config`` is omitted.

    Attributes:
        out_features: Hidden size ``n_embd`` returned by :meth:`forward`.
        tokenizer: Tokenizer of ``tokenizer_model_id``, loaded on first access.

    Example:
        >>> backbone = CausalDiffusionTextBackbone()  # doctest: +SKIP
        >>> input_ids = torch.tensor([[1, 2, 3]])  # doctest: +SKIP
        >>> hidden = backbone(input_ids)  # doctest: +SKIP
        >>> hidden.shape[-1] == backbone.out_features  # doctest: +SKIP
        True
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        vocab_size: int = 100281,
        tokenizer_model_id: str = DEFAULT_MODEL_ID,
        config_model_id: str = DEFAULT_MODEL_ID,
        config_source: SteerlingConfigSource = "hub"
    ):
        super().__init__()

        # Lazily import the Steerling transformer classes
        CausalDiffusionLM, CausalDiffusionConfig = _import_steerling_transformer()

        if config is None:
            # fetch architecture hyperparams (Hub config or package defaults)
            config, _, _ = resolve_steerling_configs(
                config_source=config_source,
                model_id=config_model_id,
            )

        # strip HF-only keys; remap model_type before passing to Pydantic
        config_kwargs = _to_causal_diffusion_config_kwargs(CausalDiffusionConfig, config)
        
        # Instantiate the Pydantic config class
        config = CausalDiffusionConfig(**config_kwargs)

        # Instantiate the Steerling transformer with the resolved config
        self.transformer = CausalDiffusionLM(
            config=config,
            vocab_size=vocab_size,
        )

        self._vocab_size = vocab_size
        self._out_features = int(config.n_embd)  # hidden dim exposed via property

        self._tokenizer = None # lazy-loaded on first access
        self._tokenizer_model_id = tokenizer_model_id

    @property
    def out_features(self) -> int:
        """Hidden dimension ``n_embd`` returned by :meth:`forward`."""
        return self._out_features

    @property
    def vocab_size(self) -> int:
        """Vocabulary size used by the Steerling transformer."""
        return self._vocab_size

    @property
    def tokenizer(self):
        """Tokenizer of ``tokenizer_model_id``, loaded on first access."""
        if self._tokenizer is None:
            self._tokenizer = get_steerling_tokenizer(self._tokenizer_model_id)
        return self._tokenizer

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        input_embeds: torch.Tensor | None = None,
        return_hidden: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass of CausalDiffusionLM.

        Args:
            input_ids: Token indices [B, T] (may contain mask tokens).
            input_embeds: Pre-computed embeddings [B, T, D]. If provided,
                ``input_ids`` is ignored.
            return_hidden: If True (the default), return hidden states before
                the language-model head; otherwise return token logits.

        Returns:
            With the default ``return_hidden=True``, hidden states with shape
            ``(B, T, n_embd)``. With ``return_hidden=False``, token logits with
            shape ``(B, T, vocab_size)``.
        """
        return self.transformer(
            input_ids, 
            return_hidden=return_hidden, 
            input_embeds=input_embeds
        )

    def __repr__(self) -> str:
        params_b = sum(p.numel() for p in self.parameters()) / 1e9
        return (
            f"CausalDiffusionTextBackbone(out_features={self._out_features}, "
            f"params={params_b:.1f}B)"
        )
