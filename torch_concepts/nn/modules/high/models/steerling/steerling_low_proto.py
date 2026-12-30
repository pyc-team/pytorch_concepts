
"""Low-level Steerling model with concept prototypes.

``SteerlingLowLevelModelPrototypes`` extends :class:`SteerlingLowLevelModel`. The
logits of selected known concepts are replaced by scores that measure the similarity
between each token and a set of example texts, called prototypes.
"""

import logging
import torch
from . import SteerlingLowLevelModel
from .steerling_utils import (
    load_steerling_concept_names,
    top_concepts,
)

logger = logging.getLogger(__name__)

# Steerling components that can be pretrained-loaded and/or frozen.
_ALL_COMPONENTS = ("backbone", "known_head", "unknown_head", "lm_head")


class SteerlingLowLevelModelPrototypes(SteerlingLowLevelModel):
    """Steerling model that scores selected known concepts with prototypes.

    The prototypes of a concept are texts ordered from the least to the most related
    to the concept. Each prototype is represented by a hidden state of the backbone,
    and is assigned a value. The values are evenly spaced from -15 (first prototype) to
    15 (last prototype), which is the range of the concept logits. The score of a token
    is the average of these values, weighted by a softmax over the negative Euclidean
    distances between the hidden state of the token and the prototypes. At least two
    prototypes per concept are needed.

    The scores replace the logits of the concept in the output ``known_concepts``. The
    reconstructed latent and the token logits do not depend on them.

    The constructor arguments are those of :class:`SteerlingLowLevelModel`.

    Example::

        model = SteerlingLowLevelModelPrototypes().to("cuda")

        # The keys are concept indices, the values are texts ordered from the least
        # to the most related to the concept.
        model.generate(
            "As an Italian living abroad I miss",
            n_new_tokens=20,
            prototypes={0: ["an unrelated text", "a text about the concept"]},
        )
    """

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        proto_h_dict: dict,
    ) -> dict[str, torch.Tensor | None]:
        """Compute the token logits and the intermediate tensors.

        Args:
            input_ids: Token ids of a single sequence, shape ``(1, T)``.
            proto_h_dict: Maps the index of a known concept to the hidden states of
                its prototypes, a tensor of shape ``(n_prototypes, D)`` ordered from
                the least to the most related prototype.

        Returns:
            The same dictionary as :meth:`SteerlingLowLevelModel.forward`. In
            ``known_concepts``, the logits of the concepts in ``proto_h_dict`` are
            replaced by the prototype scores.
        """
        h = self.backbone(input_ids)
        k = self.known_head(h)
        k_embs = self.known_embeddings()
        k_hat = self.known_concept_mixer(torch.sigmoid(k), k_embs)

        for concept_id, concept_proto_h in proto_h_dict.items():
            distances = torch.cdist(concept_proto_h, h.squeeze(0), p=2)
            weights = torch.softmax(-distances, dim=0).T
            scores = torch.linspace(-15, 15, concept_proto_h.shape[0], dtype=distances.dtype, device=distances.device)
            concept_score = weights @ scores
            k[0, :, concept_id] = concept_score

        u = u_hat = None
        if self.unknown_head is not None:
            # Detach so unknown loss can't back-prop into the transformer.
            u = self.unknown_head(h.detach())
            u_embs = self.unknown_embeddings(cat_factorized=True)
            u_hat = self.unknown_concept_mixer(torch.sigmoid(u), u_embs)
            parts = (k_hat, u_hat)
        else:
            parts = (k_hat,)

        epsilon = self.epsilon_correction([h, *parts])
        h_bar = sum(parts) + epsilon

        return {
            "out_tokens": self.lm_head(h_bar),
            "known_concepts": k,
            "unknown_concepts": u,
            "known_mixed": k_hat,
            "unknown_mixed": u_hat,
            "epsilon": epsilon,
            "reconstructed_latent": h_bar,
        }

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        n_new_tokens: int,
        topk_concepts: int = 5,
        prototypes: dict | None = None,
        verbose: bool = True,
    ) -> str:
        """Procedurally unmask and generate tokens after a text prompt.

        At each step the model scores all still-masked positions, picks the
        one with the highest confidence (max token probability), fills it
        with the argmax token, and repeats until all ``n_new_tokens``
        positions are filled.

        Args:
            prompt: Text prompt to condition on.
            n_new_tokens: Number of tokens to generate.
            topk_concepts: Number of top known concepts to print for each newly
                filled token, and for the text that precedes it.
            prototypes: Maps the index of a known concept to its prototypes, a list of
                strings ordered from the least to the most related to the concept. A
                prototype is represented by the mean of the hidden states of its
                tokens. Required.
            verbose: Print each decoding step to stdout. The prompt and the prototypes
                are printed in all cases.

        Returns:
            The generated continuation (excluding the prompt).
        """
        tokenizer = self.tokenizer
        mask_id = tokenizer.mask_token_id

        # Special tokens that must not be generated. The model gives a high score to
        # the mask token at masked positions.
        banned_ids = [mask_id]
        if tokenizer.pad_token_id is not None:
            banned_ids.append(tokenizer.pad_token_id)

        input_ids, _, _ = self.build_input(prompt, n_new_tokens)
        input_ids = input_ids.to(self.device)

        prompt_len = (input_ids[0] != mask_id).sum().item()

        print("Prompt:")
        print(prompt)

        concept_names = load_steerling_concept_names()
        proto_h_dict = {}
        for concept_id, proto_list in prototypes.items():
            print(f"\nLoading prototype of concept {concept_names[concept_id]}:")
            proto_h_list = []
            for i, proto in enumerate(proto_list):
                print(f"  prototype {i}: {proto}")
                proto_input_ids, _, _ = self.build_input(proto, n_new_tokens=0)
                proto_input_ids = proto_input_ids.to(self.device)
                proto_h = self.backbone(proto_input_ids)
                proto_h_list.append(proto_h[0].mean(dim=0))
            proto_h_dict[concept_id] = torch.stack(proto_h_list)

        if verbose:
            print(f"\n\nGenerating {n_new_tokens} tokens one at a time:")

        for step in range(n_new_tokens):
            # 1. Forward through the concept bottleneck
            out = self.forward(input_ids, proto_h_dict=proto_h_dict)
            token_logits = out["out_tokens"]                           # (1, T, vocab)

            # 2. Pick the most confident masked position, take argmax.
            # Confidence = max softmax probability per position.
            masked_positions = (input_ids[0] == mask_id).nonzero(as_tuple=False).squeeze(-1)
            if masked_positions.numel() == 0:
                break

            masked_logits = token_logits[0, masked_positions].clone()  # (n_masked, vocab)
            masked_logits[:, banned_ids] = float("-inf")               # never emit mask / pad
            masked_probs = torch.softmax(masked_logits.float(), dim=-1)
            confidences = masked_probs.max(dim=-1).values             # (n_masked,)
            best = confidences.argmax()
            seq_idx = masked_positions[best].item()
            chosen_token = masked_logits[best].argmax().item()

            # 3. Fill the chosen position
            input_ids[0, seq_idx] = chosen_token
            if verbose:
                decoded = tokenizer.decode([chosen_token])
                print(f"  step {step + 1}: position {seq_idx} → {decoded!r}\n")

                concepts = top_concepts(
                    out["known_concepts"][0, :seq_idx].max(dim=0)[0],
                    topk=topk_concepts,
                )
                print("\n  Chunks' concepts")
                print(concepts.to_string(index=False))

                concepts = top_concepts(
                    out["known_concepts"][0, seq_idx],
                    topk=topk_concepts,
                )
                print("\n  Token's concepts")
                print(concepts.to_string(index=False))

                print("\n  Concept prototype")
                for concept_id in proto_h_dict.keys():
                    concept_proto_name = concept_names[concept_id]
                    concept_chunk_activation = out["known_concepts"][0, :seq_idx].max(dim=0)[0][concept_id]
                    concept_token_activation = out["known_concepts"][0, seq_idx][concept_id]
                    print(f"  Concept {concept_proto_name} chunk: {concept_chunk_activation}")
                    print(f"  Concept {concept_proto_name} token: {concept_token_activation}")

                print("\n\n")

        generated_ids = input_ids[0, prompt_len:].tolist()
        generated_text = tokenizer.decode(generated_ids)

        if verbose:
            print(f"\n{prompt}{generated_text}")

        return generated_text

    def __repr__(self) -> str:
        return (
            f"SteerlingLowLevelModel("
            f"n_known={self.n_known}, "
            f"n_unknown={self.n_unknown}, "
            f"latent_dim={self.latent_size}, "
            f"vocab={self.vocab_size}, "
            f"factorize_unknown={self.concept_cfg['factorize_unknown']}, "
            f"use_epsilon_correction={self.use_epsilon_correction}, "
            f"pretrained={self.pretrained_components}, "
            f"frozen={self.freeze_components}, "
            f"config_source={self.config_source!r})"
        )
