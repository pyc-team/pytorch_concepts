"""
SteerlingLowLevelModelPrototypes: scoring a concept with prototypes
===================================================================

Generate text with ``SteerlingLowLevelModelPrototypes`` and print the top
concepts of each new token. The score of one known concept is computed from the
distance between the hidden state of the token and a few example texts
(prototypes), ordered from the least to the most related to the concept.

Requirements:
    pip install steerling huggingface_hub safetensors

Note:
    First run downloads ~16 GB of model weights (cached by HF Hub).
"""

import logging

from torch_concepts.nn.modules.high.models.steerling.steerling_utils import load_steerling_concept_names

# Reduce HTTP request noise from httpx (used by huggingface_hub)
logging.getLogger("httpx").setLevel(logging.WARNING)

import torch
from steerling import ConceptCatalog
from torch_concepts.nn.modules.high.models.steerling import SteerlingLowLevelModelPrototypes

device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"

# ── 1. Instantiate the low-level model ────────────────────────────
# The modules are built in the dtype given in the Steerling config (bfloat16).
model = SteerlingLowLevelModelPrototypes()

model.to(device=device)
model.eval()
print(model)

prompt = "I suspect the bank rejected my loan request because of my gender"

concept_df = ConceptCatalog.load().to_df()
target_concept = "Gender, Sex, and Patriarchy"
target_concept_id = concept_df.index[concept_df["concept_name"] == target_concept].item()

# ── 2. Prototypes, from the least to the most related to the concept ──
prototypes = {
    target_concept_id: [
        "The train departs platform 4 at 9:15 and makes stops in three towns before reaching the coast.",

        "The committee reviewed the annual budget and approved funding for the new library wing.",

        "Patriarchal structures have historically shaped gender roles and the distribution of power between "
        "men and women, influencing everything from labor division to political representation and reproductive rights."
    ]
}

# ── 3. Full masked diffusion generation ───────────────────────────
n_new_tokens = 20
model.generate(
    prompt,
    n_new_tokens=n_new_tokens,
    prototypes=prototypes,
    verbose=True
)
