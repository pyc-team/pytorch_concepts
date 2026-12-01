"""
Robots and Sudoku: Synthetic Benchmarks with a Known Rule
=========================================================

Robots and Sudoku come from `concept-benchmark
<https://github.com/ustunb/concept-benchmark>`_ (Skirzyński et al., NeurIPS 2026),
where the rule from concepts to the label is known, so the effect of each data
choice on a concept-based model can be measured:

- the paper's datasets download from the Hugging Face Hub by name;
- any other parameters (label rule, concept set, resolution, split, ...) run the
  generator once and are cached by their values;
- noisy, missing or AI-labeled concepts, and the answers of the paper's interveners,
  come as generated concept sources next to the true concepts.

Loading the paper's datasets needs only PyC. Generating data needs
``pip install concept-benchmark`` (on macOS and Linux, install cairo first).
"""

# %%
import torch

from torch_concepts.data import RobotsDataset, SudokuDataModule
from torch_concepts.env import DATA_ROOT

# %%
# The paper's robots with misspecified concepts: ``foot_shape`` is replaced by the six
# foot subtypes seen in training, and the test split holds four unseen ones.
# The paper's automated concept sets and the expert's answers come along.
robots = RobotsDataset(
    name="robots-human-concepts",
    root=f"{DATA_ROOT}/robots",
    ai_concepts=["machine_labeled"],
    intervention_sources=["expert"],
)
print(robots)
print("concepts:", robots.concept_names)
print("sources:", sorted(robots.generated_concepts))

# %%
# The expert is right 80% of the time; the source has the same columns as the
# true concepts, so a batch can pass it to ``GroundTruthIntervention``.
expert = robots.generated_concepts["intervention_expert"].tensor
truth = robots.native_concepts.tensor
print("expert accuracy:", (expert[:, :-1] == truth[:, :-1]).float().mean().item())

# %%
# A generated variant: the sparse labeling rule (a rare class) and 20% concept noise
# in the annotations the model trains on. The true concepts stay available.
noisy = RobotsDataset(
    root=f"{DATA_ROOT}/robots",
    seed=1015,
    generator_kwargs={"label_rule": "sparse"},
    annotations={"concept_noise": {"p": 0.2}},
    concept_source="annotated",
)
flipped = noisy.concepts.tensor[:, :-1] != noisy.native_concepts.tensor[:, :-1]
print("share of flipped concepts:", flipped.float().mean().item())
print("share of Glorps:", noisy.native_concepts.tensor[:, -1].mean().item())

# %%
# Sudoku at 10 px per cell with the paper's split (600/200/200 boards).
sudoku = SudokuDataModule(root=f"{DATA_ROOT}/sudoku", generator_kwargs={"cell_px": 10}, batch_size=64)
sudoku.setup()
batch = next(iter(sudoku.train_dataloader()))
print("board images:", tuple(batch["inputs"]["x"].shape))
print("label is the AND of the 27 concepts:",
      torch.equal(batch["concepts"]["c"][:, :-1].min(dim=1).values, batch["concepts"]["c"][:, -1]))
