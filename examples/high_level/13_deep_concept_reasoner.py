"""
Deep Concept Reasoner
=====================

A Deep Concept Reasoner (DCR) predicts each task with a fuzzy logic rule it
builds *per sample* from the concept embeddings, instead of a black-box head.
For every task and concept the model decodes the role the concept plays in that
sample's rule (positive literal, negative literal, or irrelevant) and executes
the rule on the concept truth degrees, so every prediction comes with the rule
that made it.

DCR is the predecessor of the Concept-based Memory Reasoner (CMR). Where CMR
reads roles from a global learned rulebook and a selector picks one rule per
sample, DCR generates a single rule per sample directly from the embeddings --
no memory, no selector.

Like CMR, DCR reports ``probs``, not ``logits``: its rule layer computes a
probability by construction, so the concept and task terms use ``BCELoss``. Its
task loss is a plain BCE (no reconstruction switching).

Data: the ASIA network (see ``mid_level/05_learning_a_bayesian_network.py``),
with ``dysp`` as the task and the other variables as concepts.

Reference: Barbiero et al., "Interpretable Neural-Symbolic Concept Reasoning",
ICML 2023. https://arxiv.org/abs/2304.14068
"""

# %%
import torch
from pytorch_lightning import Trainer
from torchmetrics.classification import BinaryAccuracy

from torch_concepts import seed_everything
from torch_concepts.data import BnLearnDataModule
from torch_concepts.env import DATA_ROOT
from torch_concepts.nn import (
    MLP,
    CompositeLoss,
    ConceptLoss,
    ConceptMetrics,
    ConceptSubset,
    DeepConceptReasoner,
)

seed_everything(42)

# %%
# Data
# ----
datamodule = BnLearnDataModule(
    name="asia",
    seed=42,
    batch_size=2048,
    root=str(DATA_ROOT / "asia"),
)
task_names = ["dysp"]

# %%
# Loss
# ----
# Concepts and the task are both scored with BCE on the model's probabilities.
loss = CompositeLoss(
    terms=[
        ConceptSubset(ConceptLoss(binary=torch.nn.BCELoss()), exclude=task_names),
        ConceptSubset(ConceptLoss(binary=torch.nn.BCELoss()), names=task_names),
    ],
    names=["concepts", "tasks"],
)

# %%
# Model and training
# ------------------
# ``hard_at_eval=True`` makes the per-sample roles one-hot in evaluation, so the
# rule for each sample can be read off.
model = DeepConceptReasoner(
    input_size=datamodule.n_features[-1],
    annotations=datamodule.annotations,
    task_names=task_names,
    backbone=MLP(datamodule.n_features[-1], 32, n_layers=2),
    latent_size=32,
    embedding_size=16,
    hidden_layers=1,
    hard_at_eval=True,
    lightning=True,
    loss=loss,
    metrics=ConceptMetrics(
        annotations=datamodule.annotations,
        binary={"accuracy": BinaryAccuracy},
        per_concept=True,
    ),
    optim_class=torch.optim.AdamW,
    optim_kwargs={"lr": 0.01},
)
trainer = Trainer(max_epochs=200, logger=False, enable_checkpointing=False)
trainer.fit(model, datamodule=datamodule)
trainer.test(model, datamodule=datamodule)

# %%
# Reading the rules
# -----------------
# ``rule_roles`` holds, per sample, task and concept, the probabilities of the
# three roles; their argmax is that sample's rule. Unlike CMR there is no global
# rulebook -- each sample gets its own rule -- so we print a few of them.
concepts = model.intermediate_concept_names
x_test = datamodule.dataset.input_data[datamodule.testset.indices].to(model.device)
model.eval()
with torch.no_grad():
    out = model(query=["rule_roles"], input=x_test)
# The query flattens rule_roles to (batch, n_tasks * n_concepts * 3); reshape
# back, then take the single task to get each sample's rule.
roles = out.probs["rule_roles"].tensor.view(-1, len(task_names), len(concepts), 3)
rules = roles[:, 0].argmax(-1)
literal = ["{}", "not {}"]
for i in range(min(5, rules.shape[0])):
    body = " and ".join(
        literal[k].format(n) for n, k in zip(concepts, rules[i].tolist()) if k < 2
    )
    print(f"sample {i}: dysp <- {body or 'True'}")
