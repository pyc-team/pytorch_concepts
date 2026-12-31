"""
Toy Datasets
============

Toy datasets are small synthetic problems with known concepts, generated on
first use and cached in the PyC cache (``~/.cache/pyc``). Each one holds input
features, concept labels (the tasks are stored as concepts too) and a graph
over the concepts.

- ``ToyDataset``: ``xor``, where the task is computed from two concepts;
  ``trigonometry`` and ``dot``, where the task and the concepts depend on the same
  hidden variables, and the concepts alone do not determine the task; and
  ``checkmark``, whose concepts follow a small causal graph.
- ``CompletenessDataset``: a task generated from concepts, some of which can be
  hidden from the model, to study the case in which the concepts are not
  sufficient to predict the task. It is generated in memory and not cached.
"""

# %%
from torch_concepts.data import CompletenessDataset, ToyDataset
from torch_concepts.env import DATA_ROOT

# %%
# Toy datasets
# ------------
for name in ["xor", "trigonometry", "dot", "checkmark"]:
    dataset = ToyDataset(name, n_gen=1000, root=str(DATA_ROOT / name))
    graph = dataset.graph
    edges = [f"{s}->{t}" for s in graph.node_names for t in graph.get_successors(s)]
    print(name)
    print(f"  inputs:   {tuple(dataset.input_data.shape)}")
    print(f"  concepts: {dataset.concept_names}")
    print(f"  graph:    {edges}")

# %%
# Incomplete concepts
# -------------------
# The task is generated from ten concepts, of which only seven are given. The other
# three account for 30% of the variance of the score that determines the task.
# ``bayes_accuracy`` estimates the best accuracy achievable from the given concepts.
dataset = CompletenessDataset(n_gen=1000, n_concepts=10, observed_fraction=0.7, hidden_importance=0.3)
print("completeness")
print(f"  inputs:   {tuple(dataset.input_data.shape)}")
print(f"  concepts: {dataset.concept_names}")
print(f"  hidden:   {tuple(dataset.hidden_concepts.shape)}")
print(f"  best accuracy from the given concepts: {dataset.bayes_accuracy():.2f}")
