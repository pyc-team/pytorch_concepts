"""Tests for CMR rule-memory and concept-embedding predictors."""
import unittest

import torch

from torch_concepts.nn import (
    RuleConceptEmbeddingToConcept,
    RuleMemory,
)


def pack_rule_embeddings(selector, roles):
    """Flatten selector and roles into the standard embedding input."""
    return torch.cat(
        [selector.flatten(start_dim=-2), roles.flatten(start_dim=-4)],
        dim=-1,
    )


class TestRuleMemory(unittest.TestCase):
    def test_initialization(self):
        memory = RuleMemory(
            n_tasks=3,
            n_rules=5,
            n_concepts=10,
            latent_size=64,
            hidden_layers=2,
        )
        self.assertEqual(memory.shape, (3, 5, 10, 3))
        self.assertEqual(memory.memory.weight.shape, (3 * 5, 64))

    def test_forward_shape(self):
        memory = RuleMemory(n_tasks=2, n_rules=4, n_concepts=6)
        roles = memory()
        self.assertEqual(roles.shape, (2, 4, 6, 3))
        self.assertTrue(torch.all((roles >= 0) & (roles <= 1)))
        self.assertTrue(
            torch.allclose(
                roles.sum(dim=-1), torch.ones_like(roles.sum(dim=-1))
            )
        )

    def test_hidden_layers_config(self):
        memory_zero = RuleMemory(
            n_tasks=2, n_rules=3, n_concepts=4, hidden_layers=0
        )
        memory_two = RuleMemory(
            n_tasks=2, n_rules=3, n_concepts=4, hidden_layers=2
        )
        linear_zero = sum(
            isinstance(layer, torch.nn.Linear)
            for layer in memory_zero.decoder.modules()
        )
        linear_two = sum(
            isinstance(layer, torch.nn.Linear)
            for layer in memory_two.decoder.modules()
        )
        self.assertEqual(linear_zero, 1)
        self.assertEqual(linear_two, 3)

    def test_gradient_flow(self):
        n_tasks, n_rules = 2, 3
        memory = RuleMemory(
            n_tasks=n_tasks, n_rules=n_rules, n_concepts=4
        )
        selected_task, selected_rule = 1, 2
        loss = memory()[selected_task, selected_rule, :, 0].sum()
        loss.backward()
        self.assertIsNotNone(memory.memory.weight.grad)
        selected_index = selected_task * n_rules + selected_rule
        embedding_grad = memory.memory.weight.grad
        self.assertGreater(embedding_grad[selected_index].abs().sum().item(), 0)
        other_indices = [
            index
            for index in range(n_tasks * n_rules)
            if index != selected_index
        ]
        self.assertEqual(embedding_grad[other_indices].abs().sum().item(), 0)


class TestRuleConceptEmbeddingToConcept(unittest.TestCase):
    def test_forward_shape(self):
        n_tasks, n_rules, n_concepts = 2, 3, 6
        in_embeddings = n_tasks * n_rules * (1 + 3 * n_concepts)
        predictor = RuleConceptEmbeddingToConcept(
            out_concepts=n_tasks,
            in_concepts=n_concepts,
            in_embeddings=in_embeddings,
            n_rules=n_rules,
        )
        concepts = torch.rand(4, n_concepts)
        selector = torch.softmax(
            torch.randn(4, n_tasks, n_rules), dim=-1
        )
        roles = torch.softmax(
            torch.randn(4, n_tasks, n_rules, n_concepts, 3), dim=-1
        )
        output = predictor(
            concepts=concepts,
            embeddings=pack_rule_embeddings(selector, roles),
        )
        self.assertEqual(output.shape, (4, n_tasks))

    def test_gradient_flow_detaches_concepts(self):
        n_tasks, n_rules, n_concepts = 2, 4, 5
        predictor = RuleConceptEmbeddingToConcept(
            out_concepts=n_tasks,
            in_concepts=n_concepts,
            in_embeddings=n_tasks * n_rules * (1 + 3 * n_concepts),
            n_rules=n_rules,
        )
        concepts = torch.rand(2, n_concepts, requires_grad=True)
        selector_logits = torch.randn(
            2, n_tasks, n_rules, requires_grad=True
        )
        roles_logits = torch.randn(
            2, n_tasks, n_rules, n_concepts, 3, requires_grad=True
        )
        embeddings = pack_rule_embeddings(
            torch.softmax(selector_logits, dim=-1),
            torch.softmax(roles_logits, dim=-1),
        )
        predictor(concepts=concepts, embeddings=embeddings).sum().backward()
        self.assertIsNone(concepts.grad)
        self.assertIsNotNone(selector_logits.grad)
        self.assertIsNotNone(roles_logits.grad)


class TestRuleConceptEmbeddingToConceptReconstruction(unittest.TestCase):
    def test_forward_shape(self):
        n_tasks, n_rules, n_concepts = 2, 3, 6
        predictor = RuleConceptEmbeddingToConcept(
            out_concepts=n_tasks,
            in_concepts=n_concepts,
            in_embeddings=n_tasks * n_rules * (1 + 3 * n_concepts),
            n_rules=n_rules,
            rec_weight=0.5,
        )
        selector = torch.softmax(
            torch.randn(4, n_tasks, n_rules), dim=-1
        )
        roles = torch.softmax(
            torch.randn(4, n_tasks, n_rules, n_concepts, 3), dim=-1
        )
        output = predictor(
            concepts=torch.rand(4, n_concepts),
            embeddings=pack_rule_embeddings(selector, roles),
        )
        self.assertEqual(output.shape, (4, n_tasks))

    def test_rec_weight_changes_output(self):
        n_tasks, n_rules, n_concepts = 2, 2, 4
        kwargs = dict(
            out_concepts=n_tasks,
            in_concepts=n_concepts,
            in_embeddings=n_tasks * n_rules * (1 + 3 * n_concepts),
            n_rules=n_rules,
        )
        low = RuleConceptEmbeddingToConcept(
            **kwargs, rec_weight=0.0
        )
        high = RuleConceptEmbeddingToConcept(
            **kwargs, rec_weight=1.0
        )
        concepts = torch.rand(3, n_concepts)
        selector = torch.softmax(
            torch.randn(3, n_tasks, n_rules), dim=-1
        )
        roles = torch.softmax(
            torch.randn(3, n_tasks, n_rules, n_concepts, 3), dim=-1
        )
        embeddings = pack_rule_embeddings(selector, roles)
        out_low = low(concepts=concepts, embeddings=embeddings)
        out_high = high(concepts=concepts, embeddings=embeddings)
        self.assertFalse(torch.allclose(out_low, out_high))


# ---------------------------------------------------------------------------
# DCR: per-sample role generator and rule executor
# ---------------------------------------------------------------------------
from torch_concepts.nn.modules.low.predictors.rule import (  # noqa: E402
    DeepConceptReasoningLayer,
    RolesFromEmbedding,
)


def test_roles_from_embedding_shape_and_simplex():
    layer = RolesFromEmbedding(n_tasks=2, n_concepts=3, embedding_size=8)
    roles = layer(torch.randn(5, 3, 8))
    assert roles.shape == (5, 2, 3, 3)
    assert torch.allclose(roles.sum(dim=-1), torch.ones(5, 2, 3), atol=1e-5)
    assert ((roles >= 0) & (roles <= 1)).all()


def test_roles_from_embedding_hard_at_eval_is_one_hot():
    layer = RolesFromEmbedding(
        n_tasks=1, n_concepts=4, embedding_size=6, hard_at_eval=True
    )
    layer.eval()
    roles = layer(torch.randn(2, 4, 6))
    # exactly one role active per (task, concept)
    assert torch.equal(roles.sum(dim=-1), torch.ones(2, 1, 4))
    assert set(roles.unique().tolist()) <= {0.0, 1.0}


def test_roles_from_embedding_soft_during_training():
    layer = RolesFromEmbedding(
        n_tasks=1, n_concepts=2, embedding_size=4, hard_at_eval=True
    )
    layer.train()
    roles = layer(torch.randn(3, 2, 4))
    assert set(roles.unique().tolist()) != {0.0, 1.0}  # soft while training


def test_dcr_executor_output_shape_and_range():
    layer = DeepConceptReasoningLayer()
    concepts = torch.rand(5, 3)
    roles = RolesFromEmbedding(n_tasks=2, n_concepts=3, embedding_size=8)(
        torch.randn(5, 3, 8)
    )
    y = layer(concepts, roles)
    assert y.shape == (5, 2)
    assert ((y > 0) & (y < 1)).all()


def test_dcr_executor_detaches_concepts():
    layer = DeepConceptReasoningLayer()
    concepts = torch.rand(4, 2, requires_grad=True)
    roles = RolesFromEmbedding(n_tasks=1, n_concepts=2, embedding_size=4)(
        torch.randn(4, 2, 4)
    )
    layer(concepts, roles).sum().backward()
    assert concepts.grad is None  # concept path is detached in the rule head


def test_dcr_executor_pure_positive_rule_is_identity():
    # roles = all positive -> rule value equals the single concept truth
    layer = DeepConceptReasoningLayer()
    concepts = torch.tensor([[0.2]])
    roles = torch.zeros(1, 1, 1, 3)
    roles[..., 0] = 1.0
    y = layer(concepts, roles)
    assert torch.allclose(y, torch.tensor([[0.2]]), atol=1e-2)


if __name__ == "__main__":
    unittest.main()
