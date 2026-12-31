"""
Comprehensive tests for torch_concepts.nn.modules.loss

Tests loss functions for concept-based learning:
- ConceptLoss: Unified loss for concepts with different types
- WeightedConceptLoss: Weighted combination of concept and task losses
- DepthWeightedConceptLoss: Graph-depth-weighted concept losses
"""
import math

import pytest
import unittest
import torch
import torch.distributions as dist
from torch import nn
from torch_concepts.nn.modules.loss import (ConceptLoss, WeightedConceptLoss,
                                            DepthWeightedConceptLoss, L1LogitRegularizer,
                                            MSEReconstructionLoss, ConceptSubset,
                                            KLDivergenceLoss)
from torch_concepts.nn.modules.outputs import InferenceOutput
from torch_concepts.annotations import Annotations
from torch_concepts.tensor import AnnotatedTensor


class TestConceptLoss(unittest.TestCase):
    """Test ConceptLoss for unified concept loss computation."""

    def setUp(self):
        """Set up test fixtures."""
        # Create annotations with mixed concept types (binary and categorical only)
        axis_mixed = Annotations(
            labels=('binary1', 'binary2', 'cat1', 'cat2'),
            cardinalities=[1, 1, 3, 4],
        )
        self.annotations_mixed = axis_mixed
        
        # All binary
        axis_binary = Annotations(
            labels=('b1', 'b2', 'b3'),
            cardinalities=[1, 1, 1],
        )
        self.annotations_binary = axis_binary
        
        # All categorical
        axis_categorical = Annotations(
            labels=('cat1', 'cat2'),
            cardinalities=(3, 5),
        )
        self.annotations_categorical = axis_categorical
        
        # All continuous - not currently tested as continuous concepts are not fully supported
        # self.annotations_continuous = Annotations(
        #     labels=('cont1', 'cont2', 'cont3'),
        #     cardinalities=(1, 1, 1),
        #     metadata={
        #         'cont1': {'type': 'continuous'},
        #         'cont2': {'type': 'continuous'},
        #         'cont3': {'type': 'continuous'},
        #     }
        # )

    def test_binary_only_loss(self):
        """Test ConceptLoss with only binary concepts."""
        loss_fn = ConceptLoss(binary=nn.BCEWithLogitsLoss())

        # Binary concepts: endogenous shape (batch, 3)
        endogenous = torch.randn(16, 3)
        targets = torch.randint(0, 2, (16, 3)).float()

        target = AnnotatedTensor(targets, self.annotations_binary.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations_binary, axis=-1)),
            target,
        )

        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)

    def test_categorical_only_loss(self):
        """Test ConceptLoss with only categorical concepts."""
        loss_fn = ConceptLoss(categorical=nn.CrossEntropyLoss())

        # Categorical: cat1 (3 classes) + cat2 (5 classes) = 8 endogenous total
        endogenous = torch.randn(16, 8)
        targets = torch.cat([
            torch.randint(0, 3, (16, 1)),
            torch.randint(0, 5, (16, 1))
        ], dim=1)

        target = AnnotatedTensor(targets, self.annotations_categorical.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations_categorical, axis=-1)),
            target,
        )

        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)

    # Continuous concepts are not fully supported yet - skipping test
    # def test_continuous_only_loss(self):
    #     """Test ConceptLoss with only continuous concepts."""
    #     pass

    def test_mixed_concepts_loss(self):
        """Test ConceptLoss with mixed concept types (binary and categorical only)."""
        loss_fn = ConceptLoss(
            binary=nn.BCEWithLogitsLoss(),
            categorical=nn.CrossEntropyLoss()
        )

        # Mixed: 2 binary + (3 + 4) categorical = 9 endogenous
        endogenous = torch.randn(16, 9)
        targets = torch.cat([
            torch.randint(0, 2, (16, 2)).float(),  # binary
            torch.randint(0, 3, (16, 1)),  # cat1
            torch.randint(0, 4, (16, 1)),  # cat2
        ], dim=1)

        target = AnnotatedTensor(targets, self.annotations_mixed.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations_mixed, axis=-1)),
            target,
        )

        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)

    def test_gradient_flow(self):
        """Test that gradients flow properly through ConceptLoss."""
        loss_fn = ConceptLoss(binary=nn.BCEWithLogitsLoss())

        endogenous = torch.randn(8, 3, requires_grad=True)
        targets = torch.randint(0, 2, (8, 3)).float()

        target = AnnotatedTensor(targets, self.annotations_binary.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations_binary, axis=-1)),
            target,
        )
        loss.backward()

        self.assertIsNotNone(endogenous.grad)
        self.assertTrue(torch.any(endogenous.grad != 0))

    def test_scale_is_that_of_the_scored_concepts(self):
        """``scale`` holds only the concepts that have a target."""
        ann = Annotations(labels=['x', 'v'], cardinalities=[1, 1], types=['continuous'] * 2)
        loc, scale = AnnotatedTensor(torch.randn(6, 2), ann), AnnotatedTensor(torch.rand(6, 2) + 1, ann)
        received = {}

        class Spy(nn.Module):
            def forward(self, input, target, scale):
                received['scale'] = scale
                return input.sum()

        ConceptLoss(continuous=Spy())(InferenceOutput(loc=loc, scale=scale), loc['v'])
        self.assertTrue(torch.equal(received['scale'], scale['v'].tensor))

    # ------------------------------------------------------------------
    # __repr__
    # ------------------------------------------------------------------
    def test_repr_binary_only(self):
        """repr shows binary loss type."""
        loss = ConceptLoss(binary=nn.BCEWithLogitsLoss())
        r = repr(loss)
        self.assertIn('ConceptLoss', r)
        self.assertIn('binary=BCEWithLogitsLoss', r)

    def test_repr_mixed(self):
        """repr shows all configured loss types."""
        loss = ConceptLoss(
            binary=nn.BCEWithLogitsLoss(),
            categorical=nn.CrossEntropyLoss(),
        )
        r = repr(loss)
        self.assertIn('binary=BCEWithLogitsLoss', r)
        self.assertIn('categorical=CrossEntropyLoss', r)

    # ------------------------------------------------------------------
    # Continuous concepts (guarded by check_collection)
    # ------------------------------------------------------------------
    def test_continuous_supported(self):
        """Continuous concepts are supported through the continuous loss term."""
        axis = Annotations(
            labels=('cont1',),
            cardinalities=[1],
            types=['continuous'],
        )
        loss_fn = ConceptLoss(continuous=nn.MSELoss())
        out = InferenceOutput()
        out.loc = AnnotatedTensor(torch.randn(4, 1), axis, axis=-1)
        target = AnnotatedTensor(torch.randn(4, 1), axis.to_concept_space(), axis=-1)
        loss = loss_fn(out, target)
        self.assertEqual(loss.ndim, 0)


class TestWeightedConceptLoss(unittest.TestCase):
    """Test WeightedConceptLoss for weighted concept and task losses."""

    def setUp(self):
        """Set up test fixtures."""
        # Create annotations with concepts and tasks
        self.annotations = Annotations(
            labels=('concept1', 'concept2', 'concept3', 'task1', 'task2'),
            cardinalities=(1, 1, 1, 1, 1),
        )
        self.annotations = self.annotations
        
        self.task_names = ['task1', 'task2']
        
        # Mixed types (binary and categorical only - continuous not supported yet)
        self.annotations_mixed = Annotations(
            labels=('c1', 'c2', 'c3', 't1', 't2'),
            cardinalities=(1, 3, 1, 1, 4),
        )
        self.annotations_mixed = self.annotations_mixed
        
        self.task_names_mixed = ['t1', 't2']

    def test_basic_forward(self):
        """Test basic forward pass with balanced weighting."""
        loss_fn = WeightedConceptLoss(
            concept_weight=0.5,
            task_weight=0.5,
            task_names=self.task_names,
            binary=nn.BCEWithLogitsLoss()
        )

        # 5 binary concepts total (3 concepts + 2 tasks)
        endogenous = torch.randn(16, 5)
        targets = torch.randint(0, 2, (16, 5)).float()

        target = AnnotatedTensor(targets, self.annotations.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations, axis=-1)),
            target,
        )

        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)

    def test_concept_only_weight(self):
        """Test with concept_weight=1.0, task_weight=0.0 (only concept loss)."""
        loss_fn = WeightedConceptLoss(
            concept_weight=1.0,
            task_weight=0.0,
            task_names=self.task_names,
            binary=nn.BCEWithLogitsLoss()
        )

        endogenous = torch.randn(10, 5)
        targets = torch.randint(0, 2, (10, 5)).float()

        target = AnnotatedTensor(targets, self.annotations.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations, axis=-1)),
            target,
        )
        self.assertTrue(loss >= 0)

    def test_task_only_weight(self):
        """Test with concept_weight=0.0, task_weight=1.0 (only task loss)."""
        loss_fn = WeightedConceptLoss(
            concept_weight=0.0,
            task_weight=1.0,
            task_names=self.task_names,
            binary=nn.BCEWithLogitsLoss()
        )

        endogenous = torch.randn(10, 5)
        targets = torch.randint(0, 2, (10, 5)).float()

        target = AnnotatedTensor(targets, self.annotations.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations, axis=-1)),
            target,
        )
        self.assertTrue(loss >= 0)

    def test_different_weights(self):
        """Test that different weights produce different losses."""
        torch.manual_seed(42)
        endogenous = torch.randn(20, 5)
        targets = torch.randint(0, 2, (20, 5)).float()
        out = InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations, axis=-1))
        target = AnnotatedTensor(targets, self.annotations.to_concept_space(), axis=-1)

        loss_fn_high_concept = WeightedConceptLoss(
            concept_weight=0.9,
            task_weight=0.1,
            task_names=self.task_names,
            binary=nn.BCEWithLogitsLoss()
        )

        loss_fn_high_task = WeightedConceptLoss(
            concept_weight=0.1,
            task_weight=0.9,
            task_names=self.task_names,
            binary=nn.BCEWithLogitsLoss()
        )

        loss_high_concept = loss_fn_high_concept(out, target)
        loss_high_task = loss_fn_high_task(out, target)

        # Losses should be different
        self.assertNotAlmostEqual(loss_high_concept.item(), loss_high_task.item(), places=3)

    def test_mixed_concept_types(self):
        """Test with mixed concept types (binary and categorical)."""
        loss_fn = WeightedConceptLoss(
            concept_weight=0.6,
            task_weight=0.4,
            task_names=self.task_names_mixed,
            binary=nn.BCEWithLogitsLoss(),
            categorical=nn.CrossEntropyLoss()
        )

        # c1 (1) + c2 (3) + c3 (1) + t1 (1) + t2 (4) = 10 endogenous
        endogenous = torch.randn(16, 10)
        targets = torch.cat([
            torch.randint(0, 2, (16, 1)).float(),  # c1 binary
            torch.randint(0, 3, (16, 1)),  # c2 categorical
            torch.randint(0, 2, (16, 1)).float(),  # c3 binary
            torch.randint(0, 2, (16, 1)).float(),  # t1 binary
            torch.randint(0, 4, (16, 1)),  # t2 categorical
        ], dim=1)

        target = AnnotatedTensor(targets, self.annotations_mixed.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations_mixed, axis=-1)),
            target,
        )

        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)

    def test_gradient_flow(self):
        """Test that gradients flow properly through WeightedConceptLoss."""
        loss_fn = WeightedConceptLoss(
            concept_weight=0.5,
            task_weight=0.5,
            task_names=self.task_names,
            binary=nn.BCEWithLogitsLoss()
        )

        endogenous = torch.randn(8, 5, requires_grad=True)
        targets = torch.randint(0, 2, (8, 5)).float()

        target = AnnotatedTensor(targets, self.annotations.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations, axis=-1)),
            target,
        )
        loss.backward()

        self.assertIsNotNone(endogenous.grad)
        self.assertTrue(torch.any(endogenous.grad != 0))

    # ------------------------------------------------------------------
    # __repr__
    # ------------------------------------------------------------------
    def test_repr(self):
        """repr includes class name and fn_collection."""
        loss_fn = WeightedConceptLoss(
            concept_weight=0.5,
            task_weight=0.5,
            task_names=self.task_names,
            binary=nn.BCEWithLogitsLoss()
        )
        r = repr(loss_fn)
        self.assertIn('WeightedConceptLoss', r)
        self.assertIn('concepts', r)
        self.assertIn('tasks', r)

    def test_weight_range(self):
        """Test various weight values in valid range [0, 1]."""
        endogenous = torch.randn(10, 5)
        targets = torch.randint(0, 2, (10, 5)).float()
        out = InferenceOutput(logits=AnnotatedTensor(endogenous, self.annotations, axis=-1))
        target = AnnotatedTensor(targets, self.annotations.to_concept_space(), axis=-1)

        for concept_weight in [0.0, 0.25, 0.5, 0.75, 1.0]:
            task_weight = 1.0 - concept_weight
            loss_fn = WeightedConceptLoss(
                concept_weight=concept_weight,
                task_weight=task_weight,
                task_names=self.task_names,
                binary=nn.BCEWithLogitsLoss()
            )

            loss = loss_fn(out, target)
            self.assertTrue(loss >= 0, f"Loss should be non-negative for concept_weight={concept_weight}")


# ======================================================================
# DepthWeightedConceptLoss tests
# ======================================================================

from torch_concepts import ConceptGraph


class TestDepthWeightedConceptLoss(unittest.TestCase):
    """Test DepthWeightedConceptLoss for graph-depth-based weighting."""

    def setUp(self):
        """Set up test fixtures.

        Graph:  A -> B -> C   (depths: A=0, B=1, C=2)
        All binary concepts.
        """
        from torch.distributions import Bernoulli

        self.axis = Annotations(
            labels=['A', 'B', 'C'],
            cardinalities=[1, 1, 1],
        )
        self.annotations = self.axis

        adj = torch.tensor([
            [0., 1., 0.],
            [0., 0., 1.],
            [0., 0., 0.],
        ])
        self.graph = ConceptGraph(adj, node_names=['A', 'B', 'C'])

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def test_basic_construction(self):
        """DepthWeightedConceptLoss initialises without error."""
        loss_fn = DepthWeightedConceptLoss(
            self.graph,
            source_weight=1.0, depth_decay=0.5,
            binary=nn.BCEWithLogitsLoss()
        )
        self.assertIsInstance(loss_fn, nn.Module)

    def test_depth_levels_detected(self):
        """Three distinct depth levels are detected for A->B->C."""
        loss_fn = DepthWeightedConceptLoss(
            self.graph,
            source_weight=1.0, depth_decay=0.5,
            binary=nn.BCEWithLogitsLoss()
        )
        self.assertEqual(loss_fn.depths, [0, 1, 2])

    def test_depth_weights(self):
        """Weights follow source_weight * depth_decay ** d."""
        loss_fn = DepthWeightedConceptLoss(
            self.graph,
            source_weight=2.0, depth_decay=0.5,
            binary=nn.BCEWithLogitsLoss()
        )
        expected = [2.0, 1.0, 0.5]  # 2*0.5^0, 2*0.5^1, 2*0.5^2
        for actual, exp in zip(loss_fn.weights, expected):
            self.assertAlmostEqual(actual, exp)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def test_forward_returns_scalar(self):
        """Forward returns a scalar loss."""
        loss_fn = DepthWeightedConceptLoss(
            self.graph,
            binary=nn.BCEWithLogitsLoss()
        )
        preds = torch.randn(8, 3)
        targets = torch.randint(0, 2, (8, 3)).float()
        target = AnnotatedTensor(targets, self.annotations.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(preds, self.annotations, axis=-1)),
            target,
        )

        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)

    def test_forward_weighting_effect(self):
        """Higher source_weight produces proportionally larger loss."""
        preds = torch.randn(8, 3)
        targets = torch.randint(0, 2, (8, 3)).float()
        out = InferenceOutput(logits=AnnotatedTensor(preds, self.annotations, axis=-1))
        target = AnnotatedTensor(targets, self.annotations.to_concept_space(), axis=-1)

        loss_fn_1 = DepthWeightedConceptLoss(
            self.graph,
            source_weight=1.0, depth_decay=1.0,
            binary=nn.BCEWithLogitsLoss()
        )
        loss_fn_2 = DepthWeightedConceptLoss(
            self.graph,
            source_weight=2.0, depth_decay=1.0,
            binary=nn.BCEWithLogitsLoss()
        )
        loss1 = loss_fn_1(out, target)
        loss2 = loss_fn_2(out, target)
        self.assertTrue(torch.allclose(loss2, 2.0 * loss1, atol=1e-5))

    def test_depth_decay_down_weights_deeper(self):
        """With decay < 1 the root concept contributes more than deeper ones."""
        # Use fixed predictions so we can reason about relative magnitudes
        torch.manual_seed(0)
        preds = torch.randn(16, 3)
        targets = torch.randint(0, 2, (16, 3)).float()

        loss_fn = DepthWeightedConceptLoss(
            self.graph,
            source_weight=1.0, depth_decay=0.01,  # heavily down-weight deeper
            binary=nn.BCEWithLogitsLoss()
        )
        target = AnnotatedTensor(targets, self.annotations.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(preds, self.annotations, axis=-1)),
            target,
        )

        # Compare with loss coming only from root (depth 0)
        root_ann = self.axis.subset(['A'])
        root_loss_fn = ConceptLoss(binary=nn.BCEWithLogitsLoss())
        target = AnnotatedTensor(targets[:, 0:1], root_ann.to_concept_space(), axis=-1)
        root_loss = root_loss_fn(
            InferenceOutput(logits=AnnotatedTensor(preds[:, 0:1], root_ann, axis=-1)),
            target,
        )
        # Loss should be dominated by root; difference from root should be small
        relative_diff = (loss - root_loss).abs() / root_loss
        self.assertTrue(relative_diff < 0.05)

    # ------------------------------------------------------------------
    # Gradient flow
    # ------------------------------------------------------------------
    def test_gradient_flow(self):
        """Gradients flow through every depth level."""
        loss_fn = DepthWeightedConceptLoss(
            self.graph,
            binary=nn.BCEWithLogitsLoss()
        )
        preds = torch.randn(8, 3, requires_grad=True)
        targets = torch.randint(0, 2, (8, 3)).float()

        target = AnnotatedTensor(targets, self.annotations.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(preds, self.annotations, axis=-1)),
            target,
        )
        loss.backward()

        self.assertIsNotNone(preds.grad)
        # All three columns should receive gradients (one per depth)
        for col in range(3):
            self.assertTrue(torch.any(preds.grad[:, col] != 0),
                            f"No gradient for column {col}")

    # ------------------------------------------------------------------
    # Mixed concept types
    # ------------------------------------------------------------------
    def test_mixed_binary_categorical(self):
        """Works with a mix of binary and categorical concepts."""
        from torch.distributions import Bernoulli, OneHotCategorical

        axis = Annotations(
            labels=['A', 'B', 'C'],
            cardinalities=[1, 3, 1],
        )
        ann = axis
        adj = torch.tensor([
            [0., 1., 0.],
            [0., 0., 1.],
            [0., 0., 0.],
        ])
        graph = ConceptGraph(adj, node_names=['A', 'B', 'C'])

        loss_fn = DepthWeightedConceptLoss(
            graph,
            binary=nn.BCEWithLogitsLoss(),
            categorical=nn.CrossEntropyLoss()
        )
        # logit dim = 1 + 3 + 1 = 5
        preds = torch.randn(8, 5)
        targets = torch.cat([
            torch.randint(0, 2, (8, 1)).float(),
            torch.randint(0, 3, (8, 1)).float(),
            torch.randint(0, 2, (8, 1)).float(),
        ], dim=1)
        target = AnnotatedTensor(targets, ann.to_concept_space(), axis=-1)
        loss = loss_fn(InferenceOutput(logits=AnnotatedTensor(preds, ann, axis=-1)), target)
        self.assertEqual(loss.shape, ())

    # ------------------------------------------------------------------
    # Multiple roots / diamond graph
    # ------------------------------------------------------------------
    def test_diamond_graph(self):
        """Diamond graph: two roots converge at a single leaf.

        Graph:  A -->  C
                B -->  C
        Depths: A=0, B=0, C=1
        """
        from torch.distributions import Bernoulli

        axis = Annotations(
            labels=['A', 'B', 'C'],
            cardinalities=[1, 1, 1],
        )
        ann = axis
        adj = torch.tensor([
            [0., 0., 1.],
            [0., 0., 1.],
            [0., 0., 0.],
        ])
        graph = ConceptGraph(adj, node_names=['A', 'B', 'C'])

        loss_fn = DepthWeightedConceptLoss(
            graph,
            source_weight=1.0, depth_decay=0.5,
            binary=nn.BCEWithLogitsLoss()
        )
        # Two depth levels: 0 and 1
        self.assertEqual(loss_fn.depths, [0, 1])
        self.assertAlmostEqual(loss_fn.weights[0], 1.0)
        self.assertAlmostEqual(loss_fn.weights[1], 0.5)

        preds = torch.randn(8, 3)
        targets = torch.randint(0, 2, (8, 3)).float()
        target = AnnotatedTensor(targets, ann.to_concept_space(), axis=-1)
        loss = loss_fn(InferenceOutput(logits=AnnotatedTensor(preds, ann, axis=-1)), target)
        self.assertEqual(loss.shape, ())

    # ------------------------------------------------------------------
    # Concept not in graph defaults to depth 0
    # ------------------------------------------------------------------
    def test_concept_not_in_graph_defaults_depth_zero(self):
        """Concepts absent from the graph are treated as depth 0."""
        from torch.distributions import Bernoulli

        # Graph only contains A and B
        adj_small = torch.tensor([
            [0., 1.],
            [0., 0.],
        ])
        graph_small = ConceptGraph(adj_small, node_names=['A', 'B'])

        loss_fn = DepthWeightedConceptLoss(
            graph_small,
            source_weight=1.0, depth_decay=0.5,
            binary=nn.BCEWithLogitsLoss()
        )
        # C not in graph → depth 0; A depth 0; B depth 1
        # So depth 0 has [A, C], depth 1 has [B]
        self.assertEqual(loss_fn.depths, [0, 1])

    # ------------------------------------------------------------------
    # repr
    # ------------------------------------------------------------------
    def test_repr(self):
        """repr includes class name and depth/weight information."""
        loss_fn = DepthWeightedConceptLoss(
            self.graph,
            source_weight=1.0, depth_decay=0.5,
            binary=nn.BCEWithLogitsLoss()
        )
        r = repr(loss_fn)
        self.assertIn('DepthWeightedConceptLoss', r)
        self.assertIn('depth_0', r)
        self.assertIn('depth_1', r)
        self.assertIn('depth_2', r)

    # ------------------------------------------------------------------
    # Sub-modules visible
    # ------------------------------------------------------------------
    def test_submodules_visible(self):
        """Sub-ConceptLoss modules are visible as named_modules."""
        loss_fn = DepthWeightedConceptLoss(
            self.graph,
            binary=nn.BCEWithLogitsLoss()
        )
        names = [name for name, _ in loss_fn.named_modules()]
        self.assertTrue(any('terms.0' in n for n in names))
        self.assertTrue(any('terms.1' in n for n in names))
        self.assertTrue(any('terms.2' in n for n in names))
        self.assertEqual(loss_fn.term_names, ['depth_0', 'depth_1', 'depth_2'])

    def test_graph_nodes_that_are_not_concepts_are_refused(self):
        """Graph nodes named differently from the concepts would leave every
        deeper level empty, all scored silently at depth 0."""
        graph_xy = ConceptGraph(torch.tensor([[0., 1.], [0., 0.]]), node_names=['X', 'Y'])
        ann = Annotations(labels=['A', 'B'], cardinalities=[1, 1])
        loss_fn = DepthWeightedConceptLoss(graph_xy, binary=nn.BCEWithLogitsLoss())
        target = AnnotatedTensor(torch.randint(0, 2, (4, 2)).float(), ann.to_concept_space(), axis=-1)
        with self.assertRaisesRegex(AssertionError, "not concepts of the target"):
            loss_fn(InferenceOutput(logits=AnnotatedTensor(torch.randn(4, 2), ann, axis=-1)), target)


class TestConceptSubsetNames(unittest.TestCase):
    """A name that is not a target concept must fail, not empty the group."""

    def setUp(self):
        ann = Annotations(labels=['a', 'b', 'task'], cardinalities=[1, 1, 1])
        self.out = InferenceOutput(logits=AnnotatedTensor(torch.randn(8, 3), ann, axis=-1))
        self.target = AnnotatedTensor(torch.randint(0, 2, (8, 3)).float(),
                                      ann.to_concept_space(), axis=-1)
        self.bce = dict(binary=nn.BCEWithLogitsLoss())

    def test_unknown_name(self):
        with self.assertRaisesRegex(AssertionError, "Task"):
            ConceptSubset(ConceptLoss(**self.bce), names=['Task'])(self.out, self.target)

    def test_unknown_exclude(self):
        with self.assertRaisesRegex(AssertionError, "Task"):
            ConceptSubset(ConceptLoss(**self.bce), exclude=['Task'])(self.out, self.target)

    def test_task_names_typo_in_weighted_loss(self):
        loss_fn = WeightedConceptLoss(concept_weight=1., task_weight=10.,
                                      task_names=['Task'], **self.bce)
        with self.assertRaisesRegex(AssertionError, "Task"):
            loss_fn(self.out, self.target)

    def test_other_target_entries_reach_the_wrapped_loss(self):
        """Only the concepts are narrowed: e.g. per-sample weights still arrive."""
        seen = {}

        class _Recorder(ConceptLoss):
            def forward(self, input, target, model=None):
                seen.update(target)
                return super().forward(input, target, model)

        weights = torch.rand(8)
        ConceptSubset(_Recorder(**self.bce), names=['a'])(self.out, {'c': self.target, 'w': weights})
        self.assertIs(seen['w'], weights)
        self.assertEqual(list(seen['c'].annotations.labels), ['a'])


# ======================================================================
# L1LogitRegularizer tests
# ======================================================================
from torch_concepts.nn.modules.loss import L1LogitRegularizer


class TestL1LogitRegularizer(unittest.TestCase):
    """Test L1LogitRegularizer."""

    def test_default_scale(self):
        """Default scale=1.0 returns mean absolute value."""
        reg = L1LogitRegularizer()
        self.assertEqual(reg.scale, 1.0)
        x = torch.tensor([1.0, -2.0, 3.0, -4.0])
        expected = x.abs().mean()
        self.assertTrue(torch.allclose(reg(x), expected))

    def test_custom_scale(self):
        """Custom scale multiplies the L1 mean."""
        reg = L1LogitRegularizer(scale=0.5)
        x = torch.tensor([2.0, -4.0])
        expected = 0.5 * x.abs().mean()
        self.assertTrue(torch.allclose(reg(x), expected))

    def test_zero_input(self):
        """Zero logits produce zero loss."""
        reg = L1LogitRegularizer(scale=2.0)
        x = torch.zeros(5)
        self.assertEqual(reg(x).item(), 0.0)

    def test_gradient_flow(self):
        """Gradients flow through the regularizer."""
        reg = L1LogitRegularizer()
        x = torch.randn(8, requires_grad=True)
        loss = reg(x)
        loss.backward()
        self.assertIsNotNone(x.grad)


# ======================================================================
# ConceptLoss composite per-type tests
# ======================================================================

class TestConceptLossComposite(unittest.TestCase):
    """Test ConceptLoss with list-based per-type loss composition."""

    def setUp(self):
        """Set up test fixtures."""
        axis_binary = Annotations(
            labels=('b1', 'b2', 'b3'),
            cardinalities=[1, 1, 1],
        )
        self.annotations_binary = axis_binary

        axis_mixed = Annotations(
            labels=('binary1', 'binary2', 'cat1', 'cat2'),
            cardinalities=[1, 1, 3, 4],
        )
        self.annotations_mixed = axis_mixed

    # ------------------------------------------------------------------
    # List construction
    # ------------------------------------------------------------------
    def test_binary_list_single_term(self):
        """A single-element list behaves like a single module."""
        loss_single = ConceptLoss(binary=nn.BCEWithLogitsLoss())
        loss_list = ConceptLoss(binary=[nn.BCEWithLogitsLoss()])

        preds = torch.randn(8, 3)
        targets = torch.randint(0, 2, (8, 3)).float()
        out = InferenceOutput(logits=AnnotatedTensor(preds, self.annotations_binary, axis=-1))
        target = AnnotatedTensor(targets, self.annotations_binary.to_concept_space(), axis=-1)

        l1 = loss_single(out, target)
        l2 = loss_list(out, target)
        self.assertTrue(torch.allclose(l1, l2))

    def test_binary_list_with_regularizer(self):
        """Binary list with BCE + L1 regularizer produces expected loss."""
        bce = nn.BCEWithLogitsLoss()
        reg = L1LogitRegularizer(scale=0.01)

        loss_fn = ConceptLoss(
            binary=[bce, reg],
            binary_weights=[1.0, 0.5],
        )

        preds = torch.randn(8, 3)
        targets = torch.randint(0, 2, (8, 3)).float()

        # Compute expected
        expected = 1.0 * bce(preds, targets) + 0.5 * reg(preds)
        target = AnnotatedTensor(targets, self.annotations_binary.to_concept_space(), axis=-1)
        actual = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(preds, self.annotations_binary, axis=-1)),
            target,
        )
        self.assertTrue(torch.allclose(expected, actual))

    def test_binary_list_default_weights(self):
        """Omitting weights defaults to [1.0, 1.0, ...]."""
        bce = nn.BCEWithLogitsLoss()
        reg = L1LogitRegularizer(scale=0.01)

        loss_fn = ConceptLoss(
            binary=[bce, reg],
        )

        preds = torch.randn(8, 3)
        targets = torch.randint(0, 2, (8, 3)).float()

        expected = bce(preds, targets) + reg(preds)
        target = AnnotatedTensor(targets, self.annotations_binary.to_concept_space(), axis=-1)
        actual = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(preds, self.annotations_binary, axis=-1)),
            target,
        )
        self.assertTrue(torch.allclose(expected, actual))

    def test_weight_count_mismatch_raises(self):
        """Mismatched weight/term count should raise ValueError."""
        with self.assertRaises(ValueError):
            ConceptLoss(
                binary=[nn.BCEWithLogitsLoss()],
                binary_weights=[1.0, 0.5],
            )

    def test_mixed_composite_binary_only(self):
        """Composite on binary with single categorical in mixed annotations."""
        loss_fn = ConceptLoss(
            binary=[nn.BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.01)],
            binary_weights=[1.0, 0.5],
            categorical=nn.CrossEntropyLoss(),
        )

        # 2 binary + (3 + 4) categorical = 9 logits
        preds = torch.randn(16, 9)
        targets = torch.cat([
            torch.randint(0, 2, (16, 2)).float(),
            torch.randint(0, 3, (16, 1)),
            torch.randint(0, 4, (16, 1)),
        ], dim=1)

        target = AnnotatedTensor(targets, self.annotations_mixed.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(preds, self.annotations_mixed, axis=-1)),
            target,
        )
        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)

    # ------------------------------------------------------------------
    # Gradient flow
    # ------------------------------------------------------------------
    def test_gradient_flow_composite(self):
        """Gradients flow through all terms in a composite list."""
        loss_fn = ConceptLoss(
            binary=[nn.BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.01)],
            binary_weights=[1.0, 0.5],
        )

        preds = torch.randn(8, 3, requires_grad=True)
        targets = torch.randint(0, 2, (8, 3)).float()

        target = AnnotatedTensor(targets, self.annotations_binary.to_concept_space(), axis=-1)
        loss = loss_fn(
            InferenceOutput(logits=AnnotatedTensor(preds, self.annotations_binary, axis=-1)),
            target,
        )
        loss.backward()

        self.assertIsNotNone(preds.grad)
        self.assertTrue(torch.any(preds.grad != 0))

    # ------------------------------------------------------------------
    # Module registration
    # ------------------------------------------------------------------
    def test_modules_registered(self):
        """Loss terms in lists are visible as sub-modules."""
        loss_fn = ConceptLoss(
            binary=[nn.BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.01)],
        )
        module_names = [name for name, _ in loss_fn.named_modules()]
        self.assertTrue(any('_binary_terms' in n for n in module_names))

    # ------------------------------------------------------------------
    # repr
    # ------------------------------------------------------------------
    def test_repr_single(self):
        """Single module repr shows type=ClassName."""
        loss = ConceptLoss(binary=nn.BCEWithLogitsLoss())
        r = repr(loss)
        self.assertIn('binary=BCEWithLogitsLoss', r)

    def test_repr_composite(self):
        """Composite repr shows weighted list."""
        loss = ConceptLoss(
            binary=[nn.BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.01)],
            binary_weights=[1.0, 0.5],
        )
        r = repr(loss)
        self.assertIn('binary=', r)
        self.assertIn('BCEWithLogitsLoss', r)
        self.assertIn('L1LogitRegularizer', r)
        self.assertIn('0.5', r)


# ======================================================================
# Helper function tests
# ======================================================================

from torch_concepts.nn.modules.loss import _get_forward_signature, _normalize_loss_terms


class TestGetForwardSignature(unittest.TestCase):
    """Test _get_forward_signature introspection helper."""

    def test_standard_loss(self):
        sig, has_var_kw = _get_forward_signature(nn.BCEWithLogitsLoss())
        self.assertIn('input', sig)
        self.assertIn('target', sig)
        self.assertFalse(has_var_kw)

    def test_input_only(self):
        sig, has_var_kw = _get_forward_signature(L1LogitRegularizer())
        self.assertIn('input', sig)
        self.assertNotIn('target', sig)
        self.assertFalse(has_var_kw)

    def test_var_kwargs_detected(self):
        class _VarKwModule(nn.Module):
            def forward(self, **kwargs):
                return kwargs['input'].sum()
        sig, has_var_kw = _get_forward_signature(_VarKwModule())
        self.assertTrue(has_var_kw)

    def test_extra_param(self):
        class _ExtraModule(nn.Module):
            def forward(self, input, target, embeddings):
                return input.sum()
        sig, has_var_kw = _get_forward_signature(_ExtraModule())
        self.assertEqual(sig, {'input', 'target', 'embeddings'})
        self.assertFalse(has_var_kw)


class TestNormalizeLossTerms(unittest.TestCase):
    """Test _normalize_loss_terms helper."""

    def test_none_passthrough(self):
        terms, weights = _normalize_loss_terms(None, None)
        self.assertIsNone(terms)
        self.assertIsNone(weights)

    def test_single_module_wraps_to_list(self):
        m = nn.MSELoss()
        terms, weights = _normalize_loss_terms(m, None)
        self.assertEqual(len(terms), 1)
        self.assertIs(terms[0], m)
        self.assertEqual(weights, [1.0])

    def test_list_passthrough(self):
        m1, m2 = nn.MSELoss(), nn.L1Loss()
        terms, weights = _normalize_loss_terms([m1, m2], [0.8, 0.2])
        self.assertEqual(len(terms), 2)
        self.assertEqual(weights, [0.8, 0.2])

    def test_tuple_passthrough(self):
        terms, weights = _normalize_loss_terms((nn.MSELoss(),), None)
        self.assertEqual(len(terms), 1)
        self.assertEqual(weights, [1.0])

    def test_weight_count_mismatch(self):
        with self.assertRaises(ValueError):
            _normalize_loss_terms([nn.MSELoss()], [1.0, 2.0])

    def test_invalid_type_raises(self):
        with self.assertRaises(TypeError):
            _normalize_loss_terms("not_a_module", None)


# ======================================================================
# Term dispatch and call forms
# ======================================================================

class _VarKwargsLoss(nn.Module):
    """Dummy loss with **kwargs — receives everything."""
    def forward(self, **kwargs):
        return kwargs['input'].abs().mean()


class TestConceptLossCallForms(unittest.TestCase):
    """What terms receive, and the forms ``ConceptLoss`` can be called with."""

    def setUp(self):
        self.ann = Annotations(labels=('b1', 'b2'), cardinalities=[1, 1])
        self.preds = AnnotatedTensor(torch.randn(4, 2), self.ann, axis=-1)
        self.target = AnnotatedTensor(torch.randint(0, 2, (4, 2)).float(),
                                      self.ann.to_concept_space(), axis=-1)

    def test_terms_receive_plain_tensors(self):
        """Annotations are stripped before dispatch: they have already aligned
        predictions to the target, and every torch.* call inside a term would
        otherwise re-enter AnnotatedTensor.__torch_function__."""
        seen = {}

        class _Recorder(nn.Module):
            def forward(self, input, target):
                seen['input'] = type(input)
                seen['target'] = type(target)
                return input.sum() * 0.0

        ConceptLoss(binary=_Recorder())(InferenceOutput(logits=self.preds), self.target)
        self.assertIs(seen['input'], torch.Tensor)
        self.assertIs(seen['target'], torch.Tensor)

    def test_var_kwargs_term_receives_everything(self):
        loss = ConceptLoss(binary=_VarKwargsLoss())(InferenceOutput(logits=self.preds), self.target)
        self.assertEqual(loss.shape, ())

    def test_dict_target_reads_the_concepts_under_c(self):
        loss_fn = ConceptLoss(binary=nn.BCEWithLogitsLoss())
        out = InferenceOutput(logits=self.preds)
        self.assertTrue(torch.equal(
            loss_fn(out, {'c': self.target, 'x': torch.randn(4, 3)}),
            loss_fn(out, self.target),
        ))

    def test_two_annotated_tensors(self):
        """A bare prediction tensor scores like an output reporting it as logits."""
        loss_fn = ConceptLoss(binary=nn.BCEWithLogitsLoss())
        self.assertTrue(torch.equal(
            loss_fn(self.preds, self.target),
            loss_fn(InferenceOutput(logits=self.preds), {'c': self.target}),
        ))


# ======================================================================
# Categorical composite tests
# ======================================================================

class TestConceptLossCategoricalComposite(unittest.TestCase):
    """Test ConceptLoss with composite lists on categorical concepts."""

    def setUp(self):
        axis = Annotations(
            labels=('cat1', 'cat2'),
            cardinalities=(3, 5),
        )
        self.ann = axis

    def test_categorical_composite_forward(self):
        loss_fn = ConceptLoss(
            categorical=[nn.CrossEntropyLoss(), L1LogitRegularizer(scale=0.01)],
            categorical_weights=[1.0, 0.3],
        )
        preds = torch.randn(8, 8)  # 3 + 5
        targets = torch.cat([
            torch.randint(0, 3, (8, 1)),
            torch.randint(0, 5, (8, 1)),
        ], dim=1)
        target = AnnotatedTensor(targets, self.ann.to_concept_space(), axis=-1)
        loss = loss_fn(InferenceOutput(logits=AnnotatedTensor(preds, self.ann, axis=-1)), target)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)

    def test_categorical_composite_gradient(self):
        loss_fn = ConceptLoss(
            categorical=[nn.CrossEntropyLoss(), L1LogitRegularizer(scale=0.01)],
        )
        preds = torch.randn(8, 8, requires_grad=True)
        targets = torch.cat([
            torch.randint(0, 3, (8, 1)),
            torch.randint(0, 5, (8, 1)),
        ], dim=1)
        target = AnnotatedTensor(targets, self.ann.to_concept_space(), axis=-1)
        loss = loss_fn(InferenceOutput(logits=AnnotatedTensor(preds, self.ann, axis=-1)), target)
        loss.backward()
        self.assertIsNotNone(preds.grad)


class TestMixedCompositeBothTypes(unittest.TestCase):
    """Test composite lists on BOTH binary and categorical simultaneously."""

    def test_mixed_composite(self):
        axis = Annotations(
            labels=('b1', 'cat1'),
            cardinalities=[1, 4],
        )
        ann = axis

        loss_fn = ConceptLoss(
            binary=[nn.BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.01)],
            binary_weights=[1.0, 0.5],
            categorical=[nn.CrossEntropyLoss(), L1LogitRegularizer(scale=0.01)],
            categorical_weights=[1.0, 0.3],
        )
        preds = torch.randn(8, 5)  # 1 binary + 4 categorical
        targets = torch.cat([
            torch.randint(0, 2, (8, 1)).float(),
            torch.randint(0, 4, (8, 1)),
        ], dim=1)
        target = AnnotatedTensor(targets, ann.to_concept_space(), axis=-1)
        loss = loss_fn(InferenceOutput(logits=AnnotatedTensor(preds, ann, axis=-1)), target)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)


# ======================================================================
# WeightedConceptLoss / DepthWeightedConceptLoss composite per-type
# ======================================================================

class TestWeightedConceptLossComposite(unittest.TestCase):
    """Test WeightedConceptLoss with per-type composite losses."""

    def test_composite_binary_with_regularizer(self):
        axis = Annotations(
            labels=('c1', 'c2', 't1'),
            cardinalities=[1, 1, 1],
        )
        ann = axis

        loss_fn = WeightedConceptLoss(
            concept_weight=0.7,
            task_weight=0.3,
            task_names=['t1'],
            binary=[nn.BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.01)],
            binary_weights=[1.0, 0.5],
        )
        preds = torch.randn(8, 3)
        targets = torch.randint(0, 2, (8, 3)).float()
        target = AnnotatedTensor(targets, ann.to_concept_space(), axis=-1)
        loss = loss_fn(InferenceOutput(logits=AnnotatedTensor(preds, ann, axis=-1)), target)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)


class TestDepthWeightedConceptLossComposite(unittest.TestCase):
    """Test DepthWeightedConceptLoss with per-type composite losses."""

    def test_composite_binary_with_regularizer(self):
        from torch.distributions import Bernoulli
        from torch_concepts import ConceptGraph
        axis = Annotations(
            labels=['A', 'B', 'C'],
            cardinalities=[1, 1, 1],
        )
        ann = axis
        adj = torch.tensor([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
        graph = ConceptGraph(adj, node_names=['A', 'B', 'C'])

        loss_fn = DepthWeightedConceptLoss(
            graph,
            binary=[nn.BCEWithLogitsLoss(), L1LogitRegularizer(scale=0.01)],
            binary_weights=[1.0, 0.5],
        )
        preds = torch.randn(8, 3)
        targets = torch.randint(0, 2, (8, 3)).float()
        target = AnnotatedTensor(targets, ann.to_concept_space(), axis=-1)
        loss = loss_fn(InferenceOutput(logits=AnnotatedTensor(preds, ann, axis=-1)), target)
        self.assertEqual(loss.shape, ())
        self.assertTrue(loss >= 0)


# ======================================================================
# _prepare_categorical tests
# ======================================================================

class TestPrepareCategorical(unittest.TestCase):
    """Test ConceptLoss._prepare_categorical helper."""

    def test_padding_and_shape(self):
        """Logits padded to max_card, stacked along batch dim."""
        axis = Annotations(
            labels=('cat1', 'cat2'),
            cardinalities=(3, 5),
        )
        ann = axis
        # L1LogitRegularizer declares `padding_mask`, so the mask is built.
        loss_fn = ConceptLoss(
            categorical=[nn.CrossEntropyLoss(), L1LogitRegularizer()])

        preds = AnnotatedTensor(torch.randn(4, 8), axis, axis=-1)  # 3 + 5
        targets = torch.cat([
            torch.randint(0, 3, (4, 1)),
            torch.randint(0, 5, (4, 1)),
        ], dim=1)

        cat_logits, cat_targets, cat_mask = loss_fn._prepare_categorical(preds, targets)
        # 2 concepts x 4 batch = 8 rows, padded to max_card=5 columns
        self.assertEqual(cat_logits.shape, (8, 5))
        self.assertEqual(cat_targets.shape, (8,))
        self.assertEqual(cat_mask.shape, (8, 5))
        # Padded positions for cat1 (card=3) should be -inf in columns 3,4
        self.assertTrue((cat_logits[:4, 3:] == float('-inf')).all())
        # Mask should be False at padded positions, True elsewhere
        self.assertTrue((cat_mask[:4, :3]).all())
        self.assertFalse((cat_mask[:4, 3:]).any())
        self.assertTrue((cat_mask[4:, :]).all())  # cat2 has max card, no padding

    def test_single_categorical_no_padding(self):
        """Equal cardinalities mean no padding, so there is no mask to build —
        even for a term that declares `padding_mask` (it defaults to None and
        every position is real)."""
        axis = Annotations(
            labels=('cat1',),
            cardinalities=(4,),
        )
        ann = axis
        loss_fn = ConceptLoss(
            categorical=[nn.CrossEntropyLoss(), L1LogitRegularizer()])

        preds = AnnotatedTensor(torch.randn(6, 4), axis, axis=-1)
        targets = torch.randint(0, 4, (6, 1))

        cat_logits, cat_targets, cat_mask = loss_fn._prepare_categorical(preds, targets)
        self.assertEqual(cat_logits.shape, (6, 4))
        self.assertEqual(cat_targets.shape, (6,))
        self.assertIsNone(cat_mask)

    def test_mask_skipped_when_no_term_declares_it(self):
        """CrossEntropyLoss has no `padding_mask`, so it is not built — the mask
        costs an allocation the size of the padded logits on every step."""
        axis = Annotations(labels=('cat1', 'cat2'), cardinalities=(3, 5))
        loss_fn = ConceptLoss(categorical=nn.CrossEntropyLoss())

        preds = AnnotatedTensor(torch.randn(4, 8), axis, axis=-1)
        targets = torch.randint(0, 3, (4, 2))

        _, _, cat_mask = loss_fn._prepare_categorical(preds, targets)
        self.assertIsNone(cat_mask)


if __name__ == '__main__':
    unittest.main()


class TestContinuousQuantityResolution:
    """With no `continuous_param`, the quantity is taken from what the model
    reports: `loc` for a Normal, `value` for a Delta. Setting it forces one."""

    @staticmethod
    def _output(quantity):
        """An output reporting zeros under ``quantity``, and an all-ones target."""
        ann = Annotations(labels=['c1', 'c2'], cardinalities=[1, 1],
                          types=['continuous', 'continuous'])
        out = InferenceOutput()
        out.params[quantity] = AnnotatedTensor(torch.zeros(4, 2), ann, axis=-1)
        return out, AnnotatedTensor(torch.ones(4, 2), ann, axis=-1)

    def test_default_param_scores_loc(self):
        loss = ConceptLoss(continuous=torch.nn.MSELoss())(*self._output("loc"))
        assert float(loss) == pytest.approx(1.0)

    def test_default_param_scores_value_for_a_delta_modelled_concept(self):
        """`value` needs no configuration: a Delta's quantity is inferred."""
        loss = ConceptLoss(continuous=torch.nn.MSELoss())(*self._output("value"))
        assert float(loss) == pytest.approx(1.0)

    def test_configured_param_absent_from_the_output_raises(self):
        """Scoring nothing is an error, not a silent zero-with-no-gradient."""
        with pytest.raises(ValueError, match="scored nothing"):
            ConceptLoss(continuous=torch.nn.MSELoss(),
                        continuous_param="loc")(*self._output("value"))

    def test_continuous_param_can_still_be_set_explicitly(self):
        loss = ConceptLoss(continuous=torch.nn.MSELoss(),
                           continuous_param="value")(*self._output("value"))
        assert float(loss) == pytest.approx(1.0)

    def test_configured_quantity_is_read_even_when_another_is_also_present(self):
        out, target = self._output("loc")
        out.params["value"] = out.params["loc"] + 5.0
        assert float(ConceptLoss(continuous=torch.nn.MSELoss())(out, target)) == pytest.approx(1.0)
        assert float(ConceptLoss(continuous=torch.nn.MSELoss(),
                                 continuous_param="value")(out, target)) == pytest.approx(16.0)

    def test_an_unsupervised_latent_does_not_hide_the_concepts(self):
        """A latent `z` under `loc` must not claim the continuous quantity when
        the concepts are reported under `value`: they would never be scored."""
        from torch_concepts.nn.modules.metrics import ConceptMetrics
        from torchmetrics import MeanSquaredError
        out, target = self._output("value")
        z = Annotations(labels=['z'], cardinalities=[1], types=['continuous'])
        out.params["loc"] = AnnotatedTensor(torch.zeros(4, 1), z, axis=-1)
        assert float(ConceptLoss(continuous=torch.nn.MSELoss())(out, target)) == pytest.approx(1.0)
        metrics = ConceptMetrics(annotations=target.annotations, continuous={'mse': MeanSquaredError()})
        metrics.update(out, target)
        assert float(metrics.compute()['SUMMARY-continuous_mse']) == pytest.approx(1.0)


def _observation_output(quantity, tensor, observed):
    """A one-variable output reporting ``quantity``, and the batch target
    carrying ``observed`` under ``'x'``."""
    annotations = Annotations(
        labels=["input"], cardinalities=[tensor.shape[-1]], types=["continuous"]
    )
    return (InferenceOutput(**{quantity: AnnotatedTensor(tensor, annotations, axis=-1)}),
            {"x": observed})


class TestMSEReconstructionLoss:
    """The term for a ``Delta`` observation, which has no likelihood to score.

    Its reduction is the point: summed over the event, averaged over the batch,
    matching ``KLDivergenceLoss`` so the two are comparable. ``MSELoss``'s own
    ``'mean'`` would divide by the event size as well.
    """

    def test_it_sums_the_event_and_averages_the_batch(self):
        value, observed = torch.randn(6, 5), torch.randn(6, 5)
        loss = MSEReconstructionLoss(variable="input")(
            *_observation_output("value", value, observed))
        assert torch.allclose(loss, (value - observed).pow(2).sum(-1).mean())

    def test_half_of_it_is_the_sigma_one_gaussian_nll_up_to_a_constant(self):
        """Why a weight of 0.5 recovers the Gaussian NLL's gradients."""
        value, observed = torch.randn(6, 5), torch.randn(6, 5)
        mse = MSEReconstructionLoss(variable="input")(
            *_observation_output("value", value, observed))
        normal = -torch.distributions.Independent(
            torch.distributions.Normal(value, torch.ones_like(value)), 1
        ).log_prob(observed).mean()
        constant = 5 * 0.5 * math.log(2 * math.pi)
        assert torch.allclose(normal - 0.5 * mse, torch.tensor(constant))

    def test_the_reduction_applies_to_the_batch(self):
        out, target = _observation_output("value", torch.randn(6, 5), torch.randn(6, 5))
        mean = MSEReconstructionLoss(variable="input")(out, target)
        total = MSEReconstructionLoss(variable="input", reduction="sum")(out, target)
        assert torch.allclose(total, mean * 6)

    def test_it_carries_a_gradient(self):
        """`Delta.log_prob` is a detached constant; this must not be."""
        value = torch.randn(4, 3, requires_grad=True)
        MSEReconstructionLoss(variable="input")(
            *_observation_output("value", value, torch.randn(4, 3))).backward()
        assert value.grad is not None and bool((value.grad != 0).any())

    def test_a_non_delta_observation_is_refused(self):
        """It reads `value`, so a Normal reporting loc/scale has nothing to score."""
        annotations = Annotations(labels=["input"], cardinalities=[3],
                                  types=["continuous"])
        out = InferenceOutput(
            loc=AnnotatedTensor(torch.randn(4, 3), annotations, axis=-1),
            scale=AnnotatedTensor(torch.rand(4, 3) + 1, annotations, axis=-1),
        )
        with pytest.raises(KeyError, match="neither a reported quantity"):
            MSEReconstructionLoss(variable="input")(out, {"x": torch.randn(4, 3)})



def _kl_output(guide, prior, kind):
    """A one-latent output ``z``: the guide's parameters and the prior's."""
    width = next(iter(guide.values())).shape[-1]
    annotations = Annotations(labels=["z"], cardinalities=[width], types=[kind])

    def wrap(params):
        return {q: AnnotatedTensor(t, annotations, axis=-1) for q, t in params.items()}

    return InferenceOutput(params=wrap(prior), guide_params=wrap(guide))


class TestKLDivergenceLoss:
    """The divergence is averaged over the batch whatever the family's event.

    A categorical or a ``MultivariateNormal`` scores a whole row at once, so its
    divergence has no per-dimension axis; the batch must not be read as one.
    """

    def test_categorical_is_the_batch_mean(self):
        torch.manual_seed(0)
        q, p = torch.randn(8, 3), torch.randn(8, 3)
        loss = KLDivergenceLoss(["z"], distribution=dist.OneHotCategorical)(
            _kl_output({"logits": q}, {"logits": p}, "categorical"))
        expected = dist.kl_divergence(
            dist.OneHotCategorical(logits=q), dist.OneHotCategorical(logits=p)).mean()
        assert torch.allclose(loss, expected)

    def test_categorical_does_not_grow_with_the_batch(self):
        torch.manual_seed(0)
        q, p = torch.randn(4, 3), torch.randn(4, 3)
        kl = KLDivergenceLoss(["z"], distribution=dist.OneHotCategorical)
        single = kl(_kl_output({"logits": q}, {"logits": p}, "categorical"))
        doubled = kl(_kl_output({"logits": q.repeat(2, 1)}, {"logits": p.repeat(2, 1)}, "categorical"))
        assert torch.allclose(single, doubled)

    def test_free_bits_floor_a_categorical_once(self):
        """One floor for the variable, not one per batch row."""
        same = torch.zeros(4, 3)
        loss = KLDivergenceLoss(["z"], distribution=dist.OneHotCategorical, free_bits=0.5)(
            _kl_output({"logits": same}, {"logits": same}, "categorical"))
        assert float(loss) == pytest.approx(0.5)

    def test_multivariate_normal_is_the_batch_mean(self):
        torch.manual_seed(0)
        loc = torch.randn(8, 2)
        tril = 0.5 * torch.eye(2).expand(8, 2, 2)
        loss = KLDivergenceLoss(["z"])(_kl_output(
            {"loc": loc, "scale_tril": tril},
            {"loc": torch.zeros(8, 2), "scale_tril": torch.eye(2).expand(8, 2, 2)},
            "continuous",
        ))
        expected = dist.kl_divergence(
            dist.MultivariateNormal(loc, scale_tril=tril),
            dist.MultivariateNormal(torch.zeros(8, 2), scale_tril=torch.eye(2).expand(8, 2, 2)),
        ).mean()
        assert torch.allclose(loss, expected)

    def test_normal_is_summed_over_its_dimensions(self):
        torch.manual_seed(0)
        loc, scale = torch.randn(8, 3), torch.rand(8, 3) + 0.5
        loss = KLDivergenceLoss(["z"])(_kl_output(
            {"loc": loc, "scale": scale},
            {"loc": torch.zeros(8, 3), "scale": torch.ones(8, 3)},
            "continuous",
        ))
        expected = dist.kl_divergence(
            dist.Normal(loc, scale), dist.Normal(torch.zeros(8, 3), torch.ones(8, 3))
        ).mean(0).sum()
        assert torch.allclose(loss, expected)

    def test_normal_prior_and_multivariate_normal_guide(self):
        """Mixed families are compared as two MultivariateNormals."""
        torch.manual_seed(0)
        loc_q, loc_p = torch.randn(8, 3), torch.randn(8, 3)
        tril = torch.randn(8, 3, 3).tril(-1) + torch.diag_embed(torch.rand(8, 3) + 0.5)
        scale = torch.rand(8, 3) + 0.5
        loss = KLDivergenceLoss(["z"])(_kl_output(
            {"loc": loc_q, "scale_tril": tril}, {"loc": loc_p, "scale": scale}, "continuous"))
        expected = dist.kl_divergence(
            dist.MultivariateNormal(loc_q, scale_tril=tril),
            dist.MultivariateNormal(loc_p, scale_tril=torch.diag_embed(scale)),
        ).mean()
        assert torch.allclose(loss, expected)
