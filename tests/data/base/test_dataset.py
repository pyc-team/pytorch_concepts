import os
import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from torch_concepts import AnnotatedTensor
from torch_concepts.data.base.dataset import ConceptDataset
from torch_concepts.data.datasets.toy import ToyDataset
from torch_concepts.data.scalers import StandardScaler
from torch_concepts.annotations import Annotations



class TestConceptSubset(unittest.TestCase):
    """Test concept_names_subset functionality in ConceptDataset."""

    def setUp(self):
        """Create a simple dataset with multiple concepts."""
        self.n_samples = 50
        self.X = torch.randn(self.n_samples, 10)
        self.C = torch.randint(0, 2, (self.n_samples, 5))
        self.all_concept_names = ['concept_0', 'concept_1', 'concept_2', 'concept_3', 'concept_4']
        self.annotations = Annotations(
                labels=self.all_concept_names,
                cardinalities=(1, 1, 1, 1, 1),
            )

    def test_subset_selection(self):
        """Test that concept subset is correctly selected."""
        subset = ['concept_1', 'concept_3']
        dataset = ConceptDataset(
            self.X,
            self.C,
            annotations=self.annotations,
            concept_names_subset=subset
        )

        self.assertEqual(list(dataset.concept_names), subset)
        self.assertEqual(dataset.n_concepts, 2)
        self.assertEqual(dataset.concepts.shape[1], 2)

    def test_subset_preserves_order(self):
        """Test that concept subset preserves the order specified."""
        subset = ['concept_3', 'concept_0', 'concept_2']
        dataset = ConceptDataset(
            self.X,
            self.C,
            annotations=self.annotations,
            concept_names_subset=subset
        )

        self.assertEqual(list(dataset.concept_names), subset)

    def test_subset_missing_concepts_error(self):
        """Test that missing concepts raise clear error."""
        subset = ['concept_1', 'nonexistent_concept', 'another_missing']

        with self.assertRaises(ValueError) as context:
            ConceptDataset(
                self.X,
                self.C,
                annotations=self.annotations,
                concept_names_subset=subset
            )

        error_msg = str(context.exception)
        self.assertIn('nonexistent_concept', error_msg)
        self.assertIn('another_missing', error_msg)
        self.assertIn('Unknown labels', error_msg)

    def test_subset_single_concept(self):
        """Test selecting a single concept."""
        subset = ['concept_2']
        dataset = ConceptDataset(
            self.X,
            self.C,
            annotations=self.annotations,
            concept_names_subset=subset
        )

        self.assertEqual(dataset.n_concepts, 1)
        self.assertEqual(dataset.concepts.shape[1], 1)

    def test_subset_none_uses_all_concepts(self):
        """Test that None subset uses all concepts."""
        dataset = ConceptDataset(
            self.X,
            self.C,
            annotations=self.annotations,
            concept_names_subset=None
        )

        self.assertEqual(list(dataset.concept_names), self.all_concept_names)
        self.assertEqual(dataset.n_concepts, 5)


class TestConceptSubsetWithGraph(unittest.TestCase):
    """Test concept_names_subset also subsets the graph."""

    def setUp(self):
        """Create a dataset with concepts and a graph."""
        self.n_samples = 50
        self.X = torch.randn(self.n_samples, 10)
        self.C = torch.randint(0, 2, (self.n_samples, 5))
        self.all_concept_names = ['c0', 'c1', 'c2', 'c3', 'c4']
        self.annotations = Annotations(
                labels=self.all_concept_names,
                cardinalities=(1, 1, 1, 1, 1),
            )
        # Graph: c0 -> c1 -> c2 -> c3 -> c4
        self.graph = pd.DataFrame(0, index=self.all_concept_names, columns=self.all_concept_names)
        self.graph.loc['c0', 'c1'] = 1
        self.graph.loc['c1', 'c2'] = 1
        self.graph.loc['c2', 'c3'] = 1
        self.graph.loc['c3', 'c4'] = 1

    def test_graph_subsetted_with_concepts(self):
        """Test that the graph is subsetted to match the concept subset."""
        subset = ['c1', 'c2', 'c3']
        dataset = ConceptDataset(
            self.X, self.C,
            annotations=self.annotations,
            graph=self.graph,
            concept_names_subset=subset
        )

        self.assertIsNotNone(dataset.graph)
        self.assertEqual(list(dataset.graph.node_names), subset)
        self.assertEqual(dataset.graph.data.shape, (3, 3))
        # c1 -> c2 edge should be preserved
        self.assertEqual(dataset.graph.data[0, 1].item(), 1)
        # c2 -> c3 edge should be preserved
        self.assertEqual(dataset.graph.data[1, 2].item(), 1)
        # no other edges
        self.assertEqual(dataset.graph.data.sum().item(), 2)

    def test_graph_subsetted_removes_disconnected(self):
        """Test that edges to excluded concepts are removed."""
        subset = ['c0', 'c3']
        dataset = ConceptDataset(
            self.X, self.C,
            annotations=self.annotations,
            graph=self.graph,
            concept_names_subset=subset
        )

        self.assertEqual(list(dataset.graph.node_names), subset)
        self.assertEqual(dataset.graph.data.shape, (2, 2))
        # No direct edge between c0 and c3 in original
        self.assertEqual(dataset.graph.data.sum().item(), 0)

    def test_graph_none_without_subset(self):
        """Test that graph works normally without concept subset."""
        dataset = ConceptDataset(
            self.X, self.C,
            annotations=self.annotations,
            graph=self.graph,
            concept_names_subset=None
        )

        self.assertEqual(list(dataset.graph.node_names), self.all_concept_names)
        self.assertEqual(dataset.graph.data.shape, (5, 5))
        self.assertEqual(dataset.graph.data.sum().item(), 4)

    def test_graph_single_concept_subset(self):
        """Test graph with a single concept subset."""
        subset = ['c2']
        dataset = ConceptDataset(
            self.X, self.C,
            annotations=self.annotations,
            graph=self.graph,
            concept_names_subset=subset
        )

        self.assertEqual(list(dataset.graph.node_names), subset)
        self.assertEqual(dataset.graph.data.shape, (1, 1))
        self.assertEqual(dataset.graph.data.sum().item(), 0)

    def test_graph_subsetted_node_names(self):
        """Test that graph node_names match the concept subset."""
        subset = ['c1', 'c3']
        dataset = ConceptDataset(
            self.X, self.C,
            annotations=self.annotations,
            graph=self.graph,
            concept_names_subset=subset
        )

        self.assertEqual(list(dataset.graph.node_names), subset)
        self.assertEqual(dataset.graph.data.shape, (2, 2))


class TestReorderByType(unittest.TestCase):
    """Test that mixed-type concepts are grouped contiguously by type."""

    def setUp(self):
        self.n_samples = 20
        self.X = torch.randn(self.n_samples, 10)
        # Interleaved types: categorical(card 2), binary, binary, categorical(card 3).
        self.labels = ['cat_a', 'bin_a', 'bin_b', 'cat_b']
        self.annotations = Annotations(labels=self.labels, cardinalities=(2, 1, 1, 3))
        self.C = torch.stack([
            torch.randint(0, 2, (self.n_samples,)),
            torch.randint(0, 2, (self.n_samples,)),
            torch.randint(0, 2, (self.n_samples,)),
            torch.randint(0, 3, (self.n_samples,)),
        ], dim=1)

    def test_default_groups_by_type(self):
        dataset = ConceptDataset(self.X, self.C, annotations=self.annotations)

        self.assertEqual(list(dataset.concept_names), ['bin_a', 'bin_b', 'cat_a', 'cat_b'])
        # Values follow their label, not their original column position.
        bin_a_col = self.labels.index('bin_a')
        torch.testing.assert_close(
            dataset.concepts.tensor[:, dataset.concept_names.index('bin_a')],
            self.C[:, bin_a_col].to(dataset.concepts.tensor.dtype),
        )

    def test_disabled_keeps_original_order(self):
        dataset = ConceptDataset(self.X, self.C, annotations=self.annotations, reorder_by_type=False)

        self.assertEqual(list(dataset.concept_names), self.labels)


class TestReorderByCardinality(unittest.TestCase):
    """Within categorical concepts, group further by ascending cardinality."""

    def test_categoricals_sorted_by_cardinality(self):
        n_samples = 20
        X = torch.randn(n_samples, 10)
        # cat_5 and cat_3 out of order, plus a binary concept thrown in.
        labels = ['cat_5', 'bin_a', 'cat_3', 'cat_3b']
        annotations = Annotations(labels=labels, cardinalities=(5, 1, 3, 3))
        C = torch.stack([
            torch.randint(0, 5, (n_samples,)),
            torch.randint(0, 2, (n_samples,)),
            torch.randint(0, 3, (n_samples,)),
            torch.randint(0, 3, (n_samples,)),
        ], dim=1)

        dataset = ConceptDataset(X, C, annotations=annotations)

        # binary first, then categoricals ascending by cardinality;
        # cat_3 before cat_3b since it was first in the original order (stable tie-break).
        self.assertEqual(list(dataset.concept_names), ['bin_a', 'cat_3', 'cat_3b', 'cat_5'])


class TestAnnotationSpaces(unittest.TestCase):
    """`annotations` is the schema; the stored tensor's annotation is the
    concept-space view of it. They differ as soon as a concept has >2 states."""

    def test_schema_keeps_cardinalities_while_the_tensor_is_concept_space(self):
        n_samples = 20
        annotations = Annotations(labels=['digit', 'color'], cardinalities=(10, 3))
        C = torch.stack([
            torch.randint(0, 10, (n_samples,)),
            torch.randint(0, 3, (n_samples,)),
        ], dim=1)

        dataset = ConceptDataset(torch.randn(n_samples, 10), C, annotations=annotations)

        # Reordered by ascending cardinality, and the schema follows the concepts.
        self.assertEqual(list(dataset.concept_names), ['color', 'digit'])
        self.assertEqual(list(dataset.annotations.labels), list(dataset.concept_names))
        self.assertEqual(list(dataset.annotations.cardinalities), [3, 10])
        self.assertFalse(dataset.annotations.concept_space)
        # The tensor holds one integer column per concept, and says so.
        self.assertTrue(dataset.concepts.annotations.concept_space)
        self.assertEqual(dataset.concepts.shape[1], 2)



class TestLeadingAxes(unittest.TestCase):
    """Concepts with leading axes, such as time steps: (n_samples, n_steps, n_concepts),
    with the metadata on the last axis."""

    def setUp(self):
        self.n_samples, self.n_steps = 12, 4
        self.X = torch.randn(self.n_samples, 7, 3)
        # continuous before binary, so that grouping by type reorders them
        self.annotations = Annotations(labels=['level', 'flag'], cardinalities=(1, 1),
                                       types=['continuous', 'binary'])
        self.C = torch.stack([
            torch.randn(self.n_samples, self.n_steps),
            torch.randint(0, 2, (self.n_samples, self.n_steps)).float(),
        ], dim=-1)

    def test_concepts_keep_the_time_axis(self):
        dataset = ConceptDataset(self.X, self.C, annotations=self.annotations)

        self.assertEqual(tuple(dataset.concepts.shape), (self.n_samples, self.n_steps, 2))
        self.assertEqual(dataset.concepts.axis, -1)
        self.assertEqual(dataset.n_concepts, 2)
        # Grouped by type on the last axis; values follow their label.
        self.assertEqual(list(dataset.concept_names), ['flag', 'level'])
        torch.testing.assert_close(dataset.concepts[['level']].tensor[..., 0], self.C[..., 0])

    def test_rows_are_plain_and_batches_annotated(self):
        dataset = ConceptDataset(self.X, self.C, annotations=self.annotations)

        row = dataset[0]['concepts']['c']
        self.assertIs(type(row), torch.Tensor)
        self.assertEqual(tuple(row.shape), (self.n_steps, 2))
        batch = dataset.collate([dataset[i] for i in range(3)])['concepts']['c']
        self.assertEqual(tuple(batch.shape), (3, self.n_steps, 2))
        self.assertEqual(batch.axis, -1)
        self.assertEqual(tuple(batch[['level']].shape), (3, self.n_steps, 1))

    def test_row_subset_keeps_the_time_axis(self):
        dataset = ConceptDataset(self.X, self.C, annotations=self.annotations)
        dataset._subset_rows([0, 2, 5])

        self.assertEqual(tuple(dataset.concepts.shape), (3, self.n_steps, 2))
        torch.testing.assert_close(dataset.concepts[['level']].tensor[..., 0], self.C[[0, 2, 5], :, 0])

    def test_concept_scaler_spans_every_step(self):
        from torch_concepts.data.base.datamodule import ConceptDataModule
        from torch_concepts.data.scalers import StandardScaler
        dataset = ConceptDataset(self.X, self.C, annotations=self.annotations)
        datamodule = ConceptDataModule(dataset, batch_size=4, seed=0, scalers={'concepts': StandardScaler()})
        datamodule.setup('fit')

        # One statistic for 'level', over the training rows and all their steps.
        train = self.C[datamodule.trainset.indices, :, 0]
        self.assertEqual(dataset.scalers['concepts'].mean.numel(), 1)
        self.assertAlmostEqual(dataset.scalers['concepts'].mean.item(), train.mean().item(), places=5)

    def test_two_dimensional_concepts_on_the_last_axis(self):
        dataset = ConceptDataset(self.X, self.C[:, 0], annotations=self.annotations)

        self.assertEqual(dataset.concepts.axis, -1)
        self.assertIs(type(dataset[0]['concepts']['c']), torch.Tensor)
        batch = dataset.collate([dataset[i] for i in range(3)])['concepts']['c']
        self.assertEqual(tuple(batch.shape), (3, 2))
        self.assertEqual(batch.axis, -1)

    def test_axis_1_input_is_stored_on_the_last_axis(self):
        from torch_concepts import AnnotatedTensor
        # On two dimensions axis 1 and -1 are the same axis: both are accepted.
        on_axis_1 = AnnotatedTensor(self.C[:, 0], self.annotations, axis=1)
        dataset = ConceptDataset(self.X, concepts=on_axis_1)

        self.assertEqual(dataset.concepts.axis, -1)
        torch.testing.assert_close(dataset.concepts[['level']].tensor[:, 0], self.C[:, 0, 0])

    def test_one_dimensional_concepts_are_rejected(self):
        level = Annotations(labels=['level'], cardinalities=(1,), types=['continuous'])
        with self.assertRaises(ValueError):
            ConceptDataset(self.X, self.C[:, 0, 0], annotations=level)

    def test_metadata_must_be_on_the_last_axis(self):
        from torch_concepts import AnnotatedTensor
        on_axis_1 = AnnotatedTensor(self.C.transpose(1, 2), self.annotations, axis=1)   # (n, concepts, steps)
        with self.assertRaises(ValueError):
            ConceptDataset(self.X, concepts=on_axis_1)


# Construction from every container ##########################################

# Declared continuous first, so that grouping by type moves it after 'flag'.
LEVEL_FLAG = Annotations(labels=['level', 'flag'], cardinalities=[1, 1], types=['continuous', 'binary'])


def _numbered(n=10):
    """Rows that carry their index: input i is [i, i] and concept 'level' is i,
    so any misalignment between inputs and concepts shows."""
    i = torch.arange(n, dtype=torch.float32)
    return ConceptDataset(torch.stack([i, i], 1), torch.stack([i, i % 2], 1), annotations=LEVEL_FLAG)


def _container(kind, values, labels):
    if kind == 'numpy':
        return values.numpy()
    if kind == 'pandas':
        return pd.DataFrame(values.numpy(), columns=labels)
    if kind == 'annotated':
        return AnnotatedTensor(values, LEVEL_FLAG, axis=-1)
    return values


KINDS = ['tensor', 'numpy', 'pandas', 'annotated']


@pytest.mark.parametrize('kind', KINDS)
def test_values_follow_their_label_whatever_the_container(kind):
    level, flag = torch.arange(6) * 1.5, (torch.arange(6) % 2).float()
    inputs = _container('tensor' if kind == 'annotated' else kind, torch.randn(6, 3).double(), list('abc'))
    dataset = ConceptDataset(inputs, _container(kind, torch.stack([level, flag], 1).double(), ['level', 'flag']),
                             annotations=None if kind == 'annotated' else LEVEL_FLAG)

    assert dataset.concept_names == ['flag', 'level']
    assert dataset.input_data.dtype == dataset.concepts.tensor.dtype == torch.float32
    assert dataset.concepts[['level']].tensor[:, 0].tolist() == level.tolist()
    assert dataset.concepts[['flag']].tensor[:, 0].tolist() == flag.tolist()


@pytest.mark.parametrize('kind', KINDS)
def test_concepts_need_one_row_per_input(kind):
    concepts = _container(kind, torch.zeros(5, 2), ['level', 'flag'])
    with pytest.raises(RuntimeError, match="5 samples but input_data has 6"):
        ConceptDataset(torch.randn(6, 3), concepts, annotations=None if kind == 'annotated' else LEVEL_FLAG)


def test_dataframe_columns_are_matched_by_name_not_position():
    frame = pd.DataFrame({'flag': [0, 1, 1], 'unused': [7, 7, 7], 'level': [0.5, 1.5, 2.5]})
    dataset = ConceptDataset(torch.randn(3, 2), frame, annotations=LEVEL_FLAG)

    assert dataset.concepts[['level']].tensor[:, 0].tolist() == [0.5, 1.5, 2.5]
    assert dataset.concepts[['flag']].tensor[:, 0].tolist() == [0, 1, 1]
    with pytest.raises(ValueError, match=r"missing required labels: \['level'\]"):
        ConceptDataset(torch.randn(3, 2), frame.drop(columns='level'), annotations=LEVEL_FLAG)


@pytest.mark.parametrize('concepts', [[[0.0, 1.0]] * 4, {'level': [0.0] * 4, 'flag': [0] * 4}], ids=['list', 'dict'])
def test_unsupported_concept_containers_are_rejected(concepts):
    with pytest.raises(TypeError, match="concepts must be"):
        ConceptDataset(torch.randn(4, 2), concepts, annotations=LEVEL_FLAG)


def test_categorical_values_must_be_class_indices_not_one_hot():
    annotations = Annotations(labels=['shape', 'flag'], cardinalities=[3, 1])
    one_hot = torch.cat([F.one_hot(torch.tensor([0, 2, 1, 0]), 3), torch.zeros(4, 1, dtype=torch.long)], 1).float()

    with pytest.raises(ValueError, match="one column per concept"):
        ConceptDataset(torch.randn(4, 2), one_hot, annotations=annotations)
    with pytest.raises(ValueError, match="class indices"):
        ConceptDataset(torch.randn(4, 2), concepts=AnnotatedTensor(one_hot, annotations, axis=-1))


def test_annotations_come_either_with_plain_values_or_inside_an_annotated_tensor():
    with pytest.raises(ValueError, match="requires native concept values"):
        ConceptDataset(torch.randn(4, 2), annotations=LEVEL_FLAG)
    with pytest.raises(ValueError, match="Do not provide annotations"):
        ConceptDataset(torch.randn(4, 2), AnnotatedTensor(torch.zeros(4, 2), LEVEL_FLAG, axis=-1),
                       annotations=LEVEL_FLAG)


@pytest.mark.parametrize('labels', [None, ['a', 'b', 'c']], ids=['no annotations', 'labels only'])
def test_concepts_without_states_or_cardinalities_are_binary(labels):
    with pytest.warns(UserWarning, match="binary"):
        annotations = Annotations(labels=labels) if labels else None
        dataset = ConceptDataset(torch.randn(4, 2), torch.tensor([[1.0, 0.0, 1.0]] * 4), annotations=annotations)

    assert dataset.concept_names == (labels or ['concept_0', 'concept_1', 'concept_2'])
    assert dataset.annotations.types == ['binary'] * 3
    assert dataset.collate([dataset[0], dataset[1]])['concepts']['c'].annotations.labels == dataset.concept_names


# Datasets without concepts ##################################################

def test_dataset_without_concepts_serves_and_collates_inputs_only():
    dataset = ConceptDataset(torch.randn(5, 3))

    assert not (dataset.has_concepts or dataset.has_native_concepts or dataset.has_generated_concepts)
    assert (dataset.concept_names, dataset.n_concepts, dataset.annotations) == ([], 0, None)
    assert dataset.shape == (5, 3)
    batch = dataset.collate([dataset[i] for i in range(3)])
    assert batch['inputs']['x'].shape == (3, 3)
    assert batch['concepts'] == {'c': None, 'native': None, 'generated': {}}


@pytest.mark.parametrize('build', [
    lambda X: ConceptDataset(X, concept_names_subset=['level']),
    lambda X: ConceptDataset(X, graph=pd.DataFrame([[0]], index=['level'], columns=['level'])),
    lambda X: ConceptDataset(X).set_concepts(AnnotatedTensor(torch.zeros(5, 2), LEVEL_FLAG, axis=-1)),
], ids=['subset', 'graph', 'set_concepts'])
def test_concept_options_need_native_concepts(build):
    with pytest.raises(ValueError, match="native concept annotations"):
        build(torch.randn(5, 3))


def test_samples_with_and_without_concepts_do_not_collate():
    labelled, unlabelled = _numbered(4), ConceptDataset(torch.randn(4, 2))
    with pytest.raises(ValueError, match="only some samples"):
        labelled.collate([labelled[0], unlabelled[0]])


# set_concepts and graphs ####################################################

def test_set_concepts_matches_columns_by_label():
    dataset = _numbered(4)
    wider = Annotations(labels=['other', 'level', 'flag'], cardinalities=[1, 1, 1],
                        types=['binary', 'continuous', 'binary'])
    dataset.set_concepts(AnnotatedTensor(torch.tensor([[0.0, 9.0, 1.0]] * 4), wider, axis=-1))

    assert dataset.concept_names == dataset.annotations.labels == ['flag', 'level']   # the schema stays
    assert dataset.concepts.tensor.tolist() == [[1.0, 9.0]] * 4


@pytest.mark.parametrize('values, error', [
    (lambda: torch.zeros(4, 2), TypeError),
    (lambda: AnnotatedTensor(torch.zeros(4, 1), LEVEL_FLAG.subset(['level']), axis=-1), ValueError),
    (lambda: AnnotatedTensor(torch.zeros(3, 2), LEVEL_FLAG, axis=-1), RuntimeError),
], ids=['plain tensor', 'missing label', 'other rows'])
def test_set_concepts_rejects_values_it_cannot_align(values, error):
    with pytest.raises(error):
        _numbered(4).set_concepts(values())


def test_graph_is_aligned_to_the_concepts_by_name():
    annotations = Annotations(labels=['shape', 'flag'], cardinalities=[3, 1])   # grouped as flag, shape
    names = ['hidden', 'shape', 'flag']
    graph = pd.DataFrame(0, index=names, columns=names)
    graph.loc['shape', 'flag'] = graph.loc['hidden', 'shape'] = 1
    dataset = ConceptDataset(torch.randn(4, 2), torch.tensor([[0, 1], [2, 0], [1, 1], [0, 0]]),
                             annotations=annotations, graph=graph)

    assert list(dataset.graph.node_names) == ['flag', 'shape']
    assert dataset.graph.get_successors('shape') == ['flag']
    assert dataset.graph.data.sum() == 1   # the edge from outside the concepts is dropped


@pytest.mark.parametrize('graph, error', [
    (pd.DataFrame([[0]], index=['level'], columns=['level']), KeyError),   # no node for 'flag'
    ([('level', 'flag')], TypeError),                                      # an edge list
], ids=['missing concept', 'edge list'])
def test_graph_that_does_not_describe_the_concepts_is_rejected(graph, error):
    with pytest.raises(error):
        ConceptDataset(torch.randn(4, 2), torch.zeros(4, 2), annotations=LEVEL_FLAG, graph=graph)


# Rows and embeddings ########################################################

@pytest.mark.parametrize('rows', [[7, 2, 2, 0], np.array([7, 2, 2, 0]), torch.tensor([7, 2, 2, 0])],
                         ids=['list', 'numpy', 'tensor'])
def test_row_subset_keeps_inputs_and_concepts_aligned(rows):
    dataset = _numbered(10)
    dataset._subset_rows(rows)

    assert dataset.concepts is dataset.native_concepts
    batch = dataset.collate([dataset[i] for i in range(len(dataset))])
    assert batch['inputs']['x'][:, 0].tolist() == [7, 2, 2, 0]
    assert batch['concepts']['c'][['level']].tensor[:, 0].tolist() == [7, 2, 2, 0]


def test_row_subset_refuses_sources_of_another_length():
    dataset = _numbered(10)
    dataset.input_data = dataset.input_data[:8]   # e.g. embeddings of other rows
    with pytest.raises(RuntimeError, match="has 10 rows, but input_data has 8"):
        dataset._subset_rows([0])


class _FirstFeature(torch.nn.Module):
    """A stand-in backbone: twice the first feature, so an embedding names its row."""
    filename = 'first.pt'

    def __init__(self, source='torchvision'):
        super().__init__()
        self.source, self.seen = source, set()

    def forward(self, x):
        self.seen.add(type(x))
        return 2 * (torch.stack(x) if isinstance(x, list) else x)[:, :1]


@pytest.mark.parametrize('source, batch_type', [('torchvision', torch.Tensor), ('huggingface', list)])
def test_embeddings_are_computed_in_row_order(source, batch_type):
    dataset, backbone = _numbered(10), _FirstFeature(source)
    dataset.precompute_embeddings(backbone, batch_size=4, cache=False)

    assert backbone.seen == {batch_type}   # a Hugging Face processor takes a list of raw inputs
    assert dataset.embs_precomputed
    assert dataset.input_data[:, 0].tolist() == [2.0 * i for i in range(10)]
    assert dataset[3]['inputs']['x'].tolist() == [6.0]


def test_embeddings_of_a_dataset_without_cache_keys_sit_directly_in_the_cache_folder(tmp_path):
    first = _numbered(10)
    first.precompute_embeddings(_FirstFeature(), cache_dir=str(tmp_path))
    assert os.listdir(tmp_path) == ['first_n10.pt']   # no configuration folder, no catalogue

    again = _numbered(10)
    again._compute_embeddings = MagicMock(side_effect=AssertionError("must load the cache"))
    again.precompute_embeddings(_FirstFeature(), cache_dir=str(tmp_path))
    assert torch.equal(again.input_data, first.input_data)


def test_batches_carry_the_fitted_scalers():
    dataset = _numbered(4)
    assert 'scalers' not in dataset.collate([dataset[0]])

    scaler = StandardScaler().fit(dataset.input_data)
    dataset.add_scaler('input', scaler)
    assert dataset.collate([dataset[0], dataset[1]])['scalers'] is dataset.scalers
    with pytest.raises(KeyError, match='targets'):
        dataset.add_scaler('targets', scaler)


# Cache keys #################################################################

def test_numpy_scalars_key_the_same_cache_as_python_numbers(tmp_path):
    from_config = ToyDataset('xor', root=str(tmp_path), n_gen=np.int64(20), seed=np.int64(1))
    in_code = ToyDataset('xor', root=str(tmp_path), n_gen=20, seed=1)

    assert from_config.build_config == in_code.build_config == {'dataset': 'xor', 'seed': 1, 'n_gen': 20}
    assert from_config.processed_dir == in_code.processed_dir


def test_argument_without_a_stable_text_form_cannot_key_a_cache(tmp_path):
    with pytest.raises(TypeError, match="argument 'seed'"):
        ToyDataset('xor', root=str(tmp_path), seed=object())


def test_subclass_without_its_own_constructor_keys_its_own_cache(tmp_path):
    class Xor(ToyDataset):
        pass

    subclass = Xor('xor', root=str(tmp_path), n_gen=20, seed=1)
    parent = ToyDataset('xor', root=str(tmp_path), n_gen=20, seed=1)
    assert subclass.build_config == parent.build_config
    assert subclass.config_id != parent.config_id   # the class is part of the key
    assert torch.equal(subclass.input_data, parent.input_data)


def test_argument_both_keyed_and_ignored_warns_at_definition():
    with pytest.warns(UserWarning, match=r"\['seed'\] both in cache_keys and cache_ignore"):
        class Both(ConceptDataset):
            cache_keys = cache_ignore = ('seed',)

            def __init__(self, root, seed):
                pass


if __name__ == '__main__':
    unittest.main()
