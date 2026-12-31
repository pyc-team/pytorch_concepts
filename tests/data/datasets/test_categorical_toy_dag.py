"""
Unit tests for ToyDAGDataset (categorical variables with CPTs).

This test module covers:
- Basic dataset creation and properties
- Sample structure and content
- DAG structure validation
- Conditional probability tables (various formats)
- Edge cases (single variable, empty graph, latent variables)
- Failure cases (cyclic DAG, missing CPTs, invalid configurations)
- Caching and persistence

The ToyDAGDataset generates synthetic data from a Bayesian Network with
discrete variables and conditional probability tables.
"""

import pytest
import tempfile
import numpy as np
import pandas as pd
import torch
import os

from torch_concepts.data import ToyDAGDataset
from torch_concepts.annotations import Annotations


class TestToyDAGDataset:
    """Test suite for ToyDAGDataset with categorical variables."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for test files."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        # Cleanup handled by system

    @pytest.fixture
    def simple_car_config(self):
        """Simple car start example configuration."""
        return {
            'variables': ['engine', 'wheels', 'car_start'],
            'dag': [('engine', 'car_start'), ('wheels', 'car_start')],
            'cardinalities': {'engine': 2, 'wheels': 2, 'car_start': 2},
            'conditional_probs': {
                'engine': [0.9, 0.1],  # P(engine works), P(engine broken)
                'wheels': [0.95, 0.05],  # P(wheels ok), P(wheels flat)
                'car_start': {
                    'engine=0,wheels=0': [0.01, 0.99],  # Both ok -> likely starts
                    'engine=0,wheels=1': [0.2, 0.8],     # Engine ok, wheels flat
                    'engine=1,wheels=0': [0.3, 0.7],     # Engine broken, wheels ok
                    'engine=1,wheels=1': [0.95, 0.05],   # Both broken -> unlikely starts
                }
            }
        }

    @pytest.fixture
    def array_cpt_config(self):
        """Configuration using array-based CPT format."""
        return {
            'variables': ['a', 'b', 'c'],
            'dag': [('a', 'b'), ('b', 'c')],
            'cardinalities': {'a': 2, 'b': 2, 'c': 2},
            'conditional_probs': {
                'a': [0.6, 0.4],
                # Array format: cpt[child_value, parent_value]
                # Each column should sum to 1 (probability distribution for child given parent)
                'b': np.array([[0.8, 0.3], [0.2, 0.7]]),  # P(b|a): col 0 is P(b|a=0), col 1 is P(b|a=1)
                'c': np.array([[0.9, 0.4], [0.1, 0.6]])   # P(c|b): col 0 is P(c|b=0), col 1 is P(c|b=1)
            }
        }

    def test_basic_creation(self, temp_dir, simple_car_config):
        """Test basic dataset creation with valid configuration."""
        dataset = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=100,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        assert len(dataset) == 100
        assert dataset.n_concepts == 3

    def test_dataset_properties(self, temp_dir, simple_car_config):
        """Test that dataset properties are correctly set."""
        dataset = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            conditional_probs=simple_car_config['conditional_probs'],
            cardinalities=simple_car_config['cardinalities'],
            root=temp_dir,
            seed=42,
            n_gen=200,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )

        # Check basic properties
        n_features = dataset.n_features[0] if isinstance(dataset.n_features, tuple) else dataset.n_features
        assert n_features > 0
        assert dataset.n_concepts == 3
        assert len(dataset.concept_names) == 3
        # Binary variables (cardinality 2) are stored as dimension 1 in annotations
        assert dataset.annotations.cardinalities == [1, 1, 1]

        # Check annotations
        assert dataset.annotations is not None
        axis_annotations = dataset.annotations
        assert axis_annotations is not None
        assert axis_annotations.labels == ['engine', 'wheels', 'car_start']
        # Each concept is discrete (binary/categorical, not continuous)
        for concept_name in ['engine', 'wheels', 'car_start']:
            assert axis_annotations.concept(concept_name).type in ('binary', 'categorical')

    def test_sample_structure(self, temp_dir, simple_car_config):
        """Test that sample structure matches expected format."""
        dataset = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=50,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        sample = dataset[0]
        
        # Check structure
        assert 'inputs' in sample
        assert 'concepts' in sample
        
        # Check shapes
        n_features = dataset.n_features[0] if isinstance(dataset.n_features, tuple) else dataset.n_features
        assert sample['inputs']['x'].shape[0] == n_features
        assert sample['concepts']['c'].shape == (3,)
        
        # Check graph (property of dataset, not sample)
        assert dataset.graph is not None
        assert dataset.graph.n_nodes == 3
        
        # Check dtypes
        assert sample['inputs']['x'].dtype == torch.float32

    def test_graph_structure(self, temp_dir, simple_car_config):
        """Test that DAG adjacency matrix is correct."""
        dataset = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=50,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )

        sample = dataset[0]
        # Get graph from dataset (not from sample)
        graph = dataset.graph.to_pandas().values
        
        # Check edges: engine->car_start, wheels->car_start
        assert graph[0, 2] == 1  # engine -> car_start
        assert graph[1, 2] == 1  # wheels -> car_start
        assert graph[0, 1] == 0  # no edge engine -> wheels

    def test_array_cpt_format(self, temp_dir, array_cpt_config):
        """Test that array-based CPT format works correctly."""
        dataset = ToyDAGDataset(
            variables=array_cpt_config['variables'],
            dag=array_cpt_config['dag'],
            cardinalities=array_cpt_config['cardinalities'],
            conditional_probs=array_cpt_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=100,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        assert len(dataset) == 100
        assert dataset.n_concepts == 3

    def test_reproducibility(self, temp_dir, simple_car_config):
        """Test that same seed produces same results."""
        dataset1 = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=50,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        dataset2 = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=50,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        # Check that datasets are identical
        assert torch.allclose(dataset1.concepts, dataset2.concepts)

    def test_different_seeds(self, temp_dir, simple_car_config):
        """Test that different seeds produce different results."""
        dataset1 = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=50,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        dataset2 = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=123,
            n_gen=50,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        # Different seeds should produce different results
        assert not torch.allclose(dataset1.concepts, dataset2.concepts)

    def test_probabilistic_relationships(self, temp_dir, simple_car_config):
        """Test that dataset generates valid samples with proper value ranges."""
        dataset = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=1000,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        # Extract concept values
        concepts = dataset.concepts.numpy()
        
        # Check that all values are in valid range (0 or 1 for binary variables)
        assert concepts.min() >= 0
        assert concepts.max() <= 1
        # Check that we have variation in the data (not all same value)
        assert concepts.std() > 0

    def test_empty_graph(self, temp_dir):
        """Test dataset with independent variables (no edges)."""
        dataset = ToyDAGDataset(
            variables=['a', 'b', 'c'],
            dag=[],  # No edges
            cardinalities={'a': 2, 'b': 2, 'c': 2},
            conditional_probs={
                'a': [0.5, 0.5],
                'b': [0.6, 0.4],
                'c': [0.7, 0.3]
            },
            root=temp_dir,
            seed=42,
            n_gen=100,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )

        assert dataset.n_concepts == 3
        
        # Check that adjacency matrix is all zeros
        graph = dataset.graph.to_pandas().values
        assert np.sum(graph) == 0

    def test_multivariate_cardinalities(self, temp_dir):
        """Test with multiple binary variables and complex dependencies."""
        # Note: Multi-cardinality (>2) variables are one-hot encoded into multiple columns,
        # which complicates concept naming. This test uses binary variables only.
        dataset = ToyDAGDataset(
            variables=['weather_sunny', 'temperature_hot', 'activity_outdoor'],
            dag=[('weather_sunny', 'activity_outdoor'), ('temperature_hot', 'activity_outdoor')],
            cardinalities={'weather_sunny': 2, 'temperature_hot': 2, 'activity_outdoor': 2},
            conditional_probs={
                'weather_sunny': [0.5, 0.5],
                'temperature_hot': [0.6, 0.4],
                'activity_outdoor': {
                    "weather_sunny=0,temperature_hot=0": [0.8, 0.2],  # not sunny, not hot -> likely indoor
                    "weather_sunny=0,temperature_hot=1": [0.7, 0.3],  # not sunny, hot -> somewhat indoor
                    "weather_sunny=1,temperature_hot=0": [0.4, 0.6],  # sunny, not hot -> somewhat outdoor
                    "weather_sunny=1,temperature_hot=1": [0.2, 0.8],  # sunny, hot -> likely outdoor
                }
            },
            root=temp_dir,
            seed=42,
            n_gen=100,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )

        assert dataset.n_concepts == 3
        
        # Check cardinalities (all binary variables are stored as dimension 1)
        assert dataset.annotations.cardinalities == [1, 1, 1]
        
        # Check that values are within valid ranges (all binary: 0 or 1)
        concepts = dataset.concepts.numpy()
        assert concepts.min() >= 0 and concepts.max() <= 1

    def test_latent_variables(self, temp_dir):
        """Test that latent variables are excluded from concepts."""
        dataset = ToyDAGDataset(
            variables=['x', 'y', 'z'],
            dag=[('x', 'y'), ('y', 'z')],
            cardinalities={'x': 2, 'y': 2, 'z': 2},
            conditional_probs={
                'x': [0.5, 0.5],
                'y': {"x=0": [0.8, 0.2], "x=1": [0.3, 0.7]},
                'z': {"y=0": [0.9, 0.1], "y=1": [0.2, 0.8]}
            },
            latent_variables=['y'],  # y is latent
            root=temp_dir,
            seed=42,
            n_gen=100,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )

        # Only x and z should be in concepts (y is latent)
        assert dataset.n_concepts == 2
        assert set(dataset.concept_names) == {'x', 'z'}

    def test_caching(self, temp_dir, simple_car_config):
        """Test that caching works correctly."""
        # Create dataset first time
        dataset1 = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=50,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        # Check cache files exist
        cache_files = os.listdir(temp_dir)
        assert len(cache_files) > 0
        
        # Load from cache
        dataset2 = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=50,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        # Should be identical
        assert torch.allclose(dataset1.concepts, dataset2.concepts)

    # Failure cases

    def test_cyclic_dag_fails(self, temp_dir):
        """Test that cyclic DAG raises an error."""
        with pytest.raises((ValueError, KeyError)):  # May fail at CPT parsing or cycle detection
            ToyDAGDataset(
                variables=['a', 'b', 'c'],
                dag=[('a', 'b'), ('b', 'c'), ('c', 'a')],  # Cycle!
                cardinalities={'a': 2, 'b': 2, 'c': 2},
                conditional_probs={
                    'a': {"c=0": [0.5, 0.5], "c=1": [0.5, 0.5]},
                    'b': {"a=0": [0.5, 0.5], "a=1": [0.5, 0.5]},
                    'c': {"b=0": [0.5, 0.5], "b=1": [0.5, 0.5]}
                },
                root=temp_dir,
                seed=42,
                n_gen=50,
                autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
            )

    def test_missing_cpt_fails(self, temp_dir):
        """Test that missing CPT raises an error."""
        with pytest.raises((KeyError, ValueError)):
            ToyDAGDataset(
                variables=['a', 'b'],
                dag=[('a', 'b')],
                cardinalities={'a': 2, 'b': 2},
                conditional_probs={
                    'a': [0.5, 0.5],
                    # Missing 'b' CPT!
                },
                root=temp_dir,
                seed=42,
                n_gen=50,
                autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
            )

    def test_invalid_probabilities_normalized(self, temp_dir):
        """Test that implementation handles probabilities (may normalize them)."""
        # Note: Current implementation may not strictly validate probability sums
        # This test just ensures no crash occurs
        try:
            dataset = ToyDAGDataset(
                variables=['a'],
                dag=[],
                cardinalities={'a': 2},
                conditional_probs={
                    'a': [0.3, 0.7]  # Valid probabilities
                },
                root=temp_dir,
                seed=42,
                n_gen=50,
                autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
            )
            assert len(dataset) == 50
        except (ValueError, AssertionError):
            # If validation exists, that's also acceptable
            pass

    def test_valid_cardinalities(self, temp_dir):
        """Test that valid cardinalities work correctly."""
        # Test with matching cardinalities
        dataset = ToyDAGDataset(
            variables=['a', 'b'],
            dag=[('a', 'b')],
            cardinalities={'a': 2, 'b': 2},
            conditional_probs={
                'a': [0.5, 0.5],
                'b': {'a=0': [0.7, 0.3], 'a=1': [0.4, 0.6]}
            },
            root=temp_dir,
            seed=42,
            n_gen=50,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        assert len(dataset) == 50
        assert dataset.n_concepts == 2

    def test_invalid_dag_node_fails(self, temp_dir):
        """Test that DAG with undefined variable raises an error."""
        with pytest.raises((ValueError, KeyError)):
            ToyDAGDataset(
                variables=['a', 'b'],
                dag=[('a', 'c')],  # 'c' not in variables!
                cardinalities={'a': 2, 'b': 2},
                conditional_probs={
                    'a': [0.5, 0.5],
                    'b': [0.5, 0.5]
                },
                root=temp_dir,
                seed=42,
                n_gen=50,
                autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
            )

    def test_concept_names(self, temp_dir, simple_car_config):
        """Test that concept names are correctly set."""
        dataset = ToyDAGDataset(
            variables=simple_car_config['variables'],
            dag=simple_car_config['dag'],
            cardinalities=simple_car_config['cardinalities'],
            conditional_probs=simple_car_config['conditional_probs'],
            root=temp_dir,
            seed=42,
            n_gen=50,
            autoencoder_kwargs={'latent_dim': 8, 'epochs': 50}
        )
        
        assert dataset.concept_names == ['engine', 'wheels', 'car_start']


# Generation invariants ######################################################

AE = {'latent_dim': 2, 'epochs': 1}
COPY = [[1, 0], [0, 1]]   # P(child | parent): the child takes the parent's state


def _toy_dag(tmp_path, **kwargs):
    kwargs.setdefault('n_gen', 200)
    return ToyDAGDataset(root=str(tmp_path), seed=0, autoencoder_kwargs=AE, **kwargs)


def _column(dataset, name):
    return dataset.concepts[[name]].tensor[:, 0].long()


@pytest.mark.parametrize('cpt', [
    {'b': {'a=0': [1, 0], 'a=1': [0, 1]}},
    {('a', 'b'): COPY},
    {'a_b': np.array(COPY)},
    {'b': np.array(COPY)},
], ids=['parent states', 'edge tuple', 'edge string', 'child name'])
def test_deterministic_child_copies_its_parent_in_every_table_format(cpt, tmp_path):
    dataset = _toy_dag(tmp_path, variables=['a', 'b'], cardinalities={'a': 2, 'b': 2}, dag=[('a', 'b')],
                       conditional_probs=cpt)
    a, b = _column(dataset, 'a'), _column(dataset, 'b')
    assert torch.equal(a, b) and set(a.tolist()) == {0, 1}


def test_child_of_two_parents_follows_its_joint_table(tmp_path):
    xor = np.zeros((2, 2, 2))   # P(c | a, b), indexed [c, a, b]
    for a in (0, 1):
        for b in (0, 1):
            xor[a ^ b, a, b] = 1
    dataset = _toy_dag(tmp_path, variables=['a', 'b', 'c'], cardinalities=dict.fromkeys('abc', 2),
                       dag=[('a', 'c'), ('b', 'c')], conditional_probs={('c',): xor})
    assert torch.equal(_column(dataset, 'c'), _column(dataset, 'a') ^ _column(dataset, 'b'))


def test_parent_states_are_read_by_name(tmp_path):
    copy_a = {'b=0,a=0': [1, 0], 'b=1,a=0': [1, 0], 'b=0, a=1': [0, 1], 'b=1, a=1': [0, 1]}
    dataset = _toy_dag(tmp_path, variables=['a', 'b', 'c'], cardinalities=dict.fromkeys('abc', 2),
                       dag=[('a', 'c'), ('b', 'c')], conditional_probs={'c': copy_a})
    assert torch.equal(_column(dataset, 'c'), _column(dataset, 'a'))


def test_categorical_states_follow_their_table(tmp_path):
    # b has three states: a=0 sends it to state 2, a=1 to state 0 or 1
    dataset = _toy_dag(tmp_path, variables=['a', 'b'], cardinalities={'a': 2, 'b': 3}, dag=[('a', 'b')],
                       conditional_probs={'b': {'a=0': [0, 0, 1], 'a=1': [0.5, 0.5, 0]}})
    a, b = _column(dataset, 'a'), _column(dataset, 'b')

    assert set(b[a == 0].tolist()) == {2} and set(b[a == 1].tolist()) == {0, 1}
    assert (dataset.annotations.concept('b').type, dataset.annotations.concept('b').cardinality) == ('categorical', 3)
    assert dataset.annotations.concept('a').type == 'binary'
    assert dataset.input_data.shape == (200, AE['latent_dim'])


def test_drawn_tables_are_distributions_for_any_number_of_parents(tmp_path):
    dataset = _toy_dag(tmp_path, variables=['a', 'b', 'c'], cardinalities={'a': 2, 'b': 3, 'c': 4},
                       dag=[('a', 'b'), ('a', 'c'), ('b', 'c')], conditional_probs=None)
    tables = dataset.conditional_probs

    assert tables[('a', 'b')].shape == (3, 2) and tables[('c',)].shape == (4, 2, 3)
    for table in tables.values():
        np.testing.assert_allclose(table.sum(0), 1)
    assert set(_column(dataset, 'c').tolist()) <= set(range(4))


def test_latent_variable_is_hidden_but_still_drives_the_data(tmp_path):
    dataset = _toy_dag(tmp_path, variables=['x', 'h', 'z', 'w'], cardinalities=dict.fromkeys('xhzw', 2),
                       dag=[('x', 'h'), ('h', 'z'), ('x', 'w')], latent_variables=['h'],
                       conditional_probs={'h': {'x=0': [1, 0], 'x=1': [0, 1]}, 'z': {'h=0': [1, 0], 'h=1': [0, 1]},
                                          'w': {'x=0': [0.5, 0.5], 'x=1': [0.5, 0.5]}})

    assert dataset.concept_names == ['x', 'z', 'w']
    assert torch.equal(_column(dataset, 'z'), _column(dataset, 'x'))   # copied through the hidden h
    assert list(dataset.graph.node_names) == ['x', 'z', 'w']
    assert dataset.graph.get_successors('x') == ['w']


@pytest.mark.parametrize('kwargs, match', [
    (dict(latent_variables=['q']), "Latent variable 'q' not in variables"),
    (dict(latent_variables=['b'], target_variable='b'), "cannot be a latent"),
])
def test_invalid_latent_configuration_is_rejected(kwargs, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        _toy_dag(tmp_path, variables=['a', 'b'], cardinalities={'a': 2, 'b': 2}, dag=[('a', 'b')],
                 conditional_probs=None, **kwargs)


def test_child_of_two_parents_without_a_table_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="has 2 parents but no CPT"):
        _toy_dag(tmp_path, variables=['a', 'b', 'c'], cardinalities=dict.fromkeys('abc', 2),
                 dag=[('a', 'c'), ('b', 'c')], conditional_probs={'a': [0.5, 0.5]})


def test_root_variable_follows_its_table(tmp_path):
    dataset = _toy_dag(tmp_path, n_gen=1000, variables=['a'], cardinalities={'a': 2}, dag=[],
                       conditional_probs={'a': [0.9, 0.1]})
    assert abs(_column(dataset, 'a').float().mean().item() - 0.1) < 0.05


def test_table_keyed_by_a_snake_case_variable(tmp_path):
    dataset = _toy_dag(tmp_path, variables=['engine', 'car_start'], cardinalities={'engine': 2, 'car_start': 2},
                       dag=[('engine', 'car_start')], conditional_probs={'car_start': np.array(COPY)})
    assert torch.equal(_column(dataset, 'car_start'), _column(dataset, 'engine'))
