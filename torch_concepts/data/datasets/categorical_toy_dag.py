"""
Toy DAG Dataset Module

This module implements a toy dataset with customizable DAG structure,
conditional probability tables, and autoencoder-based embeddings.
"""
import os
import torch
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Union
from collections import defaultdict

from ...annotations import Annotations
from ..base import ConceptDataset
from ..preprocessing.autoencoder import extract_embs_from_autoencoder
from ...env import DATA_ROOT

logger = logging.getLogger(__name__)


class ToyDAGGenerator:
    """
    Sample synthetic data from a Bayesian network, defined by a directed acyclic
    graph (DAG) and conditional probability tables (CPTs).
    """
    
    def __init__(
        self,
        variables: List[str],
        cardinalities: Dict[str, int],
        dag: List[Tuple[str, str]],
        conditional_probs: Dict[Union[Tuple[str, str], Tuple[str]], np.ndarray],
        seed: int = 42
    ):
        """
        Initialize the toy DAG generator.
        
        Args:
            variables: List of variable names (e.g., ['v1', 'v2', 'v3'])
            cardinalities: Dictionary mapping variable names to their cardinality
                          (e.g., {'v1': 2, 'v2': 3, 'v3': 2})
            dag: List of edges representing the DAG (e.g., [('v1', 'v2'), ('v2', 'v3')])
            conditional_probs: Dictionary of conditional probability tables.
                              For a child with single parent, use key (parent, child) with shape
                              (child_cardinality, parent_cardinality).
                              For a child with multiple parents, use key (child,) with shape
                              (child_cardinality, parent1_cardinality, parent2_cardinality, ...),
                              with the parents in the order of their edges in ``dag``.
                              Each CPT should sum to 1.0 along the first (child) dimension.
                              For a root variable, use key (root,) with shape (root_cardinality,).
                              A root without a table is sampled uniformly.
            seed: Random seed for reproducibility
        """
        self.variables = variables
        self.cardinalities = cardinalities
        self.dag = dag
        self.conditional_probs = conditional_probs
        self.seed = seed
        
        # Build adjacency structure
        self.parents = defaultdict(list)
        self.children = defaultdict(list)
        for parent, child in dag:
            self.parents[child].append(parent)
            self.children[parent].append(child)
        
        # Find root nodes (no parents)
        self.roots = [v for v in variables if not self.parents[v]]
        
        # Topological ordering for sampling
        self.topo_order = self._topological_sort()
        
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    def _topological_sort(self) -> List[str]:
        """Perform topological sort on the DAG."""
        in_degree = {v: len(self.parents[v]) for v in self.variables}
        queue = [v for v in self.variables if in_degree[v] == 0]
        topo_order = []
        
        while queue:
            node = queue.pop(0)
            topo_order.append(node)
            for child in self.children[node]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
        
        return topo_order
    
    def generate_sample(self) -> Dict[str, np.ndarray]:
        """
        Generate a single sample from the DAG.
        
        Returns:
            Dictionary mapping variable names to one-hot encoded values
        """
        sample = {}
        
        for var in self.topo_order:
            cardinality = self.cardinalities[var]
            
            if not self.parents[var]:
                # Root node: from its table if given, else uniformly
                table = self.conditional_probs.get((var,))
                if table is None:
                    value = np.random.randint(0, cardinality)
                else:
                    probs = np.asarray(table, dtype=np.float64)
                    value = np.random.choice(cardinality, p=probs / probs.sum())
            else:
                # Non-root: sample based on conditional probability
                parents = self.parents[var]
                
                # Get parent values
                parent_values = tuple(np.argmax(sample[p]) for p in parents)
                
                # Get conditional probability table
                # The key is either (child,) or, for a single parent, (parent, child)
                if (var,) in self.conditional_probs:
                    # Multi-parent format: key is (child,)
                    cpt = np.asarray(self.conditional_probs[(var,)])
                    # Index: cpt[:, parent1_val, parent2_val, ...]
                    probs = cpt[(slice(None),) + parent_values]
                elif len(parents) == 1:
                    # Single-parent format: key is (parent, child)
                    edge = (parents[0], var)
                    cpt = np.asarray(self.conditional_probs[edge])
                    probs = cpt[:, parent_values[0]]
                else:
                    raise ValueError(
                        f"Variable '{var}' has {len(parents)} parents but no CPT found. "
                        f"Expected key ('{var}',) in conditional_probs."
                    )
                
                # Sample from the conditional distribution
                value = np.random.choice(cardinality, p=probs)
            
            # Store as one-hot encoding
            one_hot = np.zeros(cardinality, dtype=np.float32)
            one_hot[value] = 1.0
            sample[var] = one_hot
        
        return sample
    
    def generate_dataset(self, size: int) -> Dict[str, torch.Tensor]:
        """
        Generate a complete dataset.
        
        Args:
            size: Number of samples to generate
        
        Returns:
            Dictionary mapping variable names to tensors of shape (size, cardinality)
        """
        samples = []
        
        for _ in range(size):
            sample = self.generate_sample()
            samples.append(sample)
        
        # Convert to tensors
        dataset = {}
        for var in self.variables:
            var_data = np.stack([s[var] for s in samples])
            dataset[var] = torch.from_numpy(var_data).float()
        
        return dataset


class ToyDAGDataset(ConceptDataset):
    """
    Dataset class for toy DAG-based synthetic datasets.
    
    This dataset generates synthetic data based on a user-defined Directed Acyclic Graph (DAG)
    and conditional probability tables. It supports:
    - Custom DAG structures
    - Custom conditional probability tables
    - Optional latent variables, which affect the inputs but are not concepts

    The inputs are the embeddings of all sampled variables, computed with an autoencoder.
    
    Args:
        variables: List of all variable names in the DAG.
        cardinalities: Dictionary mapping variable names to their cardinality.
        dag: List of edges representing the DAG structure as (parent, child) tuples.
        conditional_probs: Dictionary of conditional probability tables, as arrays or lists.
                          The accepted entries are:

                          - ``(parent, child)`` or ``"parent_child"``: table of a child with a
                            single parent, of shape (child_cardinality, parent_cardinality).
                          - ``(child,)`` or ``"child"``: table of a child, of shape
                            (child_cardinality, parent1_cardinality, parent2_cardinality, ...).
                          - ``"child": {"parent1=0,parent2=1": probs, ...}``: probabilities of
                            the child states for every combination of parent states.
                          - ``(root,)`` or ``"root"``: probabilities of a variable without
                            parents. If omitted, it is sampled uniformly.

                          The parents must be given in the order of their edges in ``dag``.
                          If None or empty, random tables are drawn with ``seed``.
        root: Root directory to store/load the dataset. If None, defaults to
            ``~/.cache/pyc/toy_dag`` (or ``$PYC_CACHE/toy_dag``).
        seed: Random seed for data generation and autoencoder training.
        n_gen: Total number of samples to generate.
        target_variable: Name of the target variable (optional), kept in the attribute
            ``target_variable``. It does not change the data, and cannot be a latent
            variable.
        latent_variables: List of latent variable names.
        concept_subset: Optional subset of concept labels to use.
        label_descriptions: Optional dict mapping concept names to descriptions.
        autoencoder_kwargs: Keyword arguments of
            :class:`~torch_concepts.data.preprocessing.autoencoder.AutoencoderTrainer`.
    """
    
    cache_keys = ("variables", "cardinalities", "dag", "conditional_probs",
                  "latent_variables", "n_gen", "seed", "autoencoder_kwargs")
    cache_ignore = ("target_variable",)  # does not change the stored data

    def __init__(
        self,
        variables: List[str],
        cardinalities: Dict[str, int],
        dag: List[Tuple[str, str]],
        conditional_probs: Dict[Union[Tuple[str, str], Tuple[str]], Union[np.ndarray, list]],
        root: str = None,
        seed: int = 42,
        n_gen: int = 10000,
        target_variable: Optional[str] = None,
        latent_variables: Optional[List[str]] = None,
        concept_subset: Optional[list] = None,
        label_descriptions: Optional[dict] = None,
        autoencoder_kwargs: Optional[dict] = None,
        **kwargs,
    ):
        self.variables = variables
        self.cardinalities = cardinalities
        self.dag = dag
        self.seed = seed
        self.n_gen = n_gen
        self.target_variable = target_variable
        self.latent_variables = latent_variables if latent_variables is not None else []
        self.autoencoder_kwargs = autoencoder_kwargs if autoencoder_kwargs is not None else {}
        self.label_descriptions = label_descriptions
        
        # Validate latent variables
        for lv in self.latent_variables:
            if lv not in variables:
                raise ValueError(f"Latent variable '{lv}' not in variables list")
        
        # Validate target variable
        if target_variable is not None and target_variable in self.latent_variables:
            raise ValueError(f"Target variable '{target_variable}' cannot be a latent variable")
        
        # Parse conditional probabilities (convert lists to numpy arrays, parse string keys)
        self.conditional_probs = self._parse_conditional_probs(conditional_probs, variables, dag)
        
        # If root is not provided, create a local folder automatically
        if root is None:
            root = os.path.join(DATA_ROOT, 'toy_dag')
            
        self.root = root
        
        # Load or generate data
        embeddings, concepts, annotations, graph = self.load()
        
        # Initialize parent class
        super().__init__(
            input_data=embeddings,
            concepts=concepts,
            annotations=annotations,
            graph=graph,
            concept_names_subset=concept_subset,
        )
    
    def _parse_conditional_probs(
        self, 
        conditional_probs: Dict, 
        variables: List[str], 
        dag: List[Tuple[str, str]]
    ) -> Dict:
        """Convert the conditional probability tables to arrays with tuple keys.

        The accepted formats are described in the class docstring.
        """
        parsed_probs = {}
        
        # Build parent lists for context
        parents_dict = defaultdict(list)
        for parent, child in dag:
            parents_dict[child].append(parent)
        
        if conditional_probs is None or len(conditional_probs) == 0:
            # Generate random CPTs from the seed
            rng = np.random.default_rng(self.seed)
            for child, parents in parents_dict.items():
                child_card = self.cardinalities[child]
                
                if len(parents) == 1:
                    parent = parents[0]
                    parent_card = self.cardinalities[parent]
                    cpt = rng.dirichlet(np.ones(child_card), size=parent_card).T
                    parsed_probs[(parent, child)] = cpt
                else:
                    parent_cards = tuple(self.cardinalities[p] for p in parents)
                    shape = (child_card,) + parent_cards
                    cpt = np.zeros(shape)
                    for idx in np.ndindex(parent_cards):
                        cpt[(slice(None),) + idx] = rng.dirichlet(np.ones(child_card))
                    parsed_probs[(child,)] = cpt
        else:
            # Parse provided CPTs
            for key, value in conditional_probs.items():
                # Explicit parent states
                if isinstance(key, str) and key in variables and isinstance(value, dict):
                    # child: {"parent1=0,parent2=1": [probs], ...}
                    child = key
                    parents = parents_dict[child]
                    child_card = self.cardinalities[child]
                    
                    if len(parents) == 1:
                        # Single parent case
                        parent = parents[0]
                        parent_card = self.cardinalities[parent]
                        cpt = np.zeros((child_card, parent_card), dtype=np.float32)
                        
                        for state_str, probs in value.items():
                            # Parse "parent=0" format
                            parent_val = int(state_str.split('=')[1])
                            probs_array = np.array(probs, dtype=np.float32)
                            cpt[:, parent_val] = probs_array
                        
                        parsed_probs[(parent, child)] = cpt
                    else:
                        # Multiple parents case
                        parent_cards = tuple(self.cardinalities[p] for p in parents)
                        shape = (child_card,) + parent_cards
                        cpt = np.zeros(shape, dtype=np.float32)
                        
                        for state_str, probs in value.items():
                            # Parse "parent1=0,parent2=1,..." format
                            parent_vals = []
                            for assignment in state_str.split(','):
                                var_name, var_val = assignment.split('=')
                                var_val = int(var_val.strip())
                                parent_vals.append(var_val)
                            
                            probs_array = np.array(probs, dtype=np.float32)
                            idx = tuple([slice(None)] + parent_vals)
                            cpt[idx] = probs_array
                        
                        parsed_probs[(child,)] = cpt
                
                elif isinstance(key, str):
                    # A variable's own table "child", or an edge's "parent_child"
                    # (variable names may contain '_' themselves)
                    edges = {f"{parent}_{child}": (parent, child) for parent, child in dag}
                    if key in variables:
                        key = (key,)
                    elif key in edges:
                        key = edges[key]
                    else:
                        raise ValueError(f"conditional_probs: {key!r} is neither a variable "
                                         "nor a 'parent_child' edge of the dag.")
                    
                    # Convert list to numpy array if necessary
                    if isinstance(value, list):
                        value = np.array(value, dtype=np.float32)
                    
                    parsed_probs[key] = value
                else:
                    # Direct tuple key format
                    if isinstance(value, list):
                        value = np.array(value, dtype=np.float32)
                    parsed_probs[key] = value
        
        return parsed_probs
    
    @property
    def raw_filenames(self) -> List[str]:
        """List of raw filenames that must be present to skip downloading."""
        return []  # Synthetic data, no download needed
    
    @property
    def processed_filenames(self) -> List[str]:
        """List of processed filenames that will be created during build step."""
        return [
            f"embeddings_N_{self.n_gen}_seed_{self.seed}.pt",
            f"concepts_N_{self.n_gen}_seed_{self.seed}.h5",
            f"annotations_N_{self.n_gen}_seed_{self.seed}.pt",
            f"graph_N_{self.n_gen}_seed_{self.seed}.h5"
        ]
    
    def download(self):
        """No download needed: the data is generated by :meth:`build`."""
        pass  # No external data to download
    
    def build(self):
        """Sample the data, train the autoencoder and save the results to disk."""
        logger.info(f"Generating toy DAG dataset with {self.n_gen} samples...")
        
        # Create generator
        generator = ToyDAGGenerator(
            variables=self.variables,
            cardinalities=self.cardinalities,
            dag=self.dag,
            conditional_probs=self.conditional_probs,
            seed=self.seed
        )
        
        # Generate data (includes all variables, including latent)
        data = generator.generate_dataset(self.n_gen)
        
        # Convert to DataFrame for autoencoder
        # For binary variables, convert one-hot [1,0] or [0,1] to single value 0 or 1
        data_for_ae = {}
        ae_column_names = []
        for var in self.variables:
            if self.cardinalities[var] == 2:
                # Binary: extract single value (argmax of one-hot)
                data_for_ae[var] = data[var].argmax(dim=1).float().unsqueeze(1)
                ae_column_names.append(var)
            else:
                # Categorical: keep one-hot
                data_for_ae[var] = data[var]
                for i in range(self.cardinalities[var]):
                    ae_column_names.append(f"{var}_{i}")
        
        df = pd.DataFrame(
            torch.cat([data_for_ae[var] for var in self.variables], dim=1).numpy(),
            columns=ae_column_names
        )
        
        # Extract embeddings using autoencoder
        logger.info("Training autoencoder for embedding extraction...")
        embeddings = extract_embs_from_autoencoder(df, self.autoencoder_kwargs, seed=self.seed)
        
        # Create concepts tensor (exclude latent variables): one column per concept,
        # holding its state index (binary and categorical alike)
        non_latent_vars = [v for v in self.variables if v not in self.latent_variables]
        concepts_tensor = torch.cat([data[var].argmax(dim=1).float().unsqueeze(1) for var in non_latent_vars], dim=1)
        concepts = pd.DataFrame(concepts_tensor.numpy(), columns=non_latent_vars)
        
        # Create concept annotations
        concept_names = non_latent_vars

        # Cardinalities: binary (2) -> 1, categorical (K) -> K
        cardinalities = [
            1 if self.cardinalities[var] == 2 else self.cardinalities[var]
            for var in non_latent_vars
        ]
        # all variables are discrete: card==1 -> binary, card>1 -> categorical
        types = ['binary' if card == 1 else 'categorical' for card in cardinalities]

        annotations = Annotations(
            labels=concept_names,
            cardinalities=cardinalities,
            types=types,
        )
        
        # Create graph (adjacency matrix) - include all non-latent variables
        graph = pd.DataFrame(
            0, index=non_latent_vars, columns=non_latent_vars
        )
        for parent, child in self.dag:
            # Only include edges where neither parent nor child is latent
            if parent not in self.latent_variables and child not in self.latent_variables:
                graph.loc[parent, child] = 1
        graph = graph.astype(int)
        
        # Save all components
        logger.info(f"Saving dataset to {self.root_dir}")
        torch.save(embeddings, self.processed_paths[0])
        concepts.to_hdf(self.processed_paths[1], key="concepts", mode="w")
        torch.save(annotations, self.processed_paths[2])
        graph.to_hdf(self.processed_paths[3], key="graph", mode="w")
    
    def load_raw(self):
        """Load the generated dataset from disk."""
        self.maybe_build()
        
        logger.info(f"Loading dataset from {self.root_dir}")
        embeddings = torch.load(self.processed_paths[0], weights_only=False)
        concepts = pd.read_hdf(self.processed_paths[1], "concepts")
        annotations = torch.load(self.processed_paths[2], weights_only=False)
        graph = pd.read_hdf(self.processed_paths[3], "graph")
        
        # Ensure proper column names
        non_latent_vars = [v for v in self.variables if v not in self.latent_variables]
        if list(concepts.columns) != non_latent_vars:
            concepts.columns = non_latent_vars
        
        return embeddings, concepts, annotations, graph
    
    def load(self):
        """Load the dataset (same as load_raw)."""
        embeddings, concepts, annotations, graph = self.load_raw()
        
        # Add any additional preprocessing here if needed
        
        return embeddings, concepts, annotations, graph
