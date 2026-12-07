"""
Neural network modules for concept-based models.

This module provides neural network components for building concept-based architectures.
"""

# Base classes
from torch_concepts.nn.modules.low.base.graph import BaseGraphLearner
from torch_concepts.nn.modules.high.base.model import BaseModel
from torch_concepts.nn.modules.low.base.layer import (
    ConceptLayer,
    BaseConceptLayer,
)
from torch_concepts.nn.modules.low.base.intervention import (
    InterventionStrategy,
    ConceptInterventionStrategy,
    ModuleInterventionStrategy,
    InterventionPolicy,
)

# LazyConstructor
from .modules.low.lazy import LazyConstructor
from .modules.low.sequential import Sequential

# Priors (root-CPD parametrizations)
from .modules.low.priors import LearnablePrior, FixedPrior, TiedPrior

# Activations (raw layer output -> distribution-parameter domain)
from .modules.low.scales import TrilActivation, GlobalScale
from .modules.mid.activations import DefaultActivation

# Encoders
from .modules.low.encoders.linear import LinearEmbeddingToConcept
from .modules.low.encoders.mlp import MLPEmbeddingToConcept
from .modules.low.encoders.whitening import ConceptWhitening, WhitenedEmbeddingToConcept
from .modules.low.encoders.cav import CAVEmbeddingToConcept

# Predictors
from .modules.low.predictors.call import CallableConceptToConcept
from .modules.low.predictors.hypernet import HyperlinearConceptEmbeddingToConcept
from .modules.low.predictors.linear import LinearConceptToConcept
from .modules.low.predictors.mlp import MLPConceptToConcept
from .modules.low.predictors.rule import (
    DeepConceptReasoningLayer,
    RolesFromEmbedding,
    RuleConceptEmbeddingToConcept,
    RuleMemory,
)
from .modules.low.predictors.selective import SelectiveLinearConceptToConcept
from .modules.low.predictors.mix import MixConceptEmbeddingToConcept, \
    MixConceptEmbeddings

# Dense layers
from .modules.low.dense_layers import Dense, ResidualMLP, MLP, LinearEmbeddingEncoder, MLPEmbeddingEncoder, SelectorEmbeddingEncoder
from .modules.low.sequential import Sequential

# Graph learner
from .modules.low.graph.wanda import WANDAGraphLearner

# Loss functions
from .modules.loss import PyCLoss, ConceptLoss, ConceptSubset, WeightedConceptLoss, \
    DepthWeightedConceptLoss, L1LogitRegularizer, CompositeLoss, \
    MSEReconstructionLoss, KLDivergenceLoss, OrthogonalityLoss, NLLProbLoss

# Training callbacks
from .modules.callbacks import LossWeightWarmup

# Metrics
from .modules.metrics import ConceptMetrics, compute_cace, intervention_curve

# Output containers
from .modules.outputs import InferenceOutput

# Models (high-level)
from .modules.high.models.blackbox import BlackBoxModel
from .modules.high.models.cbm import ConceptBottleneckModel
from .modules.high.models.cem import ConceptEmbeddingModel
from .modules.high.models.cbvae import ConceptBottleneckVAE
from .modules.high.models.cvae import ConditionalVAE
from .modules.high.models.graph_cbm import GraphConceptBottleneckModel
from .modules.high.models.c2bm import CausallyReliableConceptBottleneckModel
from .modules.high.models.cmr import CMRTaskLoss, ConceptMemoryReasoner
from .modules.high.models.dcr import DeepConceptReasoner

# Models (mid-level)
from .modules.mid.factors.factor import ParametricFactor
from .modules.mid.factors.cpd import ParametricCPD
from .modules.mid.factors.potential import ParametricPotential
from .modules.mid.graph.probabilistic_model import ProbabilisticModel
from .modules.mid.graph.bayesian_network import BayesianNetwork
from .modules.mid.graph.markov_network import MarkovNetwork
from .modules.mid.graph.dynamic_bayesian_network import DynamicBayesianNetwork
from .modules.mid.graph.plot import plot_pgm
from .modules.mid.variable import Variable, ConceptVariable, EmbeddingVariable

# Inference (mid-level)
# base
from .modules.mid.inference.base import BaseInference
from .modules.mid.inference.torch.base import TorchBaseInference
from .modules.mid.inference.pyro.base import PyroBaseInference
from .modules.mid.inference.pgmpy.base import PgmpyBaseInference
# torch
from .modules.mid.inference.torch.forward import ForwardInference
from .modules.mid.inference.torch.deterministic import DeterministicInference
from .modules.mid.inference.torch.independent import IndependentInference
from .modules.mid.inference.torch.ancestral import AncestralSamplingInference
from .modules.mid.inference.torch.map_forward import MAPForwardInference
from .modules.mid.inference.torch.rejection import RejectionSampling
from .modules.mid.inference.torch.importance_sampling.importance_sampling import ImportanceSampling
from .modules.mid.inference.torch.importance_sampling.base_proposal import BaseProposal
from .modules.mid.inference.torch.importance_sampling.mutilated_network import MutilatedNetworkProposal
from .modules.mid.inference.torch.belief_propagation import BeliefPropagation
# pgmpy
from .modules.mid.inference.pgmpy.variable_elimination import PgmpyVariableElimination
# pyro
from .modules.mid.inference.pyro.variational import VariationalInference
# any engine on a dynamic Bayesian network
from .modules.mid.inference.unrolled import UnrolledInference

# Intervention module and context manager
from .modules.low.base.intervention import InterventionModule, intervention

# Intervention strategies
from .modules.low.intervention.strategy.ground_truth import GroundTruthIntervention
from .modules.low.intervention.strategy.do import DoIntervention
from .modules.low.intervention.strategy.distribution import DistributionIntervention
from .modules.low.intervention.strategy.positive_weights import PositiveWeightsIntervention

# Intervention policies
from .modules.low.intervention.policy.uniform import UniformPolicy
from .modules.low.intervention.policy.uncertainty import UncertaintyInterventionPolicy
from .modules.low.intervention.policy.random import RandomPolicy
from .modules.low.intervention.policy.gradient import GradientPolicy


__all__ = [
    # Base classes
    "ConceptLayer",
    "BaseGraphLearner",
    "BaseModel",
    "InterventionStrategy",
    "ConceptInterventionStrategy",
    "ModuleInterventionStrategy",
    "InterventionPolicy",

    # Alias for the former name
    "BaseConceptLayer",

    # LazyConstructor
    "LazyConstructor",

    # Priors
    "LearnablePrior",
    "FixedPrior",
    "TiedPrior",

    # Activations
    "TrilActivation",
    "GlobalScale",
    "DefaultActivation",

    # Encoder classes
    "LinearEmbeddingToConcept",
    "MLPEmbeddingToConcept",
    "ConceptWhitening",
    "WhitenedEmbeddingToConcept",
    "CAVEmbeddingToConcept",

    # Predictor classes
    "LinearConceptToConcept",
    "MLPConceptToConcept",
    "SelectiveLinearConceptToConcept",
    "CallableConceptToConcept",
    "HyperlinearConceptEmbeddingToConcept",
    "MixConceptEmbeddingToConcept",
    "MixConceptEmbeddings",
    "RuleMemory",
    "RuleConceptEmbeddingToConcept",
    "RolesFromEmbedding",
    "DeepConceptReasoningLayer",

    # Dense layers
    "Dense",
    "ResidualMLP",
    "MLP",
    "Sequential",
    "LinearEmbeddingEncoder",
    "MLPEmbeddingEncoder",
    "SelectorEmbeddingEncoder",

    # COSMO
    "WANDAGraphLearner",

    # Loss functions
    "PyCLoss",
    "CompositeLoss",
    "ConceptLoss",
    "ConceptSubset",
    "WeightedConceptLoss",
    "DepthWeightedConceptLoss",
    "L1LogitRegularizer",
    "MSEReconstructionLoss",
    "KLDivergenceLoss",
    "OrthogonalityLoss",
    "NLLProbLoss",
    "CMRTaskLoss",

    # Training callbacks
    "LossWeightWarmup",

    # Metrics
    "ConceptMetrics",
    "compute_cace",
    "intervention_curve",

    # Output containers
    "InferenceOutput",

    # Models (high-level)
    "BlackBoxModel",
    "ConceptBottleneckModel",
    "ConceptEmbeddingModel",
    "ConceptBottleneckVAE",
    "ConditionalVAE",
    "ConceptMemoryReasoner",
    "DeepConceptReasoner",
    "GraphConceptBottleneckModel",
    "CausallyReliableConceptBottleneckModel",
    # Models (mid-level)
    "ParametricFactor",
    "ParametricCPD",
    "ParametricPotential",
    "ProbabilisticModel",
    "BayesianNetwork",
    "MarkovNetwork",
    "DynamicBayesianNetwork",
    "plot_pgm",
    "Variable",
    "ConceptVariable",
    "EmbeddingVariable",

    # Inference (mid-level)
    "BaseInference",
    "TorchBaseInference",
    "ForwardInference",
    "DeterministicInference",
    "AncestralSamplingInference",
    "MAPForwardInference",
    "RejectionSampling",
    "IndependentInference",
    "ImportanceSampling",
    "BaseProposal",
    "MutilatedNetworkProposal",
    "BeliefPropagation",
    "PgmpyVariableElimination",
    "PyroBaseInference",
    "PgmpyBaseInference",
    "VariationalInference",
    "UnrolledInference",

    # Interventions
    "InterventionModule",
    "GroundTruthIntervention",
    "DoIntervention",
    "DistributionIntervention",
    "PositiveWeightsIntervention",
    "intervention",

    # Intervention policies
    "UniformPolicy",
    "UncertaintyInterventionPolicy",
    "RandomPolicy",
    "GradientPolicy",
]
