Mid-Level API
=============

Random variables, factors, probabilistic models and inference engines. See the
:doc:`Mid-Level user guide </guides/using_mid_level>` for explanations and examples; the docstrings
of each class below document their parameters and behaviour.

.. warning::

   This API is still under development and interfaces might change in future releases.

Variables
---------

.. currentmodule:: torch_concepts

.. autosummary::
   :toctree: generated
   :nosignatures:

   Variable
   ConceptVariable
   EmbeddingVariable

Factors
-------

.. currentmodule:: torch_concepts.nn

.. autosummary::
   :toctree: generated
   :nosignatures:

   ParametricFactor
   ParametricCPD
   ParametricPotential

Activations
-----------

A CPD applies no activation to the output of its parametrization modules, which must
be a valid value of the corresponding parameter. ``DefaultActivation`` provides the
standard activation for a given variable type and parameter.

.. autosummary::
   :toctree: generated
   :nosignatures:

   DefaultActivation

Probabilistic Models
--------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ProbabilisticModel
   BayesianNetwork
   MarkovNetwork
   DynamicBayesianNetwork
   plot_pgm

Inference
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ForwardInference
   DeterministicInference
   IndependentInference
   AncestralSamplingInference
   MAPForwardInference
   BeliefPropagation
   PgmpyVariableElimination
   RejectionSampling
   ImportanceSampling
   VariationalInference
   UnrolledInference
   BaseProposal
   MutilatedNetworkProposal

Base Classes
------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   BaseInference
   TorchBaseInference
   PyroBaseInference
   PgmpyBaseInference
