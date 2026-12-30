"""
WANDA graph learner for discovering concept relationships.

This module implements the WANDA graph
learning algorithm for discovering relations among concepts.
"""
import math
from typing import List

import torch

from ..base.graph import BaseGraphLearner


class WANDAGraphLearner(BaseGraphLearner):
    """
    WANDA Graph Learner for concept structure discovery. Adapted from COSMO.

    WANDA learns a directed acyclic graph (DAG) structure by assigning a learnable
    priority to each concept. An edge goes from concept ``i`` to concept ``j`` if the
    priority of ``j`` exceeds the priority of ``i`` by more than a threshold. With hard
    thresholding and a non-negative threshold, the graph is acyclic by construction.

    Attributes:
        np_params (nn.Parameter): Learnable priority values for each concept.
        priority_var (float): Standard deviation of the initial priorities, equal
            to the ``priority_var`` argument divided by ``sqrt(2)``.
        threshold (torch.Tensor): Fixed threshold for edge creation (not learnable),
            one value per target concept.
        hard_threshold (bool): Whether the adjacency matrix is thresholded.

    Args:
        row_labels: List of concept names for graph rows.
        col_labels: List of concept names for graph columns.
        priority_var: Standard deviation of the difference between two initial
            priorities (default: 1.0).
        hard_threshold: If True (default), the adjacency matrix is binary, and gradients
            reach the priorities with a straight-through estimator. If False, it contains
            the priority differences, without thresholding.
        threshold_init: Value of the threshold (default: 0.0).
        eps: Entries of the binary matrix smaller than this value are set to zero
            (default: 1e-12).

    Example:
        >>> import torch
        >>> from torch_concepts.nn import WANDAGraphLearner
        >>>
        >>> # Create WANDA learner for 5 concepts
        >>> concepts = ['c1', 'c2', 'c3', 'c4', 'c5']
        >>> wanda = WANDAGraphLearner(
        ...     row_labels=concepts,
        ...     col_labels=concepts,
        ...     priority_var=1.0,
        ...     hard_threshold=True,
        ...     threshold_init=0.5
        ... )
        >>>
        >>> # Get current graph estimate
        >>> adj_matrix = wanda.weighted_adj
        >>> print(adj_matrix.shape)
        torch.Size([5, 5])

    References:
        Massidda et al. "Constraint-Free Structure Learning with Smooth Acyclic
        Orientations". https://arxiv.org/abs/2309.08406
    """
    def __init__(
            self,
            row_labels: List[str],
            col_labels: List[str],
            priority_var: float = 1.0,
            hard_threshold: bool = True,
            threshold_init: float = 0.0,
            eps: float = 1e-12,
    ):
        """
        Initialize the WANDA graph learner.

        Args:
            row_labels: List of concept names for graph rows.
            col_labels: List of concept names for graph columns.
            priority_var: Standard deviation of the difference between two initial
                priorities (default: 1.0).
            hard_threshold: Use hard thresholding for edges (default: True).
            threshold_init: Value of the threshold (default: 0.0).
            eps: Small epsilon value for numerical stability (default: 1e-12).
        """
        super(WANDAGraphLearner, self).__init__(row_labels, col_labels)

        # define COSMO parameters
        self.np_params = torch.nn.Parameter(torch.zeros((self.n_labels, 1)))
        self.priority_var = priority_var / math.sqrt(2)

        # Register threshold as a buffer (not a parameter) so it's not learnable
        self.register_buffer('threshold', torch.full((self.n_labels,), threshold_init))

        self.eps = eps
        self.hard_threshold = hard_threshold
        self._reset_parameters()

    def _reset_parameters(self):
        """
        Reset learnable parameters to initial values.

        Initializes priority parameters with normal distribution.
        """
        torch.nn.init.normal_(self.np_params, std=self.priority_var)

    @property
    def weighted_adj(self) -> torch.Tensor:
        """
        Compute the weighted adjacency matrix from learned priorities.

        With ``hard_threshold=True``, entry ``(i, j)`` is 1 if
        ``priority[j] > priority[i] + threshold[j]``, and 0 otherwise. The diagonal is
        zero (no self-loops) for a non-negative threshold. With ``hard_threshold=False``,
        entry ``(i, j)`` is ``priority[j] - priority[i]``.

        Returns:
            torch.Tensor: Weighted adjacency matrix of shape (n_labels, n_labels).
        """
        n_nodes = self.np_params.shape[0]

        # Difference Matrix
        dif_mat = self.np_params.T - self.np_params

        orient_mat = dif_mat

        # Remove the diagonal
        orient_mat = orient_mat * (1 - torch.eye(n_nodes).to(orient_mat.device))

        # Hard Thresholding
        if self.hard_threshold:
            # Compute the hard orientation
            hard_orient_mat = dif_mat > self.threshold
            hard_orient_mat = hard_orient_mat.float()

            # Straight-through estimator: binary values, gradient of the differences
            zero_mat = torch.zeros_like(orient_mat)
            masked_mat = torch.where(hard_orient_mat.abs() < self.eps, zero_mat, hard_orient_mat)
            orient_mat = orient_mat + (masked_mat - orient_mat).detach()

        return orient_mat
