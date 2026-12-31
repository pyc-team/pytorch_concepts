"""
Delta (deterministic) distribution implementation.

This module provides a deterministic distribution that always returns a fixed value,
useful for representing deterministic concepts in probabilistic models.
"""
import torch
from torch.distributions import Distribution
from typing import List, Dict, Any, Union, Optional


class Delta(Distribution):
    """
    Delta (Dirac delta) distribution - a deterministic distribution.

    This distribution assigns all probability mass to a single value, which it
    always returns when sampled. It represents deterministic variables in
    probabilistic models.

    Attributes:
        arg_constraints (Dict): Empty dict - no constraints on parameters.
        support (Optional[torch.Tensor]): Support of the distribution (None for Delta).
        has_rsample (bool): Whether reparameterized sampling is supported (False).

    Args:
        value: The deterministic value (list or tensor).
        validate_args: Whether to validate arguments (default: None).

    Properties:
        mean: Returns the deterministic value.

    Examples:
        >>> import torch
        >>> from torch_concepts.distributions import Delta
        >>> dist = Delta(torch.tensor([1.0, 2.0, 3.0]))
        >>> sample = dist.sample()
        >>> print(sample)
        tensor([1., 2., 3.])
        >>> print(dist.mean)
        tensor([1., 2., 3.])
    """
    arg_constraints: Dict[str, Any] = {}
    support: Optional[torch.Tensor] = None
    has_rsample = False

    def __init__(self, value: Union[List[float], torch.Tensor], validate_args=None):
        """
        Initialize a Delta distribution.

        Args:
            value: The fixed value this distribution returns (list or tensor).
            validate_args: Whether to validate arguments (default: None).
        """
        if isinstance(value, list):
            value = torch.tensor(value, dtype=torch.float32)

        # ``batch_shape`` follows the value, as ``Independent`` requires.
        super().__init__(batch_shape=value.shape, validate_args=validate_args)
        self._value = value.clone()

    @property
    def mean(self):
        """
        Return the mean of the distribution.

        For a Delta distribution, the mean is the deterministic value itself.

        Returns:
            torch.Tensor: The deterministic value.
        """
        return self._value

    def sample(self, sample_shape=torch.Size()):
        """
        Generate a sample from the distribution.

        For a Delta distribution, always returns the deterministic value.

        Args:
            sample_shape: Shape of the draws, all equal to the value.

        Returns:
            torch.Tensor: The deterministic value, of shape
                ``(*sample_shape, *value.shape)``.
        """
        return self._value.expand(self._extended_shape(sample_shape))

    def rsample(self, sample_shape=torch.Size()):
        """
        Generate a reparameterized sample from the distribution.

        For a Delta distribution, this is the same as sample().

        Args:
            sample_shape: Shape of the draws, all equal to the value.

        Returns:
            torch.Tensor: The deterministic value, of shape
                ``(*sample_shape, *value.shape)``.
        """
        return self._value.expand(self._extended_shape(sample_shape))

    def log_prob(self, value):
        """
        Calculate the log probability of a value.

        This implementation returns 0 for any value. In theory, the log
        probability is +inf at the deterministic value and -inf elsewhere.

        Args:
            value: Value to compute log probability for.

        Returns:
            torch.Tensor: Log probability (zeros).
        """
        # Drop the event dims, keeping the batch dims. ``shape[:-n]`` would drop
        # them all when ``event_shape`` is empty.
        return value.new_zeros(value.shape[: value.ndim - len(self.event_shape)])

    def __repr__(self):
        """
        Return string representation of the distribution.

        Returns:
            str: String representation showing the value shape.
        """
        return f"Delta(value_shape={self._value.shape})"
