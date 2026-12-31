import torch

from ...base.intervention import InterventionPolicy


class UniformPolicy(InterventionPolicy):
    """
    Uniform intervention policy that assigns equal priority to all concepts.

    This policy returns zeros for all concepts. With ``quantile=1.0`` all the
    selected concepts are intervened on. With a lower ``quantile`` ties are broken
    by position, and the first selected concepts are intervened on.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        x: torch.Tensor,
        *args,
        **kwargs
    ) -> torch.Tensor:
        """
        Generate uniform (zero) intervention scores.

        Args:
            x: Layer output of shape (batch_size, n_concepts).

        Returns:
            torch.Tensor: Zeros tensor of same shape as input.
        """
        return torch.zeros_like(x)
