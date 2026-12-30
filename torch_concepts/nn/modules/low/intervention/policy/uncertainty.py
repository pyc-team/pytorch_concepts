import torch

from ...base.intervention import InterventionPolicy


class UncertaintyInterventionPolicy(InterventionPolicy):
    """
    Uncertainty-based intervention policy.

    Scores each concept by the distance of its value from a maximum uncertainty
    point. The concepts closest to this point are the most uncertain and are
    intervened on first.

    Attributes:
        max_uncertainty_point (float): The point where uncertainty is maximum.

    Args:
        max_uncertainty_point: The value representing maximum uncertainty (default: 0.0).
            Use 0.0 if the layer outputs logits and 0.5 if it outputs probabilities.
    """

    def __init__(
        self,
        max_uncertainty_point: float = 0.0,
    ):
        super().__init__()
        self.max_uncertainty_point = max_uncertainty_point

    def forward(
        self,
        x: torch.Tensor,
        *args,
        **kwargs
    ) -> torch.Tensor:
        """
        Compute certainty scores as distance from maximum uncertainty point.

        Args:
            x: Layer output of shape (batch_size, n_concepts).

        Returns:
            torch.Tensor: Distance from max uncertainty point, of same shape as input.
                Higher values indicate higher certainty.
        """
        return (x - self.max_uncertainty_point).abs()
