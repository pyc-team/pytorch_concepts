from torch_concepts.data.generation.base.calibrator import Calibrator
from torch_concepts.tensor import AnnotatedTensor


class SigmoidCalibrator(Calibrator):
    """Map raw annotation scores to ``sigmoid(scale * scores + bias)``.

    The scores can first be normalized in two ways, applied in this order:

    - ``center=True`` subtracts from the scores of each sample their mean over the
      concepts. This removes an offset shared by all concepts of a sample, as found
      in raw CLIP similarities. With few, related concepts it also removes the
      signal they share.
    - ``standardize=True`` rescales the scores of each concept to zero mean and unit
      variance over the samples. Concepts whose raw scores have different baselines,
      as with CLIP similarities, then become comparable.

    Examples
    --------
    >>> import torch
    >>> from torch_concepts import Annotations
    >>> from torch_concepts.tensor import AnnotatedTensor
    >>> scores = AnnotatedTensor(
    ...     torch.tensor([[-1.0], [0.0], [1.0]]),
    ...     Annotations(labels=["is_red"]),
    ...     axis=-1,
    ... )
    >>> calibrated = SigmoidCalibrator(scale=2.0).calibrate(scores)
    >>> torch.testing.assert_close(
    ...     calibrated.tensor,
    ...     torch.sigmoid(torch.tensor([[-2.0], [0.0], [2.0]])),
    ... )
    >>> calibrated.annotations.labels
    ['is_red']
    """

    def __init__(
        self,
        scale: float = 1.0,
        bias: float = 0.0,
        standardize: bool = False,
        center: bool = False,
    ):
        self.scale = scale
        self.bias = bias
        self.standardize = standardize
        self.center = center

    def calibrate(self, scores: AnnotatedTensor) -> AnnotatedTensor:
        if self.center:
            scores = scores - scores.tensor.mean(scores.axis, keepdim=True)
        if self.standardize:
            # Statistics per concept: reduce over every dim but the concept axis.
            values = scores.tensor
            dims = [d for d in range(values.dim()) if d != scores.axis % values.dim()]
            std = values.std(dims, keepdim=True, correction=0).clamp_min(1e-12)
            scores = (scores - values.mean(dims, keepdim=True)) / std
        return (scores * self.scale + self.bias).sigmoid()
