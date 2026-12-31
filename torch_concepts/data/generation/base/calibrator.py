from abc import ABC, abstractmethod

from torch_concepts.tensor import AnnotatedTensor


class Calibrator(ABC):
    """Base class for calibrators, which map raw annotation scores to another
    scale, such as probabilities."""

    @abstractmethod
    def calibrate(self, scores: AnnotatedTensor) -> AnnotatedTensor:
        """Return calibrated scores with the same shape and annotation."""
