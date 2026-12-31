from abc import ABC, abstractmethod
from typing import Any, Callable

from torch.utils.data import Dataset

from torch_concepts import Annotations

Prompt = str | Callable[..., Any]
LLM = Callable[..., Any]
Parser = Callable[[Any], list[Any]]
Postprocessor = Callable[[list[Any]], list[Any]]


class Generator(ABC):
    """Base class for concept generators.

    A generator returns an :class:`~torch_concepts.Annotations` object, which
    defines the concepts for a dataset.
    """

    @abstractmethod
    def generate(
        self,
        dataset: Dataset | None = None,
        class_names: list[str] | None = None,
        **kwargs: Any,
    ) -> Annotations:
        pass
