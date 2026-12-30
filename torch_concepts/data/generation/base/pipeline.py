from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any, Callable, Literal, Sequence

from torch.utils.data import Dataset, Subset

from torch_concepts import Annotations
from torch_concepts.tensor import AnnotatedTensor
from torch_concepts.data.generation.base.filter_annotator import FilterAnnotator
from torch_concepts.data.generation.base.annotator import Annotator
from torch_concepts.data.generation.base.calibrator import Calibrator
from torch_concepts.data.generation.base.generator import Generator
from torch_concepts.data.generation.base.filter_generator import FilterGenerator
from torch_concepts.data.generation.filters import DeduplicateConcepts

# merged: merge the concepts of all generators, then send them to all annotators.
# cartesian: send the concepts of each generator to all annotators.
# zip: send the concepts of each generator to the corresponding annotator.
RoutingMode = Literal["merged", "cartesian", "zip"]


DEFAULT_GENERATOR_FILTER = DeduplicateConcepts()


class ConceptGenerationPipeline:
    """Compose concept generation, annotation, calibration, and filtering.

    A generator defines a set of concepts for a dataset and returns them as an
    :class:`~torch_concepts.Annotations` object. An annotator assigns a value of
    each of these concepts to each sample.

    Calling the pipeline with only ``dataset`` generates concepts and annotates
    every sample of that dataset. ``generation_indices`` gives the generators the
    indices of the samples they should use, together with the complete dataset.
    The samples to annotate can be selected with either ``annotation_indices``
    (named subsets of ``dataset``) or ``annotation_datasets`` (named datasets).

    Routing controls which generated concepts are sent to each annotator:

    - ``"merged"`` concatenates the concepts of all generators, applies the
      generator filter once, and sends the result to every annotator. One
      output is produced per annotator.
    - ``"cartesian"`` applies the generator filter to the concepts of each
      generator separately and sends each filtered set to every annotator. One
      output is produced for each generator-annotator pair.
    - ``"zip"`` applies the generator filter to the concepts of each generator
      separately and pairs generators and annotators in the given order. It
      requires equal numbers of generators and annotators.

    Every output then passes through the same optional processing stages in this
    order: ``raw_annotation_filter``, ``calibrator``, and
    ``calibrated_annotation_filter``. The ``aggregator``, if given, runs after
    these stages.

    The outputs are returned as a dictionary. Generators and annotators are named
    by their non-empty ``name`` attribute, or by their class name otherwise, and
    repeated names receive the suffixes ``_1``, ``_2``, and so on. With merged
    routing, the keys are the annotator names. With cartesian or zip routing, they
    are ``"<generator>_<annotator>"``. The output of the aggregator is stored under
    ``"aggregated"`` (with a numeric suffix if that name is already used). When
    named subsets or datasets are annotated, their name is prefixed to every key,
    as in ``"train_aggregated"``.

    Parameters
    ----------
    generators : Generator or sequence of Generator
        Generators that define the concepts.
    annotators : Annotator or sequence of Annotator
        Annotators that produce raw concept scores.
    generator_filter : FilterGenerator, optional
        Filter applied to the generated concepts before annotation. Defaults
        to :class:`DeduplicateConcepts`. Pass ``None`` to disable it.
    raw_annotation_filter : FilterAnnotator, optional
        Sample-level filter applied to each raw annotation tensor.
    calibrator : Calibrator, optional
        Transformation applied after raw annotation filtering.
    calibrated_annotation_filter : FilterAnnotator, optional
        Sample-level filter applied after optional calibration. If no
        calibrator is configured, it receives the raw-filtered scores.
    aggregator : callable, optional
        Function that receives the dictionary of processed annotator outputs and
        returns one AnnotatedTensor with the same annotations. Supported only with
        merged routing.
    routing : {'merged', 'cartesian', 'zip'}, default='merged'
        Routing mode used to combine generators and annotators, as described
        above.
    name : str, optional
        Name of the pipeline. If None, the class name is used.

    Examples
    --------
    Generate visual concepts for an existing image ``dataset``, score them
    with two CLIP models, and average the filtered, calibrated scores.

    .. code-block:: python

        import torch
        from torch_concepts import AnnotatedTensor
        from torch_concepts.data.generation.base.pipeline import (
            ConceptGenerationPipeline,
        )
        from torch_concepts.data.generation.annotators import CLIPAnnotator
        from torch_concepts.data.generation.calibrators import SigmoidCalibrator
        from torch_concepts.data.generation.filters import (
            DeduplicateConcepts,
            ThresholdAnnotationFilter,
        )
        from torch_concepts.data.generation.generators import (
            LiteLLMBackend,
            LLMConceptGenerator,
        )

        def average_scores(outputs):
            values = list(outputs.values())
            return AnnotatedTensor(
                torch.stack([value.tensor for value in values]).mean(dim=0),
                values[0].annotations,
                axis=-1,
            )

        pipeline = ConceptGenerationPipeline(
            generators=LLMConceptGenerator(
                llm=LiteLLMBackend(model="openai/gpt-4o"),
                prompt=(
                    "List 12 visible binary attributes useful for distinguishing "
                    "{class_names}. Return one attribute per line."
                ),
            ),
            annotators=[
                CLIPAnnotator(model_name="openai/clip-vit-base-patch32"),
                CLIPAnnotator(model_name="openai/clip-vit-base-patch16"),
            ],
            generator_filter=DeduplicateConcepts(),
            raw_annotation_filter=ThresholdAnnotationFilter(threshold=0.2),
            calibrator=SigmoidCalibrator(scale=10.0, bias=-2.5),
            calibrated_annotation_filter=ThresholdAnnotationFilter(threshold=0.5),
            aggregator=average_scores,
            routing="merged",
        )
        outputs = pipeline(dataset, class_names=["sparrow", "robin", "crow"])
        concepts = outputs["aggregated"]
    """

    def __init__(
        self,
        generators: Generator | Sequence[Generator],
        annotators: Annotator | Sequence[Annotator],
        generator_filter: FilterGenerator | None = DEFAULT_GENERATOR_FILTER,
        raw_annotation_filter: FilterAnnotator | None = None,
        calibrator: Calibrator | None = None,
        calibrated_annotation_filter: FilterAnnotator | None = None,
        aggregator: Callable[
            [dict[str, AnnotatedTensor]],
            AnnotatedTensor,
        ] | None = None,
        routing: RoutingMode = "merged",
        name: str | None = None,
    ):
        if routing not in {"merged", "cartesian", "zip"}:
            raise ValueError(
                "routing must be one of: 'merged', 'cartesian', or 'zip'."
            )

        self.generators = self._as_list(generators, Generator, "generators")
        self.annotators = self._as_list(annotators, Annotator, "annotators")
        if not self.generators:
            raise ValueError("At least one concept generator is required.")
        if not self.annotators:
            raise ValueError("At least one annotator is required.")
        if routing == "zip" and len(self.generators) != len(self.annotators):
            raise ValueError(
                "routing='zip' requires the same number of generators and annotators."
            )
        if aggregator is not None and routing != "merged":
            raise ValueError(
                "aggregator is only supported with routing='merged'."
            )
        if generator_filter is not None and not isinstance(
            generator_filter,
            FilterGenerator,
        ):
            raise TypeError(
                "generator_filter must be a FilterGenerator or None."
            )
        if raw_annotation_filter is not None and not isinstance(
            raw_annotation_filter,
            FilterAnnotator,
        ):
            raise TypeError(
                "raw_annotation_filter must be a FilterAnnotator or None."
            )
        if calibrator is not None and not isinstance(calibrator, Calibrator):
            raise TypeError("calibrator must be a Calibrator or None.")
        if calibrated_annotation_filter is not None and not isinstance(
            calibrated_annotation_filter,
            FilterAnnotator,
        ):
            raise TypeError(
                "calibrated_annotation_filter must be a FilterAnnotator "
                "or None."
            )

        self.generator_filter = generator_filter
        self.raw_annotation_filter = raw_annotation_filter
        self.calibrator = calibrator
        self.calibrated_annotation_filter = calibrated_annotation_filter
        self.aggregator = aggregator
        self.routing = routing
        self.name = name or self.__class__.__name__

    def __call__(
        self,
        dataset: Dataset,
        class_names: list[str] | None = None,
        generation_indices: Sequence[int] | None = None,
        annotation_datasets: Mapping[str, Dataset] | None = None,
        annotation_indices: Mapping[str, Sequence[int]] | None = None,
        **kwargs: Any,
    ) -> dict[str, AnnotatedTensor]:
        """Generate concepts and annotate the selected samples.

        ``generation_indices`` selects the samples used to generate the concepts.
        ``annotation_indices`` or ``annotation_datasets`` select the samples to
        annotate. For example, with the training indices as ``generation_indices``
        and no annotation selection, the concepts are generated from the training
        data and the outputs cover the complete dataset.

        Use ``annotation_indices`` to obtain separate outputs for splits given as
        indices of ``dataset``, and ``annotation_datasets`` for splits given as
        separate datasets. The two cannot be combined.

        The output tensors are two-dimensional. Concepts that vary over time or
        over other axes are not supported.

        Parameters
        ----------
        dataset : Dataset
            Dataset passed to the concept generators. It is also the dataset to
            annotate, unless ``annotation_datasets`` is given.
        class_names : list[str], optional
            Names of the task classes, such as ``["cat", "dog"]``, passed to
            the concept generators, which can include them in their prompts.
        generation_indices : sequence of int, optional
            Indices of the samples to generate concepts from, passed to the
            generators as the ``indices`` keyword argument.
        annotation_datasets : mapping of str to Dataset, optional
            Named datasets to annotate with the concepts generated from
            ``dataset``. Output keys are prefixed with each name, e.g.
            ``"train_CLIPAnnotator"`` and ``"val_CLIPAnnotator"``.
        annotation_indices : mapping of str to sequence of int, optional
            Named subsets of ``dataset`` to annotate, given by their indices.
            Output keys are prefixed as for ``annotation_datasets``.
        **kwargs
            Additional keyword arguments passed to generators and annotators.

        Returns
        -------
        dict[str, AnnotatedTensor]
            Concept values, with one row per annotated sample. The keys are
            described in the class docstring.

        Examples
        --------
        With the pipeline of the class example, annotate the training and
        validation samples with the same generated concepts.

        .. code-block:: python

            # ``pipeline`` and ``dataset`` are those of the class example;
            # ``train_indices`` and ``val_indices`` are lists of row indices.
            outputs = pipeline(
                dataset,
                class_names=["sparrow", "robin", "crow"],
                annotation_indices={"train": train_indices, "val": val_indices},
            )
            train_concepts = outputs["train_aggregated"]
            val_concepts = outputs["val_aggregated"]
        """
        datasets_to_annotate, prefix_outputs = self._annotation_dataset_map(
            dataset,
            annotation_datasets,
            annotation_indices,
        )
        generator_names = self._component_names(self.generators)
        annotator_names = self._component_names(self.annotators)
        generation_kwargs = dict(kwargs)
        if generation_indices is not None:
            generation_kwargs["indices"] = generation_indices
        concepts = {
            generator_name: generator.generate(
                dataset=dataset,
                class_names=class_names,
                **generation_kwargs,
            )
            for generator_name, generator in zip(generator_names, self.generators)
        }

        values: dict[str, AnnotatedTensor] = {}
        for dataset_name, annotation_dataset in datasets_to_annotate.items():
            dataset_values = self._annotate_dataset(
                concepts=concepts,
                generator_names=generator_names,
                annotator_names=annotator_names,
                dataset=annotation_dataset,
                kwargs=kwargs,
            )
            for name, concept_values in dataset_values.items():
                output_name = (
                    f"{dataset_name}_{name}" if prefix_outputs else name
                )
                self._insert_result(
                    values,
                    output_name,
                    concept_values,
                    annotation_dataset,
                )

        return values

    def _annotate_dataset(
        self,
        concepts: dict[str, Annotations],
        generator_names: list[str],
        annotator_names: list[str],
        dataset: Dataset,
        kwargs: dict[str, Any],
    ) -> dict[str, AnnotatedTensor]:
        """Annotate one dataset using the configured routing strategy.

        The method constructs each route selected by ``self.routing``, invokes
        the corresponding annotator, runs the annotation post-processing
        stages, and records each tensor together with its concept axis. With
        merged routing, the optional aggregator is invoked after all annotator
        routes have been processed.

        Parameters
        ----------
        concepts : dict[str, Annotations]
            Generated concept axes keyed by their unique generator names.
        generator_names : list[str]
            Unique names in the same order as ``self.generators``.
        annotator_names : list[str]
            Unique names in the same order as ``self.annotators``.
        dataset : Dataset
            Dataset whose samples are passed to annotators.
        kwargs : dict[str, Any]
            Additional keyword arguments forwarded to annotators.

        Returns
        -------
        dict[str, AnnotatedTensor]
            Processed annotation tensors keyed by route name. Each tensor
            carries its corresponding concept axis.
        """
        values: dict[str, AnnotatedTensor] = {}
        if self.routing == "merged":
            merged = self._merge_concept_axes(concepts)
            merged = self._filter_concepts(merged)
            for annotator_name, annotator in zip(annotator_names, self.annotators):
                concept_values = annotator.annotate(dataset, merged, **kwargs)
                concept_values = self._process_annotation_values(
                    concept_values,
                    merged,
                    dataset,
                    annotator_name,
                )
                self._insert_result(
                    values,
                    annotator_name,
                    concept_values,
                    dataset,
                )
        elif self.routing == "cartesian":
            for generator_name, annotations in concepts.items():
                annotations = self._filter_concepts(annotations)
                for annotator_name, annotator in zip(
                    annotator_names, self.annotators
                ):
                    route_name = f"{generator_name}_{annotator_name}"
                    concept_values = annotator.annotate(
                        dataset, annotations, **kwargs
                    )
                    concept_values = self._process_annotation_values(
                        concept_values,
                        annotations,
                        dataset,
                        route_name,
                    )
                    self._insert_result(
                        values,
                        route_name,
                        concept_values,
                        dataset,
                    )
        else:
            for generator_name, annotations, annotator_name, annotator in zip(
                generator_names,
                concepts.values(),
                annotator_names,
                self.annotators,
            ):
                annotations = self._filter_concepts(annotations)
                route_name = f"{generator_name}_{annotator_name}"
                concept_values = annotator.annotate(
                    dataset, annotations, **kwargs
                )
                concept_values = self._process_annotation_values(
                    concept_values,
                    annotations,
                    dataset,
                    route_name,
                )
                self._insert_result(
                    values,
                    route_name,
                    concept_values,
                    dataset,
                )

        if self.aggregator is not None:
            aggregate_annotations = self._common_annotations(values)
            aggregate_values = self.aggregator(values)
            aggregate_name = self._unique_name("aggregated", values)
            self._insert_result(
                values,
                aggregate_name,
                aggregate_values,
                dataset,
                unique=False,
                expected_annotations=aggregate_annotations,
            )

        return values

    @staticmethod
    def _merge_concept_axes(concepts: dict[str, Annotations]) -> Annotations:
        """Concatenate generated concept axes into one annotation definition.

        Labels, state names, cardinalities, and types retain dictionary
        insertion order. The returned axis is marked as a concept space when
        at least one input axis is a concept space.

        Parameters
        ----------
        concepts : dict[str, Annotations]
            Concept axes keyed in generator order.

        Returns
        -------
        Annotations
            A new annotation definition containing every input concept axis.
        """
        labels: list[str] = []
        states: list[list[str]] = []
        cardinalities: list[int] = []
        types: list[str] = []
        concept_space = False

        for axis in concepts.values():
            labels.extend(axis.labels)
            states.extend([list(state_names) for state_names in axis.states])
            cardinalities.extend(axis.cardinalities)
            types.extend(axis.types)
            concept_space = concept_space or axis.concept_space

        return Annotations(
            labels=labels,
            states=states,
            cardinalities=cardinalities,
            types=types,
            concept_space=concept_space,
        )

    def _filter_concepts(self, concepts: Annotations) -> Annotations:
        """Apply the configured generator filter to a concept axis.

        Parameters
        ----------
        concepts : Annotations
            Generated concept axis to filter.

        Returns
        -------
        Annotations
            The filtered concept axis, or the original object when generator
            filtering is disabled.

        Raises
        ------
        TypeError
            If the filter does not return an Annotations object.
        ValueError
            If the filter does more than remove or reorder concept definitions.
        """
        if self.generator_filter is None:
            return concepts
        definitions = Counter(zip(
            concepts.labels,
            map(tuple, concepts.states),
            concepts.cardinalities,
            concepts.types,
        ))
        filtered = self.generator_filter.filter(concepts)
        if not isinstance(filtered, Annotations):
            raise TypeError("FilterGenerator.filter must return an Annotations.")
        filtered_definitions = Counter(zip(
            filtered.labels,
            map(tuple, filtered.states),
            filtered.cardinalities,
            filtered.types,
        ))
        if (
            filtered.concept_space != concepts.concept_space
            or filtered_definitions - definitions
        ):
            raise ValueError(
                "Generator filters may only remove or reorder generated "
                "concept definitions."
            )
        return filtered

    def _process_annotation_values(
        self,
        values: AnnotatedTensor,
        concepts: Annotations,
        dataset: Dataset,
        route_name: str,
    ) -> AnnotatedTensor:
        """Validate and post-process one annotator output tensor.

        The raw tensor is first checked against the dataset and concept axis.
        Enabled stages then run in this order: raw annotation filter,
        calibrator, and calibrated annotation filter. Every stage receives the
        current annotated tensor and must preserve its shape and metadata.

        Parameters
        ----------
        values : AnnotatedTensor
            Raw annotation scores with shape ``(samples, concept_outputs)``.
        concepts : Annotations
            Concept axis describing the tensor's second dimension.
        dataset : Dataset
            Annotated dataset, used to validate the sample dimension.
        route_name : str
            Route identifier included in validation error messages.

        Returns
        -------
        AnnotatedTensor
            Scores after all configured post-processing stages.

        Raises
        ------
        TypeError
            If the raw values or a stage result is not an AnnotatedTensor.
        ValueError
            If the raw values do not match the dataset or the concepts, or a
            processing stage changes the tensor shape or the annotations.
        """
        self._validate_value(route_name, values, concepts, dataset)
        stages = (
            (
                "raw_annotation_filter",
                self.raw_annotation_filter,
                "filter",
            ),
            ("calibrator", self.calibrator, "calibrate"),
            (
                "calibrated_annotation_filter",
                self.calibrated_annotation_filter,
                "filter",
            ),
        )
        for stage_name, stage, method_name in stages:
            if stage is None:
                continue
            processed = getattr(stage, method_name)(values)
            if not isinstance(processed, AnnotatedTensor):
                raise TypeError(
                    f"{stage_name} must return an AnnotatedTensor; "
                    f"got {type(processed).__name__}."
                )
            if processed.shape != values.shape:
                raise ValueError(
                    f"{stage_name} must preserve annotation tensor shape; "
                    f"got {tuple(processed.shape)} instead of "
                    f"{tuple(values.shape)}."
                )
            if not self._annotations_match(
                processed.annotations,
                values.annotations,
            ):
                raise ValueError(
                    f"{stage_name} must preserve the annotation metadata."
                )
            values = processed
        return values

    @staticmethod
    def _annotation_dataset_map(
        default_dataset: Dataset,
        annotation_datasets: Mapping[str, Dataset] | None,
        annotation_indices: Mapping[str, Sequence[int]] | None = None,
    ) -> tuple[dict[str, Dataset], bool]:
        """Resolve and validate the datasets that should be annotated.

        When no explicit mapping is supplied, the generation dataset is
        returned under an empty name and output prefixing is disabled. Named
        datasets are retained directly, while named index sequences become
        temporary subsets of the default dataset.

        Parameters
        ----------
        default_dataset : Dataset
            Generation dataset used as the annotation fallback.
        annotation_datasets : mapping of str to Dataset, optional
            Explicitly named datasets to annotate.
        annotation_indices : mapping of str to sequence of int, optional
            Explicitly named row selections from ``default_dataset``.

        Returns
        -------
        datasets, prefix_outputs : tuple[dict[str, Dataset], bool]
            The resolved dataset mapping and whether its names should prefix
            output keys.

        Raises
        ------
        TypeError
            If the supplied value is not a mapping or a mapping value is not a
            dataset.
        ValueError
            If both target forms are supplied, or if a mapping is empty or
            contains an empty or non-string name.
        """
        if annotation_datasets is not None and annotation_indices is not None:
            raise ValueError(
                "annotation_datasets and annotation_indices are mutually exclusive."
            )
        if annotation_datasets is None and annotation_indices is None:
            return {"": default_dataset}, False

        if annotation_indices is not None:
            if not isinstance(annotation_indices, Mapping):
                raise TypeError(
                    "annotation_indices must be a mapping of names to index "
                    "sequences."
                )
            if not annotation_indices:
                raise ValueError("annotation_indices must not be empty.")

            subsets: dict[str, Dataset] = {}
            for name, indices in annotation_indices.items():
                if not isinstance(name, str) or not name:
                    raise ValueError(
                        "annotation_indices keys must be non-empty strings."
                    )
                if not isinstance(indices, Sequence) or isinstance(
                    indices, (str, bytes)
                ):
                    raise TypeError(
                        f"annotation_indices[{name!r}] must be a sequence of "
                        "indices."
                    )
                subsets[name] = Subset(default_dataset, indices)
            return subsets, True

        if not isinstance(annotation_datasets, Mapping):
            raise TypeError(
                "annotation_datasets must be a mapping of names to datasets."
            )
        if not annotation_datasets:
            raise ValueError("annotation_datasets must not be empty.")

        result: dict[str, Dataset] = {}
        for name, dataset in annotation_datasets.items():
            if not isinstance(name, str) or not name:
                raise ValueError(
                    "annotation_datasets keys must be non-empty strings."
                )
            if not isinstance(dataset, Dataset):
                raise TypeError(
                    f"annotation_datasets[{name!r}] must be a Dataset."
                )
            result[name] = dataset
        return result, True

    @staticmethod
    def _as_list(value: Any, expected_type: type, name: str) -> list[Any]:
        """Normalize one component or a component sequence to a list.

        Strings and bytes are rejected even though they are sequences. Every
        returned item is guaranteed to be an instance of ``expected_type``.

        Parameters
        ----------
        value : Any
            Single component or sequence of components to normalize.
        expected_type : type
            Required base type for every component.
        name : str
            Component category used in error messages.

        Returns
        -------
        list[Any]
            Components in their supplied order.

        Raises
        ------
        TypeError
            If ``value`` is neither a matching component nor a valid sequence,
            or if any sequence item has the wrong type.
        """
        if isinstance(value, expected_type):
            return [value]
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            result = list(value)
            if not all(isinstance(item, expected_type) for item in result):
                raise TypeError(
                    f"All {name} must be {expected_type.__name__} instances."
                )
            return result
        raise TypeError(
            f"{name} must be a {expected_type.__name__} or a sequence of them."
        )

    @staticmethod
    def _component_names(components: Sequence[Any]) -> list[str]:
        """Create deterministic, unique names for configured components.

        A component's non-empty ``name`` attribute is preferred; otherwise its
        class name is used. Repeated base names receive ``_1``, ``_2``, and so
        on in configuration order.

        Parameters
        ----------
        components : sequence
            Components for which to derive route-safe names.

        Returns
        -------
        list[str]
            Unique names in the same order as ``components``.
        """
        names: list[str] = []
        for component in components:
            base = getattr(component, "name", None) or component.__class__.__name__
            name, count = base, 0
            while name in names:  # also clear of explicit names such as "Base_1"
                count += 1
                name = f"{base}_{count}"
            names.append(name)
        return names

    @staticmethod
    def _unique_name(
        name: str,
        values: dict[str, AnnotatedTensor],
    ) -> str:
        """Return an output name that is absent from an existing result map.

        The requested name is returned unchanged when available. On collision,
        the first free numeric suffix (``_1``, ``_2``, and so on) is appended.

        Parameters
        ----------
        name : str
            Preferred output name.
        values : dict[str, AnnotatedTensor]
            Existing results whose keys are already occupied.

        Returns
        -------
        str
            An unused output name.
        """
        if name not in values:
            return name
        index = 1
        while f"{name}_{index}" in values:
            index += 1
        return f"{name}_{index}"

    @classmethod
    def _insert_result(
        cls,
        values: dict[str, AnnotatedTensor],
        requested_name: str,
        concept_values: AnnotatedTensor,
        dataset: Dataset,
        unique: bool = True,
        expected_annotations: Annotations | None = None,
    ) -> None:
        """Validate and insert a generated annotated tensor.

        By default, collisions are resolved with :meth:`_unique_name`; callers
        may disable this when they have already chosen a unique name.

        Parameters
        ----------
        values : dict[str, AnnotatedTensor]
            Result mapping updated with ``concept_values``.
        requested_name : str
            Preferred result key.
        concept_values : AnnotatedTensor
            Sample-level concept tensor to validate and store.
        dataset : Dataset
            Dataset used to validate the tensor's sample dimension.
        unique : bool, default=True
            Whether to resolve a name collision automatically.
        expected_annotations : Annotations, optional
            Expected concept axis. When omitted, the tensor's own annotation
            is used.

        Raises
        ------
        TypeError
            If ``concept_values`` is not an AnnotatedTensor.
        ValueError
            If its dimensions do not match the dataset and annotation.
        """
        name = (
            cls._unique_name(requested_name, values)
            if unique else requested_name
        )
        if not isinstance(concept_values, AnnotatedTensor):
            raise TypeError(
                f"Generated concept values {name!r} must be an "
                "AnnotatedTensor."
            )
        cls._validate_value(
            name,
            concept_values,
            (
                expected_annotations
                if expected_annotations is not None
                else concept_values.annotations
            ),
            dataset,
        )
        values[name] = concept_values

    @staticmethod
    def _validate_value(
        name: str,
        values: AnnotatedTensor,
        annotations: Annotations,
        dataset: Dataset,
    ) -> None:
        """Check that a result tensor matches its dataset and concept axis.

        A valid result is a two-dimensional tensor whose first dimension equals
        the number of dataset samples and whose second dimension equals
        ``annotations.size``.

        Parameters
        ----------
        name : str
            Result name included in validation errors.
        values : AnnotatedTensor
            Annotated tensor to validate.
        annotations : Annotations
            Definition of the expected output dimension.
        dataset : Dataset
            Definition of the expected sample dimension.

        Raises
        ------
        TypeError
            If ``values`` is not an AnnotatedTensor.
        ValueError
            If ``values`` is not two-dimensional, either dimension has the
            wrong size, or its annotations differ from ``annotations``.
        """
        if not isinstance(values, AnnotatedTensor):
            raise TypeError(
                f"Generated concept values {name!r} must be an "
                "AnnotatedTensor."
            )
        # Two dimensions: axis 1 and -1 both name the concept axis.
        if values.ndim != 2:
            raise ValueError(
                f"Generated concept values {name!r} must be two-dimensional; "
                f"got shape {tuple(values.shape)}."
            )
        if values.shape[0] != len(dataset):
            raise ValueError(
                f"Generated concept values {name!r} have {values.shape[0]} "
                f"samples, but the dataset has {len(dataset)}."
            )
        if values.shape[1] != values.annotations.size:
            raise ValueError(
                f"Generated concept values {name!r} have {values.shape[1]} "
                "outputs, but their attached annotations define "
                f"{values.annotations.size}."
            )
        if not ConceptGenerationPipeline._annotations_match(
            values.annotations,
            annotations,
        ):
            raise ValueError(
                f"Generated concept values {name!r} carry annotation metadata "
                "that does not match the routed concepts."
            )

    @staticmethod
    def _common_annotations(
        values: dict[str, AnnotatedTensor],
    ) -> Annotations:
        """Ensure aggregate inputs share one annotation definition.

        Parameters
        ----------
        values : dict[str, AnnotatedTensor]
            Annotated tensors passed to the aggregator.

        Returns
        -------
        Annotations
            The first annotation object when every definition is equivalent.

        Raises
        ------
        ValueError
            If there are no annotations or their serialized definitions differ.
        """
        if not values:
            raise ValueError("Cannot aggregate an empty set of concept values.")
        iterator = iter(values.values())
        first = next(iterator).annotations
        if any(
            not ConceptGenerationPipeline._annotations_match(
                value.annotations,
                first,
            )
            for value in iterator
        ):
            raise ValueError(
                "Aggregation requires all generated concept tensors to share "
                "the same Annotations."
            )
        return first

    @staticmethod
    def _annotations_match(
        left: Annotations,
        right: Annotations,
    ) -> bool:
        """Whether two annotation axes have the same structural definition."""
        return (
            left.concept_space == right.concept_space
            and left.to_dict() == right.to_dict()
        )
