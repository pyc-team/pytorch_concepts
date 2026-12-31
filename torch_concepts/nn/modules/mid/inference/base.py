"""Backend-agnostic abstract class for inference engines."""

from __future__ import annotations

import math
import warnings
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from ..factors.factor import _module_input_names
from ..graph.probabilistic_model import ProbabilisticModel
from ..variable import Variable
from .utils import make_temperature_schedule
from ...outputs import InferenceOutput, ParamDict
from .....annotations import Annotations
from .....tensor import AnnotatedTensor


#: How many query signatures the per-engine caches keep (see ``_cache_put``).
#: Queries normally have a fixed signature, so a handful of entries covers a
#: whole run; the bound only matters for callers that build query lists
#: dynamically, where an unbounded dict would grow forever.
QUERY_CACHE_SIZE = 128


def _cache_put(cache: dict, key: tuple, value):
    """Store ``value`` under ``key``, evicting the oldest entry past the bound.

    Plain dicts keep insertion order, so ``next(iter(cache))`` is the oldest
    key — FIFO with no bookkeeping and no extra dependency.
    """
    if len(cache) >= QUERY_CACHE_SIZE:
        del cache[next(iter(cache))]
    cache[key] = value
    return value


class BaseInference(nn.Module):
    """Abstract base class for all inference engines.

    An engine answers queries on a :class:`ProbabilisticModel`, held by
    reference as ``self.pgm``. Each subclass implements a ``query`` method, and
    calling the engine calls it.

    - ``query`` is a list of names, or a dict from names to tensors or ``None``.
      A tensor is the teacher-forcing target of its variable for the forward
      engines and :class:`VariationalInference` (see ``p_int``). For the other
      engines it is the value whose probability given the evidence is returned.
    - ``evidence`` is a dict from names to observed values. The forward engines
      (subclasses of :class:`ForwardInference`) read it as an intervention: an
      observed variable affects only its descendants. The other engines
      condition on it; for evidence on a single plate member, see each engine.

    A name is that of a variable, a plate or a plate member. The result is an
    :class:`InferenceOutput`.

    Parameters
    ----------
    pgm : ProbabilisticModel
        The model to run inference on. It is held **by reference**: the engine
        shares its parameters, so one optimizer over ``pgm.parameters()`` trains
        the graph for all the engines on it.
    initial_temperature, annealing, annealing_rate, final_temperature
        Schedule for the relaxed-discrete distributions' temperature; see
        :func:`~torch_concepts.nn.modules.mid.inference.utils.make_temperature_schedule`.
        A training loop advances it with :meth:`temperature_step`. Engines that
        draw no relaxed samples never read it.
    p_int : float, default 0.0
        Teacher-forcing rate, for the variables whose target is given in the
        **query**: each leading (batch-like) element independently takes the
        ground truth with probability ``p_int`` and the engine's own realisation
        otherwise (see
        :func:`~torch_concepts.nn.modules.mid.inference.utils.teacher_force`).
        ``1.0`` always forces and ``0.0`` never does. A value in between gives
        the random interventions (**RandInt**) of concept embedding models,
        which prepare the layers after the concepts for interventions at test
        time.

        Set it on the *train* engine only, leaving evaluation at ``0.0`` so
        metrics measure the model unaided.

        The draw is per variable. With one variable per concept
        (``plate=False``) it is per sample and per concept, as in RandInt; the
        members of a plate that have a target are forced together.

    Warns
    -----
    UserWarning
        If any root factor's parametrization requires input arguments; such a
        root must be supplied as constant evidence on every ``query`` call.
    """

    name: str = "BaseInference"

    def __init__(
        self,
        pgm: ProbabilisticModel,
        initial_temperature: float = 1.0,
        annealing: Union[str, Callable[[int], float]] = "constant",
        annealing_rate: float = 0.0,
        final_temperature: float = 1e-6,
        p_int: float = 0.0,
    ):
        super().__init__()
        # NOTE: nn.Module.__setattr__ auto-registers ``pgm`` as a submodule, so
        # the engine shares parameters with the original PGM (no copy).
        self.pgm = pgm

        if not 0.0 <= float(p_int) <= 1.0:
            raise ValueError(f"p_int must be in [0, 1], got {p_int!r}.")
        self.p_int = float(p_int)

        # Retained for repr/introspection; the live schedule lives in ``_schedule``.
        self.initial_temperature = float(initial_temperature)
        self.annealing = annealing
        self.annealing_rate = float(annealing_rate)
        self.final_temperature = float(final_temperature)
        self._schedule = make_temperature_schedule(
            initial_temperature, annealing, annealing_rate, final_temperature
        )
        self._step: int = 0
        # A buffer, so it follows `.to(device)` and — being persistent — travels
        # in `state_dict`: evaluation after a reload must decode at the
        # temperature training reached, not at the initial one.
        self.register_buffer(
            "_temperature", torch.tensor(float(self._schedule(self._step)))
        )

        # Both keyed by a query signature and reused across queries: the label
        # chunks a query expands to (see _output_labels) and the Annotations
        # built from them (see _annotate). Only the tensor *values* change from
        # one query to the next, so all of this Python work is done once.
        # Bounded FIFO at ``QUERY_CACHE_SIZE`` — see ``_cache_put``.
        self._label_cache: Dict[tuple, List[Tuple[List[str], Variable]]] = {}
        self._annotations_cache: Dict[tuple, Annotations] = {}
        # Per query/evidence name: (last annotation read by name, its column selector).
        self._read_by_name: Dict[str, tuple] = {}

        # Factor-based (not variable-keyed): a ProbabilisticModel keys factors by
        # factor name, and undirected potentials have no ``is_root``. Only root CPDs
        # whose parametrization needs inputs must receive constant evidence every call.
        roots_needing_input: List[str] = [
            f.name
            for f in pgm.factors.values()
            if getattr(f, "is_root", False)
            # ``_module_input_names`` unwraps a Sequential and ignores
            # ``*args``/``**kwargs``: a root prior is ``Sequential(LearnablePrior,
            # activation)``, whose ``forward(*args, **kwargs)`` would otherwise
            # count as two parameters and warn about a prior that takes no input.
            and any(_module_input_names(mod) for mod in f.parametrization.values())
        ]
        if roots_needing_input:
            warnings.warn(
                f"{self.name}: the following root variables have a parametrization "
                f"that requires input arguments: {roots_needing_input}. "
                "These must be supplied as constant evidence on every query call.",
                UserWarning,
                stacklevel=2,
            )

    def clear_cache(self) -> None:
        """Drop the labels and annotations cached for past queries.

        The next queries build them again. Use it to free the entries that many
        different queries left behind.
        """
        self._label_cache.clear()
        self._annotations_cache.clear()

    # ------------------------------------------------------------------
    # Relaxation temperature
    # ------------------------------------------------------------------

    @property
    def temperature(self) -> torch.Tensor:
        """Current relaxation temperature of the discrete distributions."""
        return self._temperature

    def temperature_step(self) -> None:
        """Advance the schedule by one training step.

        It does nothing in evaluation mode, so a model is evaluated at the
        temperature that training reached.

        Call it once per optimiser step, after ``backward``. It updates the
        temperature **in place**, so it must not run between a forward pass and
        its ``backward`` (see
        :meth:`~torch_concepts.nn.modules.high.base.learner.BaseLearner.on_train_batch_end`).
        """
        if not self.training:
            return
        self._step += 1
        self._temperature.fill_(float(self._schedule(self._step)))

    def _require_directed(self) -> None:
        """Guard for engines that need a topological order.

        The directed engines traverse ``pgm.levels`` / ``pgm.sorted_variables``,
        which only a :class:`BayesianNetwork` provides. Passing a general
        (undirected or mixed) :class:`ProbabilisticModel` raises a clear error
        pointing at :class:`BeliefPropagation`.
        """
        from ..graph.bayesian_network import BayesianNetwork

        if not isinstance(self.pgm, BayesianNetwork):
            raise TypeError(
                f"{self.name} requires a directed BayesianNetwork (an acyclic, "
                "all-CPD model with a topological order); got a general "
                f"{type(self.pgm).__name__}. Use BeliefPropagation for undirected "
                "or mixed (chain) graphs."
            )

    def _reject_plate_and_members(self, names, container: str) -> None:
        """Forbid observing a plate *and* any of its members at the same time.

        A plate may be observed either as a whole (its own name) or through a
        subset of its members — never both at once, because the two would
        contradict each other on the shared columns and the member would
        silently win. Several members together are fine; that is the "subset"
        case.
        """
        resolve = self.pgm.resolve
        names = set(names)
        for name in sorted(names):
            owner = resolve(name).name
            if name != owner and owner in names:
                raise ValueError(
                    f"{self.name}: {container} names both the plate {owner!r} and "
                    f"its member {name!r}. Observe either the whole plate or a "
                    "subset of its members, not both."
                )

    # ------------------------------------------------------------------
    # Leading dimensions
    # ------------------------------------------------------------------
    # Every engine accepts tensors shaped ``(*leading, *event)`` for any number
    # of leading dimensions — the last axis is the only operating one. These
    # helpers are the single place that split the two, so no engine hard-codes
    # anything (e.g., ``shape[0]`` as "the batch").

    def _dtype(self) -> torch.dtype:
        """The floating dtype the model's parameters live in.

        The enumeration engines build tables themselves rather than reading a
        parametrization's output, so they need somewhere to read the working
        dtype from; a parameterless model falls back to the global default.
        """
        try:
            return next(self.pgm.parameters()).dtype
        except StopIteration:
            return torch.get_default_dtype()

    def _leading_shape(self, name: str, value: torch.Tensor) -> torch.Size:
        """The batch-like dimensions of ``value``, read as the variable ``name``.

        A member name is read as a single member, whose event is its own block
        rather than the whole plate's.
        """
        var = self.pgm.resolve(name)
        return var.leading_of(value, member=None if name == var.name else name)

    def _query_leading_shape(
        self,
        query: Dict[str, Optional[torch.Tensor]],
        evidence: Dict[str, torch.Tensor],
        default: Optional[int] = None,
    ) -> torch.Size:
        """It determines the single leading (batch-like) shape that applies to an entire query call,
        by picking one representative tensor.

        If there's any evidence, just take the first (name, value) pair from the dict
        and return its leading shape immediately. If there was no evidence,
        fall through to the query dict and look for the first entry with a non-None tensor value.
        If neither evidence nor query contains any actual tensor, fall back to
        ``default`` observations (``torch.Size([default])``), or to
        ``torch.Size([1])`` when no default is given.

        The ``default`` is how an unconditional draw asks for a batch: with no
        tensor anywhere there is nothing to read a batch size from, so a pure
        ancestral sample from the priors would otherwise always be a single
        observation.
        """
        for name, value in evidence.items():
            return self._leading_shape(name, value)
        for name, value in query.items():
            if value is not None:
                return self._leading_shape(name, value)
        return torch.Size([1 if default is None else int(default)])

    @staticmethod
    def _collapse_leading(
        container: Dict[str, Optional[torch.Tensor]], leading: torch.Size
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Fold every tensor's leading dimensions into one batch axis.

        The estimator engines (rejection / importance sampling, and the Pyro
        backend, whose plates are tied to a single batch dimension) run their
        whole algorithm on one batch axis. Rather than thread ``n`` leading dims
        through those, they collapse on the way in and
        :meth:`_restore_leading` reshapes the estimate on the way out. The
        reshape is a view for the contiguous inputs these engines receive.
        """
        n_leading = len(leading)
        batch = math.prod(leading) if n_leading else 1
        return {
            name: (
                None if value is None
                else value.reshape(batch, *value.shape[n_leading:])
            )
            for name, value in container.items()
        }

    @staticmethod
    def _restore_leading(
        value: Optional[torch.Tensor], leading: torch.Size
    ) -> Optional[torch.Tensor]:
        """Undo :meth:`_collapse_leading` on a per-observation result."""
        if value is None:
            return None
        return value.reshape(*leading, *value.shape[1:])

    def _restore_output_leading(
        self, out: InferenceOutput, leading: torch.Size
    ) -> InferenceOutput:
        """Undo :meth:`_collapse_leading` across a whole assembled output.

        Reshaping an :class:`~torch_concepts.tensor.AnnotatedTensor` preserves
        its annotation (the annotated last axis is untouched), so the labels
        survive the round trip. A no-op for the ordinary single-batch case.
        """
        if len(leading) == 1:
            return out
        restore = self._restore_leading
        return type(out)(
            params={q: restore(t, leading) for q, t in out.params.items()},
            guide_params={q: restore(t, leading) for q, t in out.guide_params.items()},
            samples=restore(out.samples, leading),
            probabilities=restore(out.probabilities, leading),
        )

    def _by_name(self, name: str, value):
        """``value`` as a plain tensor for ``name``. An :class:`AnnotatedTensor` is read
        by name: a variable's members in member order, or one member. A plain tensor is
        returned as it is, read by position.

        The names are resolved once per annotation: a later call with the same annotation,
        or with one describing the same concepts, reuses the column selector."""
        if not isinstance(value, AnnotatedTensor):
            return value
        ann, cached = value.annotations, self._read_by_name.get(name)
        # The columns depend only on the labels and cardinalities, compared in C.
        if cached is not None and (cached[0] is ann or (
                cached[0].label_key == ann.label_key and list(cached[0].cardinalities) == list(ann.cardinalities))):
            selector = cached[1]
        else:
            var = self.pgm.resolve(name)
            selector = ann.resolve(tuple(var.members) if name == var.name else (name,))[0]
        self._read_by_name[name] = (ann, selector)
        return value.tensor[(..., selector) if value.axis == -1 else (slice(None), selector)]

    def _validate_containers(
        self,
        query: Dict[str, Optional[torch.Tensor]],
        evidence: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, Optional[torch.Tensor]], Dict[str, torch.Tensor]]:
        """Check that:
         - query and evidence keys are valid variable names,
         - evidence does not name both a plate and one of its members,
         - all values are tensors, and
         - leading (batch-like) shapes match.

        Returns ``(query, evidence)`` with every :class:`AnnotatedTensor` value read by
        name (see :meth:`_by_name`); the containers passed in are left untouched.
        """

        all_names = getattr(self.pgm, "queryable_names", None)
        if all_names is None:
            all_names = {v.name for v in self.pgm.variables.values()}
        unknown_q = set(query.keys()) - all_names
        if unknown_q:
            raise ValueError(f"{self.name}: unknown query names {sorted(unknown_q)}.")
        unknown_e = set(evidence.keys()) - all_names
        if unknown_e:
            raise ValueError(f"{self.name}: unknown evidence names {sorted(unknown_e)}.")

        # Only after the names are known to be valid, so ``resolve`` cannot KeyError.
        self._reject_plate_and_members(evidence, "evidence")

        # New containers, and only when some value carries names: a plain call pays nothing.
        if any(isinstance(v, AnnotatedTensor) for v in (*query.values(), *evidence.values())):
            query = {name: self._by_name(name, val) for name, val in query.items()}
            evidence = {name: self._by_name(name, val) for name, val in evidence.items()}

        for name, val in evidence.items():
            if not isinstance(val, torch.Tensor):
                raise ValueError(
                    f"{self.name}: evidence[{name!r}] must be a Tensor, "
                    f"got {type(val).__name__}."
                )

        if not query and not evidence:
            raise ValueError(
                f"{self.name}: nothing to do — both `query` and `evidence` are "
                "empty. Provide at least one variable to compute (query) or to "
                "condition on (evidence)."
            )

        all_tensors = {name: val for name, val in query.items() if val is not None}
        all_tensors.update(evidence)
        # A tensor may carry any number of leading dimensions, so agreement is
        # on the whole leading *shape*, not just on a single batch size.
        leadings = {
            name: tuple(self._leading_shape(name, t))
            for name, t in all_tensors.items()
        }
        # TODO: should we move to the standard check used by torch? 
        # ``torch.broadcast_shapes(*leadings.values())``
        if len(set(leadings.values())) > 1:
            shapes = {name: tuple(t.shape) for name, t in all_tensors.items()}
            raise ValueError(
                f"{self.name}: mismatched leading (batch) dimensions {leadings} "
                f"for tensors of shape {shapes}."
            )
        return query, evidence

    @staticmethod
    def _normalize_query(
        query: Union[List[str], Dict[str, Optional[torch.Tensor]]],
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Normalize query input to a dict mapping variable names to optional tensors.

        The names of a list are mapped to ``None``.
        """
        if isinstance(query, list):
            return {name: None for name in query}
        return query

    def _split_query(
        self, query: Dict[str, Optional[torch.Tensor]]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        """Split the targets in ``query`` into whole variables and plate members.

        Raises if ``p_int > 0`` and there are no targets, or if both a plate and
        one of its members have one.
        """
        targets = {name: value for name, value in query.items() if value is not None}
        if not targets and self.p_int > 0.0:
            raise ValueError(
                f"{self.name}: p_int={self.p_int} needs ground truth to force, but the query "
                "holds no target. Pass it as {name: target}, or set p_int=0."
            )
        self._reject_plate_and_members(targets, "query")
        return self._split_evidence(targets)

    # Uniform plate routing — the only plate awareness outside the models. Each
    # call is an identity/no-op for ordinary variables, so engines run the same
    # line for plate and non-plate names (never behind an is_plate branch).
    def _split_evidence(
        self, evidence: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        """Split evidence into whole-variable entries and per-owner member entries.

        Returns ``(whole, member_evidence)`` where ``whole`` keeps every key that
        names a variable, and ``member_evidence[owner_name][member_name]`` collects
        keys that name plate members. O(#evidence), never O(#members).
        """
        whole: Dict[str, torch.Tensor] = {}
        member_evidence: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, value in evidence.items():
            var = self.pgm.resolve(name)
            if name == var.name:
                whole[name] = value
            else:
                member_evidence.setdefault(var.name, {})[name] = value
        return whole, member_evidence

    def member_evidence(
        self, evidence: Dict[str, torch.Tensor], dtype: torch.dtype
    ) -> Dict[str, torch.Tensor]:
        """Evidence as one block per observed **member**.

        A variable, a whole plate and a subset of a plate's members all
        collapse to the same thing here: some members have a value, the rest are
        free. This is :func:`~.utils.unpack_plates`'s companion on the way in — an engine
        running on an unpacked model addresses everything by member name.
        """
        whole, per_owner = self._split_evidence(evidence)
        blocks: Dict[str, torch.Tensor] = {}
        for name, value in whole.items():
            var = self.pgm.variables[name]
            observed = var.from_event(value.to(dtype))
            for member in var.members:
                blocks[member] = var.member_of(observed, member)
        for owner_name, members in per_owner.items():
            owner = self.pgm.variables[owner_name]
            for member, value in members.items():
                handle = owner.member(member)
                blocks[member] = handle.to_event(handle.from_event(value.to(dtype)))
        return blocks

    def regroup_members(
        self,
        per_member: Dict[str, torch.Tensor],
        member_blocks: Dict[str, torch.Tensor],
    ) -> Dict[str, ParamDict]:
        """Per-member results -> the per-*variable* dict :meth:`_assemble_params` wants.

        :func:`~.utils.unpack_plates`'s companion on the way out. A variable's members
        stack back onto the member axis in member order. On a partially observed
        plate the observed members contribute their evidence, which *is* their
        posterior: conditioning makes ``P(x_m | e)`` a point mass at the observed
        value — and :meth:`_assemble_params` divides a chunk's width evenly
        across its labels, so a ragged plate would corrupt the annotation. A
        variable with no free member at all emits nothing, mirroring the rule
        that a fully-observed queried variable reports no parameters.
        """
        computed: Dict[str, ParamDict] = {}
        for var in self.pgm.variables.values():
            if not any(m in per_member for m in var.members):
                continue
            parts = [
                per_member[m] if m in per_member else member_blocks[m]
                for m in var.members
            ]
            computed[var.name] = {
                "probs": torch.stack(parts, dim=var.member_axis)
            }
        return computed

    # ------------------------------------------------------------------
    # Output assembly
    # ------------------------------------------------------------------
    # Engines compute per-variable parameter dicts internally, then hand them to
    # these two methods, which produce the quantity-keyed annotated tensors an
    # :class:`InferenceOutput` exposes. 
    
    def _output_labels(self, query_names) -> List[Tuple[List[str], Variable]]:
        """It returns ``(labels, owning variable)`` chunks for the queried names,
        in order.

        Plate members expand to (member labels, plate variable) and
        non-plate variables expand to (variable labels, variable).

        A pure function of the query names and the (fixed) model structure, so
        the chunks are cached per query signature — expanding a large plate is
        O(members) Python that must not be repeated on every query. Callers
        only read the chunks (never mutate them), so sharing them is safe.
        """
        key = tuple(query_names)

        # If the chunk has already been computed, return it from the cache.
        chunks = self._label_cache.get(key)
        if chunks is not None:
            return chunks
        
        # If the chunk has not been computed, compute it and store it in the cache.
        resolve = self.pgm.resolve
        seen: set = set()
        chunks = []
        for name in query_names:
            var = resolve(name)
            labels = [
                label
                for label in (var.members if name == var.name else [name])
                if label not in seen
            ]
            if labels:
                seen.update(labels)
                chunks.append((labels, var))
        return _cache_put(self._label_cache, key, chunks)

    @staticmethod
    def _label_type(variable: Variable, width: int) -> str:
        """Concept type of one label, from its owning variable and the label's width."""
        if variable.type == "continuous":
            return "continuous"
        return "binary" if width == 1 else "categorical"

    def _annotate(
        self,
        pieces: List[torch.Tensor],
        labels: List[str],
        widths: List[int],
        key: tuple,
    ) -> AnnotatedTensor:
        """Concatenate ``pieces`` on the last axis under a label annotation.

        ``pieces`` need not be parallel to ``labels``: one piece may carry many
        labels (a whole plate's stacked output), as long as the label widths sum
        to the concatenated width.

        The ``Annotations`` object is cached on the engine: for a fixed query
        only the tensor *values* change batch to batch, while building the
        annotation is O(total labels). 
        The cached instance is shared by every output with the
        same signature (its structural fields are write-once, so this is safe).

        ``key`` is that signature, built by the caller with one record per
        emitted chunk so it stays O(#queried names): deriving it from ``labels``
        here would put an O(total labels) tuple build and hash back on every
        query, cache hit included.
        """
        annotations = self._annotations_cache.get(key)
        if annotations is None:
            resolve = self.pgm.resolve
            owners = [resolve(label) for label in labels]
            # A variable spanning several labels (a plate) is registered as a
            # group so the whole plate is addressable by the variable name.
            grouped: Dict[str, List[str]] = {}
            for label, var in zip(labels, owners):
                grouped.setdefault(var.name, []).append(label)
            label_set = set(labels)
            groups = {o: m for o, m in grouped.items() if o not in label_set}
            annotations = Annotations(
                labels=list(labels),
                cardinalities=list(widths),
                types=[
                    self._label_type(var, w) for var, w in zip(owners, widths)
                ],
                groups=groups or None,
            )
            _cache_put(self._annotations_cache, key, annotations)
        data = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)
        return AnnotatedTensor(data, annotations, axis=-1)

    @staticmethod
    def _chunk_of(var, tensor, chunk, param=None) -> torch.Tensor:
        """The columns of ``tensor`` belonging to ``chunk``, cheapest case first:
        the whole variable is the tensor itself, one member is a slice, a subset
        is one gather. Shared by both assemblers."""
        if chunk == var.members:
            return tensor
        if len(chunk) == 1:
            return var.member_of(tensor, chunk[0], param)
        return tensor[..., var.flat_columns(chunk)]

    def _assemble_params(
        self,
        per_variable: Dict[str, ParamDict],
        query_names,
    ) -> Dict[str, AnnotatedTensor]:
        """Turn ``{variable: {quantity: tensor}}`` into ``{quantity: AnnotatedTensor}``.

        Only the queried names appear, in query order. A variable contributes to
        exactly the quantities its family produces, so a model mixing Bernoulli
        and Normal variables yields a ``'probs'``/``'logits'`` tensor over the
        former and a ``'loc'``/``'scale'`` tensor over the latter.

        An empty ``query_names`` means "everything computed" — the engines that
        report every traced site (the Pyro backend, and the guide side of
        variational inference) have no query to filter by.
        """
        query_names = list(query_names) or list(per_variable)
        query_key = tuple(query_names)
        pieces: Dict[str, List[torch.Tensor]] = {}
        labels: Dict[str, List[str]] = {}
        widths: Dict[str, List[int]] = {}
        sigs: Dict[str, List[tuple]] = {}

        def emit(quantity: str, tensor: torch.Tensor, chunk: List[str]) -> None:
            if tensor.dim() == 0:
                raise ValueError(
                    f"{self.name}: parameter {quantity!r} of {chunk[0]!r} is a "
                    "scalar, but every reported parameter must be shaped "
                    "(*leading, width) so it can live on the annotated axis. "
                    "Scalar knobs (a relaxation temperature, say) belong on "
                    "the engine, not in its output."
                )
            # A one-piece chunk keeps its full width; a whole plate's stacked
            # tensor splits evenly over its members (plate families are
            # one-scalar-per-element, so the division is exact).
            width = int(tensor.shape[-1]) // len(chunk)
            pieces.setdefault(quantity, []).append(tensor)
            labels.setdefault(quantity, []).extend(chunk)
            widths.setdefault(quantity, []).extend([width] * len(chunk))
            # One record per chunk, not per label: with ``query_key`` fixing the
            # chunks (see _output_labels), this pins down which of them actually
            # contributed and at what width — the whole annotation signature.
            sigs.setdefault(quantity, []).append((chunk[0], len(chunk), width))

        for chunk, var in self._output_labels(query_names):
            params = per_variable.get(var.name)
            if params is None:
                continue  # fully observed, or not computed by this engine
            # The annotated axis is flat, so this is where the member axis is
            # folded back into the event — the one place the member layout
            # leaves the engine. A multi-dimensional event (an image) is
            # flattened all the way to ``(*leading, size)``, the layout its
            # samples are reported in; ``to_event`` alone would keep its rank.
            if len(var.shape) > 1:
                flat = {q: var.to_flat(var.to_member(t, q)) for q, t in params.items()}
            else:
                flat = {q: var.to_event(t, q) for q, t in params.items()}
            for quantity, tensor in flat.items():
                emit(quantity, self._chunk_of(var, tensor, chunk, quantity), chunk)
        return {
            quantity: self._annotate(
                tensors, labels[quantity], widths[quantity],
                (query_key, quantity, tuple(sigs[quantity])),
            )
            for quantity, tensors in pieces.items()
        }

    def _assemble_samples(
        self,
        per_variable: Dict[str, torch.Tensor],
        query_names,
    ) -> Optional[AnnotatedTensor]:
        """Same as :meth:`_assemble_params` for realisations.

        Values are flattened from ``(*leading, *event)`` to ``(*leading, size)``
        so they share the annotated-axis layout of the parameters. Returns
        ``None`` when the engine drew no samples for any queried name.
        """
        pieces: List[torch.Tensor] = []
        labels: List[str] = []
        widths: List[int] = []
        sig: List[tuple] = []  # see :meth:`_assemble_params` for the signature
        for chunk, var in self._output_labels(query_names):
            value = per_variable.get(var.name)
            if value is None:
                continue
            piece = self._chunk_of(var, var.to_flat(value), chunk)
            # One piece per chunk; members share member_size so the per-label
            # width is uniform (see :meth:`_assemble_params`).
            width = int(piece.shape[-1]) // len(chunk)
            pieces.append(piece)
            labels.extend(chunk)
            widths.extend([width] * len(chunk))
            sig.append((chunk[0], len(chunk), width))
        if not pieces:
            return None
        return self._annotate(
            pieces, labels, widths, (tuple(query_names), None, tuple(sig))
        )

    def __call__(
        self,
        query: Union[List[str], Dict[str, Optional[torch.Tensor]]],
        evidence: Dict[str, torch.Tensor],
    ) -> InferenceOutput:
        return self.query(query=query, evidence=evidence)

    def _format_repr(self, **fields) -> str:
        """Render ``EngineName(param=value, ...)`` for the given inference
        parameters.

        The wrapped :class:`ProbabilisticModel` is intentionally excluded — only
        the engine's own configuration is shown. ``nn.Module`` values are
        rendered by their class name and (non-string) callables by their
        ``__name__`` so the PGM is never recursively printed.
        """
        items = []
        for key, val in fields.items():
            if isinstance(val, nn.Module):
                rendered = type(val).__name__
            elif callable(val) and not isinstance(val, str):
                rendered = getattr(val, "__name__", repr(val))
            else:
                rendered = repr(val)
            items.append(f"{key}={rendered}")
        return f"{type(self).__name__}({', '.join(items)})"

    def __repr__(self) -> str:
        # Concrete engines override this to surface their own parameters; the
        # base fallback shows just the engine name (no parameters, no PGM).
        return self._format_repr()
