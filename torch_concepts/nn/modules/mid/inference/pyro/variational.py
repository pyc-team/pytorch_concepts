"""Variational inference engine (Pyro backend).

This engine uses Pyro's effect handlers (``poutine.trace`` and
``poutine.replay``) to collect distribution parameters from the generative
model and the variational guide.

The Pyro stochastic functions themselves are inherited from
:class:`PyroBaseInference` (``model_fn`` / ``guide_fn``); this class only
orchestrates the effect-handler plumbing.
"""
from __future__ import annotations

import warnings
from typing import Callable, Dict, List, Optional, Union

import torch

from ...graph.bayesian_network import BayesianNetwork
from ...factors.cpd import ParametricCPD
from ....outputs import InferenceOutput
from .base import PyroBaseInference, trace_to_params, _import_pyro


def _notice(msg: str) -> None:
    """Emit an engine notice through the standard warnings machinery."""
    warnings.warn(msg, UserWarning, stacklevel=3)


class VariationalInference(PyroBaseInference):
    """Variational inference engine.

    Approximates the posterior of the latent variables with a variational
    *guide*: one additional CPD per latent variable, whose parents cannot be
    latent. A query draws the latents from the guide, runs the model on them
    with Pyro, and returns the distribution parameters of both, from which a loss
    can be computed (e.g. with :class:`~torch_concepts.nn.KLDivergenceLoss`).

    Parameters
    ----------
    pgm : BayesianNetwork
        The probabilistic graphical model.
    latents : dict, optional
        Declaration of latent (unobservable) variables and their guide CPDs.
        Maps each latent variable name to a user-provided
        :class:`~torch_concepts.nn.modules.mid.factors.cpd.ParametricCPD` that
        acts as the variational guide for that variable. If omitted or empty,
        no guides are registered and the engine warns that variational
        inference may not behave as expected.
    initial_temperature, annealing, annealing_rate, final_temperature
        Temperature schedule for the relaxed-discrete sites; see
        :func:`~torch_concepts.nn.modules.mid.inference.utils.make_temperature_schedule`.
    p_int : float, default 1.0
        Teacher-forcing rate for query variables that carry a target; see
        :class:`~torch_concepts.nn.modules.mid.inference.base.BaseInference`.
        Below ``1.0`` those variables become latent sites blended with the
        ground truth after the draw, which is how a generative concept model
        gets CEM's RandInt. Set it on the *train* engine only.

        It applies to **every** variable, plate or plate member in ``query``: an
        input passed there is replaced by a model draw just like a concept. Between
        ``0.0`` and ``1.0``, a query without any target raises an error. Pass
        inputs (and anything else that must always stay observed) as
        ``evidence``, which is never forced.
    """

    name = "VariationalInference"

    def __init__(
        self,
        pgm: BayesianNetwork,
        latents: Optional[Dict[str, ParametricCPD]] = None,
        n_samples: int = 1,
        max_plate_nesting: int = 1,
        initial_temperature: float = 1.0,
        annealing: Union[str, Callable[[int], float]] = "constant",
        annealing_rate: float = 0.0,
        final_temperature: float = 1e-6,
        p_int: float = 1.0,
    ):
        super().__init__(
            pgm,
            initial_temperature=initial_temperature,
            annealing=annealing,
            annealing_rate=annealing_rate,
            final_temperature=final_temperature,
            p_int=p_int,
        )
        self._require_directed()

        # Detect PGM device before building guides.
        try:
            _pgm_device = next(pgm.parameters()).device
        except StopIteration:
            _pgm_device = torch.device("cpu")

        self._latent_names = self._build_guides(pgm, latents=latents or {})

        # Move the newly registered guides to the same device as the PGM.
        pgm.guides.to(_pgm_device)

        self.n_samples = int(n_samples)
        self.max_plate_nesting = int(max_plate_nesting)
        self._warned_latent_evidence = False

        # Construction-time notices.
        if self._latent_names:
            _notice(
                f"{self.name}: Declared latent (unobservable) variables: "
                f"{self._latent_names}. This inference algorithm expects to be queried "
                "with those variables absent from `query` (or mapped to None). "
                "No guarantees if you query with any of these variables observed, or if you "
                "query with other unobserved variables that are not declared latent."
            )
        else:
            _notice(
                f"{self.name}: You are using variational inference without "
                "declaring unobservable variables. The engine might not "
                "behave as expected."
            )
        _notice(
            f"{self.name}: Contract — pass every variable you want reported in "
            "`query`: targets with tensor values, latent variables absent or set to "
            "None. Inputs and anything else that must always stay observed go in "
            "`evidence`: below p_int=1.0 every `query` value is teacher-forced, i.e. "
            "replaced by the model's own draw in a 1 - p_int share of the rows. "
            "Both are merged for conditioning (`query` values take priority)."
        )

    def __repr__(self) -> str:
        return self._format_repr(
            latents=list(self._latent_names),
            n_samples=self.n_samples,
            max_plate_nesting=self.max_plate_nesting,
            initial_temperature=self.initial_temperature,
            annealing=self.annealing,
            annealing_rate=self.annealing_rate,
            final_temperature=self.final_temperature,
            p_int=self.p_int,
        )

    # ------------------------------------------------------------------
    @classmethod
    def _build_guides(
        cls,
        pgm: BayesianNetwork,
        latents: Dict[str, ParametricCPD],
    ) -> List[str]:
        # Guides live on the PGM, which several engines may share (a train and
        # an eval engine, typically). Each engine therefore only *adds* its own:
        # replacing the dict would silently strip another engine of its guides,
        # leaving it sampling its latents from the prior.
        if not latents:
            return []

        if not isinstance(latents, dict):
            raise TypeError(
                f"{cls.__name__}: `latents` must be a dict mapping latent "
                "variable names to ParametricCPD instances, "
                f"got {type(latents).__name__}."
            )

        all_var_names = {v.name for v in pgm.variables.values()}
        latent_set = set(latents.keys())

        for lat_name, cpd in latents.items():
            if lat_name not in all_var_names:
                raise ValueError(
                    f"{cls.__name__}: unknown latent variable name {lat_name!r}."
                )
            if not isinstance(cpd, ParametricCPD):
                raise TypeError(
                    f"{cls.__name__}: guide for {lat_name!r} must be a "
                    f"ParametricCPD, got {type(cpd).__name__}."
                )
            if cpd.variable.name != lat_name:
                raise ValueError(
                    f"{cls.__name__}: guide CPD variable name "
                    f"{cpd.variable.name!r} does not match the dict key {lat_name!r}."
                )
            for p in cpd.parents:
                owner = p.plate  # owning plate for a member handle, else p itself
                if owner.name not in all_var_names:
                    raise ValueError(
                        f"{cls.__name__}: guide for {lat_name!r}: parent "
                        f"{p.name!r} is not a variable of the PGM."
                    )
                if owner.name in latent_set:
                    raise ValueError(
                        f"{cls.__name__}: guide for {lat_name!r} cannot "
                        f"condition on latent variable {p.name!r}."
                    )
                if pgm.variables[owner.name] is not owner:
                    raise ValueError(
                        f"{cls.__name__}: guide for {lat_name!r}: parent "
                        f"{p.name!r} is a different Variable instance than the one "
                        "registered in the PGM. Pass the same object."
                    )
            if lat_name in pgm.guides and pgm.guides[lat_name] is not cpd:
                raise ValueError(
                    f"{cls.__name__}: latent {lat_name!r} already has a different "
                    "guide on this PGM, registered by another engine. Engines "
                    "sharing a PGM share its guides: pass the same ParametricCPD."
                )

        pgm.guides.update(latents)
        return list(latents.keys())

    # ------------------------------------------------------------------
    @property
    def latent_names(self) -> List[str]:
        return list(self._latent_names)

    @property
    def guide_conditioning(self) -> Dict[str, List[str]]:
        return {
            name: [p.name for p in self.pgm.guides[name].parents]
            for name in self._latent_names
        }

    # ------------------------------------------------------------------
    def _merge_observables(
        self,
        query: Dict[str, Optional[torch.Tensor]],
        evidence: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        data: Dict[str, torch.Tensor] = dict(evidence)
        for name, val in query.items():
            if val is not None:
                data[name] = val
        return data

    # ------------------------------------------------------------------
    def query(
        self,
        query: Union[List[str], Dict[str, Optional[torch.Tensor]], None] = None,
        evidence: Dict[str, torch.Tensor] = None,
        layer_kwargs: Dict[str, Dict] = {},
    ) -> InferenceOutput:
        """Run variational inference and return model and guide parameters.

        ``out.params`` holds the parameters of every variable under the model,
        queried or not, and ``out.guide_params`` those of the latents under the
        guide. No samples are returned.

        Query and evidence accept plate-member names. An observed variable is an
        observation of the model (``obs=``). Evidence on a plate member is
        **value forcing**: it overwrites the value of the member, which the
        descendants read, and adds no likelihood term.

        ``query`` values are *targets*: below ``p_int=1.0`` each one is
        teacher-forced (see ``p_int``). ``evidence`` values are always observed,
        so that is where inputs belong.

        Tensors may carry any number of leading (batch-like) dimensions. Pyro
        plates are tied to a single batch dimension, so those are collapsed into
        one axis for the trace and restored on the returned tensors.
        """
        _, _, poutine = _import_pyro()
        if query is None:
            query = {}
        if evidence is None:
            evidence = {}
        query = self._normalize_query(query)
        query, evidence = self._validate_containers(query, evidence)

        leading = self._query_leading_shape(query, evidence)
        query = self._collapse_leading(query, leading)
        evidence = self._collapse_leading(evidence, leading)

        data = self._merge_observables(query, evidence)
        # Whole-variable observations are scored (obs=); member observations are
        # forced onto the plate value (value forcing). ``data`` keeps the member
        # entries: they never collide with a variable name (so the ``obs=``
        # lookup ignores them) and a guide whose parent is a plate member
        # resolves them by exact name.
        _, member_evidence = self._split_evidence(data if self.p_int == 1.0 else evidence)

        supplied_latents = [name for name in self._latent_names if name in data]
        if supplied_latents and not self._warned_latent_evidence:
            _notice(
                f"{self.name}: Declared latent variables were supplied as "
                f"observations: {supplied_latents}. Variational inference is "
                "guaranteed only when declared latent variables match the "
                "unobserved variables."
            )
            self._warned_latent_evidence = True

        non_latent_missing = [
            v.name
            for v in self.pgm.variables.values()
            if v.name not in self._latent_names and v.name not in data
        ]
        if non_latent_missing:
            _notice(
                f"{self.name}: The following non-latent variables were not "
                f"supplied: {non_latent_missing}. They will be sampled from "
                "the respective distributions; we cannot guarantee the result."
            )

        temperature = self.temperature
        latent_names = self._latent_names

        # Teacher forcing below full strength (RandInt): the *query* carries the
        # targets, as in ``ForwardInference``. Empty at the default ``p_int=1.0``,
        # where every target is an ``obs=`` site. ``data`` keeps its entries
        # either way, since the guide conditions on them.
        teacher_forced, member_forced = (
            self._split_query(query) if self.p_int < 1.0 else ({}, {})
        )

        if latent_names:
            guide_fn = lambda: self.guide_fn(data, temperature, latent_names, layer_kwargs, member_evidence)
            guide_tr = poutine.trace(guide_fn).get_trace()
            model_fn = lambda: self.model_fn(data, temperature, latent_names, layer_kwargs=layer_kwargs, member_evidence=member_evidence, teacher_forced=teacher_forced, member_forced=member_forced)
            replayed = poutine.replay(model_fn, trace=guide_tr)
            model_tr = poutine.trace(replayed).get_trace()
            guide_params = trace_to_params(guide_tr, self.pgm.guides)
        else:
            model_fn = lambda: self.model_fn(data, temperature, latent_names, layer_kwargs=layer_kwargs, member_evidence=member_evidence, teacher_forced=teacher_forced, member_forced=member_forced)
            model_tr = poutine.trace(model_fn).get_trace()
            guide_params = {}

        model_params = trace_to_params(model_tr, self.pgm.factors)
        # Every traced site is reported, not just the queried names: under this
        # engine's contract the *latents* are precisely the variables absent from
        # ``query``, and their model-side parameters are what a KL term needs.
        out = InferenceOutput(
            params=self._assemble_params(
                self._flatten_multidim_events(model_params), []
            ),
            guide_params=self._assemble_params(
                self._flatten_multidim_events(guide_params), []
            ),
        )
        return self._restore_output_leading(out, leading)
