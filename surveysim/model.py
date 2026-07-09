"""The one-stop high-level API.

``SurveyModel`` ties the whole pipeline together so that, after defining the
schema, a user only has to call ``fit``, ``simulate`` and ``validate`` and look
at how well the model is doing::

    model = SurveyModel(survey)
    model.fit(real_df)
    synthetic = model.simulate(10_000)
    print(model.validate(real_df, synthetic))
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .fast import FastProxyScorer, screen_candidate_parents
from .knowledge import ExpertKnowledge, build_expert_knowledge
from .network import SurveyNetwork
from .prepare import prepare
from .progress import make_progress
from .schema import Survey
from .scoring import Scorer
from .search import HillClimb
from .validation import ValidationReport, validate


class SurveyModel:
    def __init__(self, survey: Survey, knowledge: ExpertKnowledge | None = None,
                 max_parents: int = 4, mode: str = "exact",
                 candidate_parents: int | None = 20,
                 structure_sample: int | None = 20_000,
                 structure_seed: int = 0):
        if mode not in {"exact", "fast"}:
            raise ValueError("mode must be 'exact' or 'fast'")
        if max_parents < 0:
            raise ValueError("max_parents must be non-negative")
        if candidate_parents is not None and candidate_parents < 0:
            raise ValueError("candidate_parents must be non-negative or None")
        if structure_sample is not None and structure_sample < 2:
            raise ValueError("structure_sample must be at least 2 or None")
        self.survey = survey
        self.user_knowledge = knowledge
        self.max_parents = max_parents
        self.mode = mode
        self.candidate_parents = candidate_parents
        self.structure_sample = structure_sample
        self.structure_seed = structure_seed
        self.network: SurveyNetwork | None = None
        self.knowledge: ExpertKnowledge | None = None
        self.scorer: Scorer | None = None
        self.structure_scorer: Scorer | FastProxyScorer | None = None
        self.degraded_nodes: list[str] = []

    # ------------------------------------------------------------------ #
    def fit(
        self,
        data: pd.DataFrame,
        verbose: bool = False,
        progress=None,
    ) -> "SurveyModel":
        reporter = make_progress(progress, verbose=verbose)
        reporter.write(f"Preparing survey data ({len(data)} rows)")
        prepared, nodes = prepare(self.survey, data)
        node_names = list(nodes.keys())
        reporter.write(f"Prepared {len(node_names)} model nodes from {len(self.survey)} questions")

        ek = build_expert_knowledge(self.survey, node_names)
        if self.user_knowledge is not None:
            ek.merge(self.user_knowledge)
        self.knowledge = ek

        fixed = self._skip_dependency_edges(node_names)

        scorer = Scorer(prepared, nodes)
        self.scorer = scorer
        if self.mode == "fast":
            structure_data = self._structure_data(data)
            if len(structure_data) < len(data):
                reporter.write(
                    f"Sampling {len(structure_data)} rows for fast structure learning"
                )
            structure_prepared, structure_nodes = prepare(self.survey, structure_data)
            structure_scorer = FastProxyScorer(structure_prepared, structure_nodes)
            self.structure_scorer = structure_scorer
            reporter.write("Screening candidate parents")
            allowed = screen_candidate_parents(
                node_names,
                structure_scorer,
                ek,
                max_parents=self.max_parents,
                candidate_parents=self.candidate_parents,
                fixed_parents=fixed,
                progress=reporter,
            )
            search_scorer = structure_scorer
        else:
            self.structure_scorer = scorer
            allowed = None
            search_scorer = scorer

        climber = HillClimb(node_names, search_scorer, ek, max_parents=self.max_parents,
                            verbose=verbose, fixed_parents=fixed,
                            allowed_parents=allowed, progress=reporter)
        reporter.write("Searching network structure")
        parents = climber.run()

        cpds = {}
        for node in reporter.iter(node_names, desc="Fitting CPDs", unit="node"):
            cpds[node] = scorer.fit_model(node, frozenset(parents[node]))
        self.network = SurveyNetwork(self.survey, nodes, parents, cpds)
        reporter.write(f"Fit complete ({len(self.edges())} learned edges)")

        # Surface any node whose conditional fit collapsed to the unconditional
        # marginal: it will be sampled independently of its parents, so its
        # associations are lost.  This used to fail silently.
        self.degraded_nodes = [
            node for node, cpd in cpds.items()
            if cpd is not None and getattr(cpd, "fallback", None) == "marginal"
            and parents.get(node)
        ]
        if self.degraded_nodes:
            warnings.warn(
                "categorical CPD fell back to the unconditional marginal (parents "
                "dropped) for: " + ", ".join(sorted(self.degraded_nodes)) +
                ". These nodes will not reproduce their associations.",
                stacklevel=2,
            )
        return self

    def _skip_dependency_edges(self, node_names: list[str]) -> dict[str, set[str]]:
        """Deterministic edges implied by skip logic (dep -> the skipped question's
        status/value nodes), matching the edges simulation adds when it orders the
        network.  Given to the search so learned edges never cycle with them."""
        nodeset = set(node_names)
        fixed: dict[str, set[str]] = {n: set() for n in node_names}
        for q in self.survey:
            for dep in q.skip_dependencies():
                if dep not in nodeset:
                    continue
                if q.has_status and q.status_node in nodeset:
                    fixed[q.status_node].add(dep)
                if q.value_node in nodeset:
                    fixed[q.value_node].add(dep)
        return fixed

    def _structure_data(self, data: pd.DataFrame) -> pd.DataFrame:
        if self.structure_sample is None or len(data) <= self.structure_sample:
            return data.reset_index(drop=True)
        rng = np.random.default_rng(self.structure_seed)
        idx = np.sort(rng.choice(len(data), size=self.structure_sample, replace=False))
        return data.iloc[idx].reset_index(drop=True)

    # ------------------------------------------------------------------ #
    def simulate(
        self,
        n: int,
        seed: int | None = None,
        with_status: bool = False,
        progress=None,
    ) -> pd.DataFrame:
        self._require_fit()
        return self.network.simulate(n, seed=seed, with_status=with_status, progress=progress)

    def validate(self, real: pd.DataFrame, sim: pd.DataFrame | None = None,
                 n: int | None = None, seed: int = 0, progress=None) -> ValidationReport:
        self._require_fit()
        if sim is None:
            sim = self.simulate(n or len(real), seed=seed, progress=progress)
        return validate(self.survey, real, sim, progress=progress)

    # ------------------------------------------------------------------ #
    def edges(self) -> list[tuple[str, str]]:
        """Learned directed edges (parent -> child)."""
        self._require_fit()
        return sorted((p, c) for c, ps in self.network.parents.items() for p in ps)

    def describe(self) -> str:
        self._require_fit()
        lines = ["Learned survey network", "-" * 40]
        for node in self.network.order:
            ps = sorted(self.network.parents.get(node, set()))
            arrow = "  <- " + ", ".join(ps) if ps else "  (root)"
            lines.append(f"{node}{arrow}")
        return "\n".join(lines)

    def _require_fit(self):
        if self.network is None:
            raise RuntimeError("call .fit(data) before simulating or validating")
