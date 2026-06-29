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

import pandas as pd

from .knowledge import ExpertKnowledge, build_expert_knowledge
from .network import SurveyNetwork
from .prepare import prepare
from .schema import Survey
from .scoring import Scorer
from .search import HillClimb
from .validation import ValidationReport, validate


class SurveyModel:
    def __init__(self, survey: Survey, knowledge: ExpertKnowledge | None = None,
                 max_parents: int = 4):
        self.survey = survey
        self.user_knowledge = knowledge
        self.max_parents = max_parents
        self.network: SurveyNetwork | None = None
        self.knowledge: ExpertKnowledge | None = None
        self.scorer: Scorer | None = None
        self.degraded_nodes: list[str] = []

    # ------------------------------------------------------------------ #
    def fit(self, data: pd.DataFrame, verbose: bool = False) -> "SurveyModel":
        prepared, nodes = prepare(self.survey, data)
        node_names = list(nodes.keys())

        ek = build_expert_knowledge(self.survey, node_names)
        if self.user_knowledge is not None:
            ek.merge(self.user_knowledge)
        self.knowledge = ek

        scorer = Scorer(prepared, nodes)
        self.scorer = scorer
        climber = HillClimb(node_names, scorer, ek, max_parents=self.max_parents, verbose=verbose)
        parents = climber.run()

        cpds = {}
        for node in node_names:
            cpds[node] = scorer.fit_model(node, frozenset(parents[node]))
        self.network = SurveyNetwork(self.survey, nodes, parents, cpds)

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

    # ------------------------------------------------------------------ #
    def simulate(self, n: int, seed: int | None = None, with_status: bool = False) -> pd.DataFrame:
        self._require_fit()
        return self.network.simulate(n, seed=seed, with_status=with_status)

    def validate(self, real: pd.DataFrame, sim: pd.DataFrame | None = None,
                 n: int | None = None, seed: int = 0) -> ValidationReport:
        self._require_fit()
        if sim is None:
            sim = self.simulate(n or len(real), seed=seed)
        return validate(self.survey, real, sim)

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
