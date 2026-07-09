"""The fitted Bayesian network and the simulation procedure.

Simulation walks the nodes in an order that respects both the learned edges and
the skip-logic dependencies, and keeps the three processes separate:

1. **deterministic eligibility** -- skip rules decide ``not_applicable`` rows;
2. **stochastic missingness** -- the status CPD draws ``answered`` / ``missing``
   on the remaining (applicable) rows;
3. **response value** -- the value CPD draws a number/category only where the
   status came out ``answered``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .prepare import ANSWERED, MISSING, NOT_APPLICABLE, Node
from .progress import make_progress
from .schema import Survey


class SurveyNetwork:
    def __init__(
        self,
        survey: Survey,
        nodes: dict[str, Node],
        parents: dict[str, set[str]],
        cpds: dict[str, object],
    ):
        self.survey = survey
        self.nodes = nodes
        self.parents = parents
        self.cpds = cpds
        self.order = self._topological_order()

    # ------------------------------------------------------------------ #
    def _topological_order(self) -> list[str]:
        # combine learned edges with skip-logic dependencies so a status node
        # is always sampled after the value nodes its skip rules read.
        edges: dict[str, set[str]] = {n: set(self.parents.get(n, set())) for n in self.nodes}
        for q in self.survey:
            for dep in q.skip_dependencies():
                if q.has_status and dep in self.nodes:
                    edges[q.status_node].add(dep)
                if dep in self.nodes:
                    edges[q.value_node].add(dep)
        order, seen, temp = [], set(), set()

        def visit(n):
            if n in seen:
                return
            if n in temp:
                return  # ignore back-edge (skip-dep cycles shouldn't happen)
            temp.add(n)
            for p in edges.get(n, set()):
                if p in self.nodes:
                    visit(p)
            temp.discard(n)
            seen.add(n)
            order.append(n)

        # Visit the declared schema sequence for stable output; parent visits
        # above still enforce the learned graph and skip dependencies.
        for q in self.survey:
            if q.has_status:
                visit(q.status_node)
            visit(q.value_node)
        return order

    # ------------------------------------------------------------------ #
    def simulate(
        self,
        n: int,
        seed: int | None = None,
        with_status: bool = False,
        progress=None,
    ) -> pd.DataFrame:
        reporter = make_progress(progress)
        rng = np.random.default_rng(seed)
        frame = pd.DataFrame(index=range(n))

        reporter.write(f"Simulating responses ({n} rows, {len(self.order)} nodes)")
        for node in reporter.iter(self.order, desc="Simulating responses", unit="node"):
            meta = self.nodes[node]
            q = meta.question
            if meta.kind == "status":
                status = self._sample_status(node, q, frame, rng, n)
                frame[node] = status
            else:
                frame[node] = self._sample_value(node, q, frame, rng, n)

        value_cols = self.survey.value_nodes()
        out = frame[value_cols].copy()
        if with_status:
            for q in self.survey:
                if q.has_status:
                    out[q.status_node] = frame[q.status_node]
        reporter.write(f"Simulation complete ({len(out)} rows)")
        return out

    def _sample_status(self, node, q, frame, rng, n):
        # 1. deterministic eligibility from skip rules
        status = np.full(n, ANSWERED, dtype=object)
        if q.can_skip:
            answers = frame[self.survey.value_nodes()] if set(self.survey.value_nodes()) <= set(frame.columns) else frame
            records = answers.to_dict("records")
            na = np.array([q.is_not_applicable(r) for r in records])
            status[na] = NOT_APPLICABLE
        else:
            na = np.zeros(n, dtype=bool)

        # 2. stochastic answered/missing on applicable rows
        cpd = self.cpds.get(node)
        applic = ~na
        if cpd is not None and applic.any():
            parents = self._parent_frame(node, frame, applic)
            drawn = cpd.sample(parents, rng)
            status[applic] = drawn
        return status

    def _sample_value(self, node, q, frame, rng, n):
        out = np.full(n, np.nan, dtype=object)
        if q.has_status:
            status = frame[q.status_node].to_numpy()
            answered = (status == ANSWERED)
        else:
            status = None
            answered = np.ones(n, dtype=bool)
        cpd = self.cpds.get(node)
        if cpd is not None and answered.any():
            parents = self._parent_frame(node, frame, answered)
            out[answered] = cpd.sample(parents, rng)
        # observed special responses ("Don't know") live on the status node;
        # write them back as their literal label so the value column is complete.
        if status is not None:
            for sv in q.special_values:
                out[status == sv] = sv
        return out

    def _parent_frame(self, node, frame, mask):
        cols = sorted(self.parents.get(node, set()))
        sub = frame.loc[mask, cols] if cols else frame.loc[mask, []]
        return sub.reset_index(drop=True)
