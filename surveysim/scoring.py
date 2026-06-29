"""Decomposable local structure score.

The score of a DAG is the sum of per-node local scores.  A node's local score
is the BIC-penalised log-likelihood of its (schema-defined) conditional model
fitted on the rows where the node is *observed*:

* a **status** node is scored on its *applicable* rows (predicting
  ``answered`` vs ``missing``); deterministic ``not_applicable`` rows are
  excluded because they carry no statistical information;
* a **value** node is scored only on rows where its status is ``answered`` --
  the masked-value scoring the project calls for, so skipped / missing rows are
  never treated as ordinary values.

Because each node's mask is independent of its parents, the score is
decomposable and results are cached by ``(node, frozenset(parents))``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .prepare import Node


class Scorer:
    def __init__(self, prepared: pd.DataFrame, nodes: dict[str, Node]):
        self.prepared = prepared
        self.nodes = nodes
        self._cache: dict[tuple[str, frozenset], float] = {}
        self._model_cache: dict[tuple[str, frozenset], object] = {}

    def local_score(self, node: str, parents: frozenset) -> float:
        key = (node, parents)
        if key not in self._cache:
            model = self._fit(node, parents)
            self._cache[key] = model.local_score() if model is not None else -1e18
        return self._cache[key]

    def fit_model(self, node: str, parents: frozenset):
        """Fit and return the conditional model (used for final CPDs)."""
        return self._fit(node, parents, store=True)

    def _fit(self, node: str, parents: frozenset, store: bool = False):
        meta = self.nodes[node]
        mask = meta.mask
        y = self.prepared.loc[mask, meta.target_col]
        parent_cols = [p for p in parents]
        X = self.prepared.loc[mask, parent_cols] if parent_cols else self.prepared.loc[mask, []]
        if len(y) < 2:
            return None
        model = meta.make_model()
        try:
            model.fit(y.reset_index(drop=True), X.reset_index(drop=True))
        except Exception:
            return None
        if store:
            self._model_cache[(node, parents)] = model
        return model
