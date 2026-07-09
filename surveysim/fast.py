"""Fast approximate structure scoring.

This module is intentionally narrower than :mod:`surveysim.models`: it is used
only to choose a sparse graph structure.  Final CPDs are still fit with the
schema-defined distribution families.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .knowledge import ExpertKnowledge
from .prepare import Node
from .progress import make_progress
from .search import HillClimb


class FastProxyScorer:
    """Cheap local scorer for structure learning.

    Every target is scored with a Gaussian least-squares proxy on compact encoded
    parent features.  Categorical targets are represented by one-hot dummy
    columns, which keeps the score mostly insensitive to arbitrary category
    labels while remaining much cheaper than repeated multinomial-logit fits.
    """

    def __init__(self, prepared: pd.DataFrame, nodes: dict[str, Node]):
        self.prepared = prepared
        self.nodes = nodes
        self._node_index = {node: i for i, node in enumerate(nodes)}
        self._cache: dict[tuple[str, frozenset], float] = {}

    def local_score(self, node: str, parents: frozenset) -> float:
        key = (node, parents)
        if key not in self._cache:
            self._cache[key] = self._score(node, parents)
        return self._cache[key]

    def _score(self, node: str, parents: frozenset) -> float:
        meta = self.nodes[node]
        mask = np.asarray(meta.mask, dtype=bool)
        y = self.prepared.loc[mask, meta.target_col].reset_index(drop=True)
        Y, ok = self._target_matrix(y, meta.dtype)
        if len(Y) < 2 or Y.shape[1] == 0:
            return -1e18

        parent_cols = self._parent_cols(parents)
        parent_frame = self.prepared.loc[mask, parent_cols].reset_index(drop=True)
        parent_frame = parent_frame.loc[ok].reset_index(drop=True)
        X = self._design_matrix(parent_frame)
        if len(X) != len(Y):
            return -1e18

        try:
            coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
            resid = Y - X @ coef
        except Exception:
            return -1e18

        n = len(Y)
        sse = np.sum(resid * resid, axis=0)
        var = np.clip(sse / max(n, 1), 1e-9, None)
        loglik = float(-0.5 * n * np.sum(np.log(2 * np.pi * var) + 1.0))
        n_params = X.shape[1] * Y.shape[1]
        return loglik - 0.5 * n_params * np.log(max(n, 1))

    def _parent_cols(self, parents: frozenset) -> list[str]:
        return sorted(parents, key=lambda p: self._node_index.get(p, len(self._node_index)))

    def _target_matrix(self, y: pd.Series, dtype: str) -> tuple[np.ndarray, np.ndarray]:
        if dtype == "numeric":
            vals = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(vals)
            return vals[ok, None], ok

        s = y.astype("object")
        ok = ~s.isna().to_numpy()
        s = s.loc[ok].reset_index(drop=True)
        levels = sorted(pd.unique(s).tolist(), key=lambda value: str(value))
        if len(levels) <= 1:
            return np.zeros((len(s), 0)), ok

        cols = []
        for level in levels[1:]:
            cols.append((s == level).to_numpy(dtype=float))
        return np.column_stack(cols), ok

    def _design_matrix(self, parents: pd.DataFrame) -> np.ndarray:
        n = len(parents)
        cols = [np.ones(n)]
        for col in parents.columns:
            meta = self.nodes.get(col)
            if meta is not None and meta.dtype == "numeric":
                values = pd.to_numeric(parents[col], errors="coerce").to_numpy(dtype=float)
                na = ~np.isfinite(values)
                mean = float(np.nanmean(values)) if len(values) else 0.0
                if not np.isfinite(mean):
                    mean = 0.0
                cols.append(np.where(na, mean, values) - mean)
                if na.any():
                    cols.append(na.astype(float))
            else:
                s = parents[col].astype("object").where(~parents[col].isna(), "__NA__")
                levels = sorted(pd.unique(s).tolist(), key=lambda value: str(value))
                for level in levels[1:]:
                    cols.append((s == level).to_numpy(dtype=float))
        return np.column_stack(cols)


def screen_candidate_parents(
    node_names: list[str],
    scorer: FastProxyScorer,
    knowledge: ExpertKnowledge,
    *,
    max_parents: int,
    candidate_parents: int | None,
    fixed_parents: dict[str, set[str]] | None = None,
    progress=None,
) -> dict[str, set[str]] | None:
    """Return sparse learned-parent candidates for each child.

    Required edges are already present in the temporary graph and are excluded
    from the learned-parent candidate list.  ``None`` means no screening.
    """

    if candidate_parents is None:
        return None
    if candidate_parents < 0:
        raise ValueError("candidate_parents must be non-negative or None")

    reporter = make_progress(progress)
    climber = HillClimb(
        node_names,
        scorer,
        knowledge,
        max_parents=max_parents,
        fixed_parents=fixed_parents,
    )
    climber._add_required()

    allowed: dict[str, set[str]] = {node: set() for node in node_names}
    for child in reporter.iter(node_names, desc="Screening candidate parents", unit="node"):
        cur = climber.parents[child]
        if climber._learned_parent_count(child, cur) >= max_parents:
            continue
        base = scorer.local_score(child, frozenset(cur))
        scored: list[tuple[float, str]] = []
        for parent in node_names:
            if parent == child or parent in cur:
                continue
            if not knowledge.allows(parent, child):
                continue
            if climber._creates_cycle(parent, child):
                continue
            delta = scorer.local_score(child, frozenset(cur | {parent})) - base
            scored.append((delta, parent))
        scored.sort(key=lambda item: item[0], reverse=True)
        allowed[child] = {parent for _, parent in scored[:candidate_parents]}
    return allowed
