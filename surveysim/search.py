"""Constrained greedy hill-climbing DAG search.

Starts from the required edges and repeatedly applies the single best legal
edge operation (add / remove / reverse) until no operation improves the total
decomposable score.  Every candidate graph respects the
:class:`~surveysim.knowledge.ExpertKnowledge` constraints and acyclicity.
"""

from __future__ import annotations

from .knowledge import ExpertKnowledge
from .scoring import Scorer


class HillClimb:
    def __init__(
        self,
        nodes: list[str],
        scorer: Scorer,
        knowledge: ExpertKnowledge,
        max_parents: int = 4,
        max_iter: int = 500,
        verbose: bool = False,
    ):
        self.nodes = list(nodes)
        self.scorer = scorer
        self.ek = knowledge
        self.max_parents = max_parents
        self.max_iter = max_iter
        self.verbose = verbose
        self.parents: dict[str, set[str]] = {n: set() for n in self.nodes}

    # -- graph helpers ------------------------------------------------------ #
    def _creates_cycle(self, u: str, v: str) -> bool:
        """Would adding u->v create a cycle? (i.e. is u reachable from v)."""
        stack, seen = [v], set()
        while stack:
            cur = stack.pop()
            if cur == u:
                return True
            for child in self.nodes:
                if cur in self.parents[child] and child not in seen:
                    seen.add(child)
                    stack.append(child)
        return False

    def _score_node(self, v: str, parents: set[str]) -> float:
        return self.scorer.local_score(v, frozenset(parents))

    # -- initialisation ----------------------------------------------------- #
    def _add_required(self):
        for (u, v) in self.ek.required:
            if u in self.parents.get(v, set()):
                continue
            if v in self.parents and not self._creates_cycle(u, v):
                self.parents[v].add(u)

    # -- main loop ---------------------------------------------------------- #
    def run(self) -> dict[str, set[str]]:
        self._add_required()
        for _ in range(self.max_iter):
            best = self._best_move()
            if best is None or best[0] <= 1e-10:
                break
            _, op, u, v = best
            if op == "add":
                self.parents[v].add(u)
            elif op == "remove":
                self.parents[v].discard(u)
            elif op == "reverse":
                self.parents[v].discard(u)
                self.parents[u].add(v)
            if self.verbose:
                print(f"  {op:7s} {u} -> {v}   (+{best[0]:.3f})")
        return self.parents

    def _best_move(self):
        best = None  # (delta, op, u, v)
        for v in self.nodes:
            cur_parents = self.parents[v]
            base_v = self._score_node(v, cur_parents)
            # --- additions ---
            if len(cur_parents) < self.max_parents:
                for u in self.nodes:
                    if u == v or u in cur_parents:
                        continue
                    if not self.ek.allows(u, v):
                        continue
                    if self._creates_cycle(u, v):
                        continue
                    delta = self._score_node(v, cur_parents | {u}) - base_v
                    best = _better(best, (delta, "add", u, v))
            # --- removals & reversals ---
            for u in list(cur_parents):
                if (u, v) in self.ek.required:
                    continue
                delta_rm = self._score_node(v, cur_parents - {u}) - base_v
                best = _better(best, (delta_rm, "remove", u, v))

                if self.ek.allows(v, u) and len(self.parents[u]) < self.max_parents:
                    # reverse u->v to v->u
                    self.parents[v].discard(u)
                    cyc = self._creates_cycle(v, u)
                    self.parents[v].add(u)
                    if not cyc:
                        base_u = self._score_node(u, self.parents[u])
                        new_v = self._score_node(v, cur_parents - {u})
                        new_u = self._score_node(u, self.parents[u] | {v})
                        delta_rev = (new_v + new_u) - (base_v + base_u)
                        best = _better(best, (delta_rev, "reverse", u, v))
        return best


def _better(best, cand):
    if best is None or cand[0] > best[0]:
        return cand
    return best
