"""Constrained greedy hill-climbing DAG search.

Starts from the required edges and repeatedly applies the single best legal
edge operation (add / remove / reverse) until no operation improves the total
decomposable score.  Every candidate graph respects the
:class:`~surveysim.knowledge.ExpertKnowledge` constraints and acyclicity.
"""

from __future__ import annotations

from .knowledge import ExpertKnowledge
from .progress import make_progress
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
        fixed_parents: dict[str, set[str]] | None = None,
        allowed_parents: dict[str, set[str]] | None = None,
        progress=None,
    ):
        self.nodes = list(nodes)
        self.scorer = scorer
        self.ek = knowledge
        self.max_parents = max_parents
        self.max_iter = max_iter
        self.verbose = verbose
        self.progress = make_progress(progress, verbose=verbose)
        self.parents: dict[str, set[str]] = {n: set() for n in self.nodes}
        self.allowed_parents = {
            child: set(ps) for child, ps in (allowed_parents or {}).items()
            if child in self.parents
        } if allowed_parents is not None else None
        # Deterministic skip-dependency edges (child -> forced parents).  They are
        # not learned or scored, but they *are* applied when simulation orders the
        # nodes, so acyclicity must account for them: without this the search can
        # pick a DAG that becomes cyclic once skip edges are layered in.
        self.fixed_parents: dict[str, set[str]] = {n: set() for n in self.nodes}
        for child, ps in (fixed_parents or {}).items():
            if child in self.fixed_parents:
                self.fixed_parents[child] |= {p for p in ps if p in self.parents}

    # -- graph helpers ------------------------------------------------------ #
    def _creates_cycle(self, u: str, v: str) -> bool:
        """Would adding u->v create a cycle? (i.e. is u reachable from v)?

        Reachability follows both learned edges and the fixed skip-dependency
        edges, so a learned edge can never form a cycle with the deterministic
        ordering that simulation imposes.
        """
        stack, seen = [v], set()
        while stack:
            cur = stack.pop()
            if cur == u:
                return True
            for child in self.nodes:
                if child in seen:
                    continue
                if cur in self.parents[child] or cur in self.fixed_parents[child]:
                    seen.add(child)
                    stack.append(child)
        return False

    def _score_node(self, v: str, parents: set[str]) -> float:
        return self.scorer.local_score(v, frozenset(parents))

    def _learned_parent_count(self, v: str, parents: set[str] | None = None) -> int:
        ps = self.parents[v] if parents is None else parents
        return sum(1 for u in ps if (u, v) not in self.ek.required)

    def _candidate_allowed(self, u: str, v: str) -> bool:
        if self.allowed_parents is None:
            return True
        return u in self.allowed_parents.get(v, set())

    def _write_verbose(self, message: str) -> None:
        if self.progress.enabled:
            self.progress.write(message)
        else:
            print(message)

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
        moves = 0
        with self.progress.bar(total=self.max_iter, desc="Structure search", unit="iter") as bar:
            for iteration in range(1, self.max_iter + 1):
                if self.progress.enabled:
                    total = self._candidate_move_count()
                    every = max(1, max(total, 1) // 5)
                    with self.progress.bar(
                        total=total,
                        desc=f"Scoring candidate moves {iteration}",
                        unit="move",
                        leave=False,
                        log_every=every,
                    ) as candidate_bar:
                        best = self._best_move(candidate_bar)
                else:
                    best = self._best_move()
                if best is None or best[0] <= 1e-10:
                    bar.update(1, detail=f"converged after {moves} moves")
                    break
                _, op, u, v = best
                if op == "add":
                    self.parents[v].add(u)
                elif op == "remove":
                    self.parents[v].discard(u)
                elif op == "reverse":
                    self.parents[v].discard(u)
                    self.parents[u].add(v)
                moves += 1
                bar.update(1, detail=f"{moves} moves, gain {best[0]:.3f}")
                if self.verbose:
                    self._write_verbose(f"  {op:7s} {u} -> {v}   (+{best[0]:.3f})")
        return self.parents

    def _candidate_move_count(self) -> int:
        total = 0
        for v in self.nodes:
            cur_parents = self.parents[v]
            # --- additions ---
            if self._learned_parent_count(v, cur_parents) < self.max_parents:
                for u in self.nodes:
                    if u == v or u in cur_parents:
                        continue
                    if not self._candidate_allowed(u, v):
                        continue
                    if not self.ek.allows(u, v):
                        continue
                    if self._creates_cycle(u, v):
                        continue
                    total += 1
            # --- removals & reversals ---
            for u in list(cur_parents):
                if (u, v) in self.ek.required:
                    continue
                total += 1

                if (
                    self.ek.allows(v, u)
                    and self._candidate_allowed(v, u)
                    and self._learned_parent_count(u) < self.max_parents
                ):
                    self.parents[v].discard(u)
                    cyc = self._creates_cycle(v, u)
                    self.parents[v].add(u)
                    if not cyc:
                        total += 1
        return total

    def _best_move(self, candidate_bar=None):
        best = None  # (delta, op, u, v)
        for v in self.nodes:
            cur_parents = self.parents[v]
            base_v = self._score_node(v, cur_parents)
            # --- additions ---
            if self._learned_parent_count(v, cur_parents) < self.max_parents:
                for u in self.nodes:
                    if u == v or u in cur_parents:
                        continue
                    if not self._candidate_allowed(u, v):
                        continue
                    if not self.ek.allows(u, v):
                        continue
                    if self._creates_cycle(u, v):
                        continue
                    delta = self._score_node(v, cur_parents | {u}) - base_v
                    best = _better(best, (delta, "add", u, v))
                    if candidate_bar is not None:
                        candidate_bar.update(1)
            # --- removals & reversals ---
            for u in list(cur_parents):
                if (u, v) in self.ek.required:
                    continue
                delta_rm = self._score_node(v, cur_parents - {u}) - base_v
                best = _better(best, (delta_rm, "remove", u, v))
                if candidate_bar is not None:
                    candidate_bar.update(1)

                if (
                    self.ek.allows(v, u)
                    and self._candidate_allowed(v, u)
                    and self._learned_parent_count(u) < self.max_parents
                ):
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
                        if candidate_bar is not None:
                            candidate_bar.update(1)
        return best


def _better(best, cand):
    if best is None or cand[0] > best[0]:
        return cand
    return best
