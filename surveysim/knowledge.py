"""Expert knowledge: required and forbidden edges for structure learning.

Most constraints are derived automatically from the schema, encoding the
separation between deterministic eligibility, missingness and response value:

* **required** ``Q_status -> Q_value`` -- a value depends on whether it was
  answered;
* **forbidden** ``Q_value -> Q_status`` -- a value cannot cause its own status;
* **skip-driven** relationships -- relationships that are purely deterministic
  skip logic are kept out of the statistical search (they are applied at
  simulation time instead).

Users may add their own required / forbidden edges on top.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .schema import Survey


@dataclass
class ExpertKnowledge:
    required: set[tuple[str, str]] = field(default_factory=set)
    forbidden: set[tuple[str, str]] = field(default_factory=set)

    def require(self, u: str, v: str) -> "ExpertKnowledge":
        self.required.add((u, v))
        return self

    def forbid(self, u: str, v: str) -> "ExpertKnowledge":
        self.forbidden.add((u, v))
        return self

    def allows(self, u: str, v: str) -> bool:
        return (u, v) not in self.forbidden and u != v

    def merge(self, other: "ExpertKnowledge") -> "ExpertKnowledge":
        self.required |= other.required
        self.forbidden |= other.forbidden
        return self


def build_expert_knowledge(survey: Survey, nodes: list[str]) -> ExpertKnowledge:
    """Derive the default constraints implied by the schema."""
    ek = ExpertKnowledge()
    nodeset = set(nodes)

    for q in survey:
        if q.has_status and q.status_node in nodeset and q.value_node in nodeset:
            ek.require(q.status_node, q.value_node)
            ek.forbid(q.value_node, q.status_node)

    # skip-logic dependencies are deterministic -> keep them out of the search
    for q in survey:
        for dep in q.skip_dependencies():
            for tgt in (q.status_node, q.value_node):
                if tgt in nodeset and dep in nodeset:
                    ek.forbid(dep, tgt)
                    ek.forbid(tgt, dep)
                dep_status = f"{dep}__status"
                if tgt in nodeset and dep_status in nodeset:
                    ek.forbid(dep_status, tgt)
                    ek.forbid(tgt, dep_status)

    # never let a value node point into its own status (already added) and
    # forbid status->status of the *same* question is impossible (one node).
    return ek
