"""User-facing survey schema: questions, response types and skip logic.

A user describes their survey declaratively::

    from surveysim import Survey, Question, Categorical, Count, skip_if

    survey = Survey([
        Question("age", Continuous(lower=18, upper=100), missing=False),
        Question("uses_tobacco", Binary()),
        Question("cigs_per_day", Count(family="negbin", hurdle=True),
                 skip_rules=[skip_if(lambda r: r["uses_tobacco"] == "no")]),
    ])

From the schema the framework derives, for every question, a *status* node
(``answered`` / ``missing`` / ``not_applicable``) and a *value* node, encoding
the central design principle of keeping deterministic eligibility, stochastic
missingness and the response distribution separate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from . import models


# --------------------------------------------------------------------------- #
# Response types -- describe a value node's domain + likelihood family
# --------------------------------------------------------------------------- #
class ResponseType:
    """Base class describing the distribution family of a value node."""

    dtype = "numeric"

    def build_model(self) -> models.ConditionalModel:  # pragma: no cover - abstract
        raise NotImplementedError

    def coerce(self, series: pd.Series) -> pd.Series:
        """Coerce a raw data column to the type's natural representation."""
        return series


@dataclass
class Categorical(ResponseType):
    """A nominal categorical answer with a fixed set of ``categories``.

    ``categories`` may be ``None`` to infer the levels from the data.
    """

    categories: list | None = None
    dtype = "categorical"

    def build_model(self):
        return models.CategoricalModel()

    def coerce(self, series):
        return series.astype("object")


@dataclass
class Binary(Categorical):
    """Convenience for a two-level categorical (defaults to yes/no)."""

    categories: list | None = field(default_factory=lambda: ["no", "yes"])


@dataclass
class Continuous(ResponseType):
    """A continuous numeric answer.

    family: ``gaussian`` | ``lognormal`` | ``gamma``.
    """

    family: str = "gaussian"
    lower: float | None = None
    upper: float | None = None

    def build_model(self):
        cls = {
            "gaussian": models.GaussianModel,
            "lognormal": models.LogNormalModel,
            "gamma": models.GammaModel,
        }[self.family]
        return cls(lower=self.lower, upper=self.upper)

    def coerce(self, series):
        return pd.to_numeric(series, errors="coerce")


@dataclass
class Count(ResponseType):
    """An unbounded non-negative count answer.

    family: ``poisson`` | ``negbin``.  Set ``hurdle=True`` to model zeros as a
    separate behavioural process (a two-part hurdle model).
    """

    family: str = "negbin"
    hurdle: bool = False
    lower: float | None = 0
    upper: float | None = None

    def build_model(self):
        base = {"poisson": models.PoissonModel, "negbin": models.NegBinModel}[self.family]
        if self.hurdle:
            return models.HurdleModel(base, lower=self.lower, upper=self.upper)
        return base(lower=self.lower, upper=self.upper)

    def coerce(self, series):
        return pd.to_numeric(series, errors="coerce")


@dataclass
class Ordinal(ResponseType):
    """An ordered categorical answer (e.g. Never < Rarely < ... < Always).

    ``categories`` lists the substantive levels from lowest to highest.  This
    order is **required** -- it is expert knowledge about the response domain and
    cannot be inferred from the data -- and defines the cumulative-logit
    (proportional-odds) structure used to model the value.

    ``special`` lists observed-but-non-ordinal answers, such as ``"Don't know"``
    or ``"Unavailable/Unknown"``, that do not belong on the ordinal scale.  These
    are modelled on the question's *status* node as their own response
    disposition rather than as ordinal values, keeping the value distribution
    cleanly ordered (and avoiding the separation that a nominal multinomial would
    hit on a rare escape category).
    """

    categories: list | None = None
    special: list = field(default_factory=list)
    dtype = "ordinal"

    def __post_init__(self):
        if not self.categories:
            raise ValueError("Ordinal requires an explicit ordered `categories` list")

    def build_model(self):
        return models.OrdinalModel(categories=list(self.categories))

    def coerce(self, series):
        return series.astype("object")


@dataclass
class BoundedCount(ResponseType):
    """A bounded count answer in ``0..n`` (e.g. days in the last month).

    family: ``binomial`` | ``betabinomial``.
    """

    n: int = 30
    family: str = "betabinomial"
    lower: float | None = 0

    def build_model(self):
        cls = {"binomial": models.BinomialModel, "betabinomial": models.BetaBinomialModel}[self.family]
        return cls(n_trials=self.n, lower=self.lower, upper=self.n)

    def coerce(self, series):
        return pd.to_numeric(series, errors="coerce")


# --------------------------------------------------------------------------- #
# Skip logic
# --------------------------------------------------------------------------- #
@dataclass
class SkipRule:
    """A deterministic eligibility rule.

    ``predicate`` receives a mapping of already-known answers (a row) and
    returns ``True`` when the question is *not applicable* and should take
    status ``not_applicable``.  ``depends_on`` lists the question names the rule
    reads, which the framework uses to order evaluation and to keep skip-driven
    relationships out of statistical learning.
    """

    predicate: Callable[[dict], bool]
    depends_on: tuple[str, ...] = ()
    description: str = ""

    def applies(self, row) -> bool:
        try:
            return bool(self.predicate(row))
        except Exception:
            return False


def skip_if(predicate, depends_on=(), description="") -> SkipRule:
    """Helper to build a :class:`SkipRule` from a predicate."""
    return SkipRule(predicate=predicate, depends_on=tuple(depends_on), description=description)


# --------------------------------------------------------------------------- #
# Questions and surveys
# --------------------------------------------------------------------------- #
@dataclass
class Question:
    """A single survey question.

    Parameters
    ----------
    name : str
        Column name in the data and value-node name in the network.
    response : ResponseType
        The value distribution family / domain.
    missing : bool
        Whether the answer may be statistically *missing* (modelled).
    skip_rules : list[SkipRule]
        Deterministic eligibility rules producing ``not_applicable``.
    text : str
        Human-readable question text (documentation only).
    """

    name: str
    response: ResponseType
    missing: bool = True
    skip_rules: list[SkipRule] = field(default_factory=list)
    text: str = ""

    @property
    def has_status(self) -> bool:
        """A status node exists when the answer can be missing, skipped, or carry
        a special non-ordinal disposition (e.g. "Don't know")."""
        return self.missing or bool(self.skip_rules) or bool(self.special_values)

    @property
    def can_skip(self) -> bool:
        return bool(self.skip_rules)

    @property
    def special_values(self) -> list:
        """Observed-but-non-ordinal answers modelled on the status node."""
        return list(getattr(self.response, "special", None) or [])

    @property
    def status_node(self) -> str:
        return f"{self.name}__status"

    @property
    def value_node(self) -> str:
        return self.name

    def skip_dependencies(self) -> set[str]:
        deps: set[str] = set()
        for r in self.skip_rules:
            deps.update(r.depends_on)
        return deps

    def is_not_applicable(self, row) -> bool:
        return any(r.applies(row) for r in self.skip_rules)


class Survey:
    """A collection of questions defining the survey schema."""

    def __init__(self, questions: list[Question]):
        self.questions = list(questions)
        seen = set()
        for q in self.questions:
            if q.name in seen:
                raise ValueError(f"duplicate question name: {q.name}")
            seen.add(q.name)
        self._by_name = {q.name: q for q in self.questions}

    def __iter__(self):
        return iter(self.questions)

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, name) -> Question:
        return self._by_name[name]

    @property
    def names(self) -> list[str]:
        return [q.name for q in self.questions]

    def value_nodes(self) -> list[str]:
        return [q.value_node for q in self.questions]

    def status_nodes(self) -> list[str]:
        return [q.status_node for q in self.questions if q.has_status]
