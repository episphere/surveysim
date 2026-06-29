"""surveysim -- simulate realistic survey data with Bayesian networks.

A general-purpose framework for the workflow described in PROJECT.md: declare a
survey schema (questions, response types, distributions and skip logic), let the
framework learn a constrained Bayesian network over status/value node pairs, fit
the conditional distributions, simulate synthetic respondents and validate them.

Quick start
-----------
>>> from surveysim import Survey, Question, Continuous, Binary, Count, BoundedCount, skip_if, SurveyModel
>>> survey = Survey([...])
>>> model = SurveyModel(survey).fit(real_df)
>>> synthetic = model.simulate(10_000)
>>> print(model.validate(real_df, synthetic))
"""

from .knowledge import ExpertKnowledge
from .model import SurveyModel
from .schema import (
    Binary,
    BoundedCount,
    Categorical,
    Continuous,
    Count,
    Ordinal,
    Question,
    ResponseType,
    SkipRule,
    Survey,
    skip_if,
)
from .validation import ValidationReport, validate

__all__ = [
    "Survey",
    "Question",
    "ResponseType",
    "Categorical",
    "Binary",
    "Continuous",
    "Count",
    "BoundedCount",
    "Ordinal",
    "SkipRule",
    "skip_if",
    "ExpertKnowledge",
    "SurveyModel",
    "validate",
    "ValidationReport",
]

__version__ = "0.1.0"
