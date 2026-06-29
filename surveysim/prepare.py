"""Turn a raw answer table into status/value node columns.

Given the survey schema and a DataFrame with one column per question, this
module derives, for every question, the deterministic ``not_applicable`` rows
(from skip logic), the ``missing`` rows, and the ``answered`` rows, and exposes
each node together with the row mask on which it should be scored and fitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .schema import Question, Survey

ANSWERED, MISSING, NOT_APPLICABLE = "answered", "missing", "not_applicable"


@dataclass
class Node:
    name: str
    kind: str  # "status" | "value"
    dtype: str  # "categorical" | "numeric"
    question: Question
    make_model: Callable
    target_col: str
    mask: np.ndarray  # rows used for scoring / fitting


def applicability(survey: Survey, raw: pd.DataFrame) -> pd.DataFrame:
    """Boolean frame: ``True`` where a question is applicable (not skipped)."""
    rows = raw.to_dict("records")
    out = {}
    for q in survey:
        if q.can_skip:
            out[q.name] = np.array([not q.is_not_applicable(r) for r in rows])
        else:
            out[q.name] = np.ones(len(raw), dtype=bool)
    return pd.DataFrame(out, index=raw.index)


def prepare(survey: Survey, raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Node]]:
    """Build the prepared node frame and node metadata.

    Returns
    -------
    prepared : DataFrame
        ``<question>`` columns hold coerced values (NaN where not answered);
        ``<question>__status`` columns hold the 3-state status for every row.
    nodes : dict[str, Node]
    """
    raw = raw.reset_index(drop=True)
    applic = applicability(survey, raw)
    prepared = pd.DataFrame(index=raw.index)
    nodes: dict[str, Node] = {}

    for q in survey:
        values = q.response.coerce(raw[q.name]) if q.name in raw else pd.Series(np.nan, index=raw.index)
        values = values.reset_index(drop=True)
        is_applic = applic[q.name].to_numpy()
        observed = ~_isna(values)
        specials = q.special_values
        special_mask = (values.isin(specials).to_numpy() & observed) if specials \
            else np.zeros(len(values), dtype=bool)

        _check_ordinal_levels(q, values, observed, specials)

        if q.has_status:
            # Response disposition: deterministic not_applicable, then an observed
            # special answer ("Don't know"), then answered vs missing.  Specials
            # live on the status node so the value node stays cleanly ordinal.
            vals = values.to_numpy()
            status = np.where(
                ~is_applic, NOT_APPLICABLE,
                np.where(special_mask, vals, np.where(observed, ANSWERED, MISSING)),
            )
            status = pd.Series(status, index=raw.index)
            prepared[q.status_node] = status
            answered = (status.to_numpy() == ANSWERED)
            # value is only meaningful where a substantive answer was given
            prepared[q.value_node] = values.where(pd.Series(answered, index=values.index))

            nodes[q.status_node] = Node(
                name=q.status_node, kind="status", dtype="categorical", question=q,
                make_model=_categorical_model,
                target_col=q.status_node, mask=is_applic,
            )
            value_mask = answered
        else:
            prepared[q.value_node] = values
            value_mask = np.ones(len(raw), dtype=bool)

        nodes[q.value_node] = Node(
            name=q.value_node, kind="value", dtype=q.response.dtype, question=q,
            make_model=q.response.build_model, target_col=q.value_node, mask=value_mask,
        )

    return prepared, nodes


def _categorical_model():
    from .models import CategoricalModel

    return CategoricalModel()


def _check_ordinal_levels(q, values, observed, specials) -> None:
    """Fail loudly if an ordinal column holds a value that was neither declared
    in its order nor listed as a special -- usually a typo or an unexpected code."""
    if q.response.dtype != "ordinal":
        return
    declared = set(q.response.categories) | set(specials)
    seen = set(pd.Series(values[observed]).unique())
    unknown = seen - declared
    if unknown:
        raise ValueError(
            f"{q.name}: values not in the declared ordinal order or special list: "
            f"{sorted(map(str, unknown))}"
        )


def _isna(s: pd.Series) -> np.ndarray:
    return s.isna().to_numpy()
