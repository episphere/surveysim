"""End-to-end example: a small tobacco-use survey.

Defines the schema (questions, response types, distributions and skip logic),
generates a realistic "real" dataset from a known ground-truth process, fits the
framework, simulates synthetic respondents and validates them.

Run with::

    python -m examples.tobacco_survey
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from surveysim import (
    Binary,
    BoundedCount,
    Continuous,
    Count,
    Question,
    Survey,
    SurveyModel,
    skip_if,
)


# --------------------------------------------------------------------------- #
# 1. Survey schema
# --------------------------------------------------------------------------- #
def build_survey() -> Survey:
    return Survey([
        Question("age", Continuous(family="gaussian", lower=18, upper=95),
                 missing=False, text="What is your age?"),
        Question("income", Continuous(family="lognormal", lower=0),
                 missing=True, text="What is your annual income?"),
        Question("uses_tobacco", Binary(),
                 missing=False, text="Do you currently use tobacco?"),
        Question("tobacco_days", BoundedCount(n=30, family="betabinomial"),
                 missing=True,
                 skip_rules=[skip_if(lambda r: r["uses_tobacco"] == "no",
                                     depends_on=["uses_tobacco"],
                                     description="only tobacco users")],
                 text="Days using tobacco in the last 30 days?"),
        Question("cigs_per_day", Count(family="negbin", hurdle=True),
                 missing=True,
                 skip_rules=[skip_if(lambda r: r["uses_tobacco"] == "no",
                                     depends_on=["uses_tobacco"],
                                     description="only tobacco users")],
                 text="Cigarettes per day?"),
    ])


# --------------------------------------------------------------------------- #
# 2. Ground-truth data generator (stands in for real survey data)
# --------------------------------------------------------------------------- #
def generate_real_data(n: int = 4000, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(45, 16, n), 18, 95)

    # income rises with age, lognormal; ~12% missing (not-at-random-ish)
    income = np.exp(rng.normal(10.3 + 0.012 * (age - 45), 0.5))
    income[rng.random(n) < 0.12] = np.nan

    # younger people more likely to use tobacco
    p_use = 1 / (1 + np.exp(-(0.2 - 0.04 * (age - 45))))
    uses = np.where(rng.random(n) < p_use, "yes", "no")

    days = np.full(n, np.nan)
    cigs = np.full(n, np.nan)
    user = uses == "yes"
    k = user.sum()
    # bounded count of days, skewed toward heavy use
    days[user] = rng.binomial(30, rng.beta(2, 1.2, k))
    # cigarettes/day: hurdle (some users smoke 0 cigs but use other tobacco),
    # otherwise negbin increasing with days used
    mu = np.exp(0.6 + 0.05 * days[user])
    smokes = rng.random(k) < 0.8
    cig = rng.poisson(mu) + 1
    cig[~smokes] = 0
    cigs[user] = cig
    # ~8% of applicable answers missing
    days[user & (rng.random(n) < 0.08)] = np.nan
    cigs[user & (rng.random(n) < 0.08)] = np.nan

    return pd.DataFrame({
        "age": age,
        "income": income,
        "uses_tobacco": uses,
        "tobacco_days": days,
        "cigs_per_day": cigs,
    })


# --------------------------------------------------------------------------- #
# 3. Fit, simulate, validate
# --------------------------------------------------------------------------- #
def main():
    survey = build_survey()
    real = generate_real_data()

    print(f"Real data: {len(real)} respondents\n")
    model = SurveyModel(survey, max_parents=3).fit(real, verbose=True)

    print("\n" + model.describe() + "\n")

    sim = model.simulate(len(real), seed=7)
    report = model.validate(real, sim)
    print(report.summary())


if __name__ == "__main__":
    main()
