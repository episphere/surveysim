"""A single, self-contained tour of the whole framework.

This one small health-and-wellness survey exercises every major feature so you
can see the full workflow in one place:

* response types
    - ``Continuous``  (gaussian *and* lognormal families)
    - ``Categorical`` (nominal, multi-level)
    - ``Binary``      (two-level yes/no)
    - ``Ordinal``     (ordered scale, plus a non-ordinal "Don't know" escape)
    - ``BoundedCount``(0..n, beta-binomial)
    - ``Count``       (unbounded, hurdle negative-binomial)
* statistical, covariate-dependent missingness (MAR)
* deterministic skip logic (``skip_if``)
* optional user ``ExpertKnowledge`` layered on the auto-derived constraints
* the fit -> simulate -> validate loop, plus ``describe`` / ``edges``

The "real" data is drawn from a known ground-truth process (``generate_real_data``)
so you can watch the framework rediscover its structure, distributions,
missingness and skip behaviour.

Run with::

    python -m examples.health_survey
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from surveysim import (
    Binary,
    BoundedCount,
    Categorical,
    Continuous,
    Count,
    ExpertKnowledge,
    Ordinal,
    Question,
    Survey,
    SurveyModel,
    skip_if,
)

HEALTH_SCALE = ["Poor", "Fair", "Good", "Very good", "Excellent"]


# --------------------------------------------------------------------------- #
# 1. Survey schema -- one Question per column, each showing a different feature
# --------------------------------------------------------------------------- #
def build_survey() -> Survey:
    return Survey([
        # A continuous root that is always observed (missing=False -> no status node).
        Question("age", Continuous(family="gaussian", lower=18, upper=90),
                 missing=False, text="What is your age?"),

        # A nominal categorical answer, always observed.
        Question("region", Categorical(categories=["urban", "suburban", "rural"]),
                 missing=False, text="Where do you live?"),

        # A skewed continuous answer with *statistical* missingness: some people
        # decline to report income, at a rate that depends on other answers (MAR).
        Question("income", Continuous(family="lognormal", lower=0),
                 missing=True, text="What is your annual income?"),

        # An ordered scale.  "Don't know" is not a point on the Poor..Excellent
        # scale, so it is declared `special`: the framework models it on the
        # status node and keeps the value node cleanly ordinal.
        Question("general_health",
                 Ordinal(categories=HEALTH_SCALE, special=["Don't know"]),
                 missing=True, text="How is your health in general?"),

        # A yes/no gate question that drives skip logic below.
        Question("exercises", Binary(),
                 missing=False, text="Do you exercise regularly?"),

        # A bounded count (0..7).  Not applicable unless the respondent exercises.
        Question("exercise_days", BoundedCount(n=7, family="betabinomial"),
                 missing=True,
                 skip_rules=[skip_if(lambda r: r["exercises"] == "no",
                                     depends_on=["exercises"],
                                     description="only people who exercise")],
                 text="Days exercised in the last week?"),

        # A second gate question.
        Question("drinks_alcohol", Binary(),
                 missing=False, text="Do you drink alcohol?"),

        # An unbounded count with a hurdle: many drinkers report 0 in a given
        # week (a separate behavioural process from how much regular drinkers
        # drink).  Not applicable unless the respondent drinks.
        Question("drinks_per_week", Count(family="negbin", hurdle=True),
                 missing=True,
                 skip_rules=[skip_if(lambda r: r["drinks_alcohol"] == "no",
                                     depends_on=["drinks_alcohol"],
                                     description="only people who drink")],
                 text="Alcoholic drinks in a typical week?"),
    ])


# --------------------------------------------------------------------------- #
# 2. Optional expert knowledge (layered on the constraints derived from the
#    schema).  Purely to show the API: encode a domain belief and rule out a
#    causally nonsensical edge.
# --------------------------------------------------------------------------- #
def build_knowledge() -> ExpertKnowledge:
    ek = ExpertKnowledge()
    ek.require("age", "income")        # income should be allowed to depend on age
    ek.forbid("income", "age")         # ...but age is not caused by income
    return ek


# --------------------------------------------------------------------------- #
# 3. Ground-truth generator (stands in for a real survey export)
# --------------------------------------------------------------------------- #
def generate_real_data(n: int = 5000, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(48, 16, n), 18, 90)
    region = rng.choice(["urban", "suburban", "rural"], size=n, p=[0.45, 0.35, 0.20])

    # income: lognormal, rising with age, higher in urban areas
    region_bump = np.select([region == "urban", region == "suburban"], [0.35, 0.15], 0.0)
    log_income = rng.normal(10.2 + 0.012 * (age - 48) + region_bump, 0.5)
    income = np.exp(log_income)
    # MAR missingness: rural respondents are likelier to skip the income question
    p_miss = np.where(region == "rural", 0.22, 0.08)
    income[rng.random(n) < p_miss] = np.nan

    # general health: better with higher income, worse with age
    inc_z = (log_income - log_income.mean()) / log_income.std()
    latent = 0.55 * inc_z - 0.045 * (age - 48) + rng.normal(0, 1.0, n)
    cuts = np.quantile(latent, [0.15, 0.40, 0.70, 0.90])
    health = np.array(HEALTH_SCALE)[np.digitize(latent, cuts)]
    health = health.astype(object)
    health[rng.random(n) < 0.04] = "Don't know"   # non-ordinal escape answer
    health[rng.random(n) < 0.05] = np.nan          # plain missing

    # exercising: healthier and younger people exercise more
    p_ex = 1 / (1 + np.exp(-(0.4 + 0.4 * latent - 0.02 * (age - 48))))
    exercises = np.where(rng.random(n) < p_ex, "yes", "no")
    ex_days = np.full(n, np.nan)
    who = exercises == "yes"
    k = int(who.sum())
    ex_days[who] = rng.binomial(7, rng.beta(2.5, 1.5, k))       # 0..7, skewed high
    ex_days[who & (rng.random(n) < 0.05)] = np.nan              # some missing

    # drinking: more common in urban areas
    p_drink = np.where(region == "urban", 0.72, 0.55)
    drinks_alcohol = np.where(rng.random(n) < p_drink, "yes", "no")
    per_week = np.full(n, np.nan)
    d = drinks_alcohol == "yes"
    kd = int(d.sum())
    # hurdle: ~30% of drinkers had 0 this week; the rest a negbin count
    had_any = rng.random(kd) < 0.70
    counts = rng.negative_binomial(3, 0.35, kd) + 1
    counts[~had_any] = 0
    per_week[d] = counts
    per_week[d & (rng.random(n) < 0.06)] = np.nan              # some missing

    return pd.DataFrame({
        "age": age,
        "region": region,
        "income": income,
        "general_health": health,
        "exercises": exercises,
        "exercise_days": ex_days,
        "drinks_alcohol": drinks_alcohol,
        "drinks_per_week": per_week,
    })


# --------------------------------------------------------------------------- #
# 4. Fit, inspect, simulate, validate
# --------------------------------------------------------------------------- #
def main():
    survey = build_survey()
    real = generate_real_data()
    print(f"Real data: {len(real)} respondents, {len(survey)} questions\n")

    model = SurveyModel(survey, knowledge=build_knowledge(), max_parents=3)
    model.fit(real, verbose=True)

    print("\n" + model.describe())
    print("\nLearned edges:", model.edges())

    sim = model.simulate(len(real), seed=7)
    print("\n" + model.validate(real, sim).summary())


if __name__ == "__main__":
    main()
