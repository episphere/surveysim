"""Demonstrate covariate-dependent statistical missingness.

Ground truth: males answer the income question 80% of the time, females only
40%. The fitted network should reproduce those group-specific answer rates.
"""
import numpy as np
import pandas as pd

from surveysim import Binary, Continuous, Question, Survey, SurveyModel


def make_data(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    sex = np.where(rng.random(n) < 0.5, "male", "female")
    income = np.exp(rng.normal(10.5, 0.4, n))
    p_answer = np.where(sex == "male", 0.80, 0.40)   # <-- the effect to discover
    income[rng.random(n) > p_answer] = np.nan        # MAR: missingness depends on sex
    return pd.DataFrame({"sex": sex, "income": income})


survey = Survey([
    Question("sex", Binary(categories=["female", "male"]), missing=False),
    Question("income", Continuous(family="lognormal"), missing=True),
])

real = make_data()
model = SurveyModel(survey).fit(real)

print("Learned edges:", model.edges())

sim = model.simulate(len(real), seed=1)


def answer_rate(df):
    g = df.groupby("sex")["income"].apply(lambda s: s.notna().mean())
    return {k: round(float(v), 3) for k, v in g.items()}


print("Answer rate by sex (real): ", answer_rate(real))
print("Answer rate by sex (sim):  ", answer_rate(sim))
