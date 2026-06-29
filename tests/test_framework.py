"""Tests for the surveysim framework.

Runs under pytest (``pytest tests``) or standalone (``python tests/test_framework.py``).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from surveysim import (  # noqa: E402
    Binary,
    BoundedCount,
    Continuous,
    Count,
    ExpertKnowledge,
    Question,
    Survey,
    SurveyModel,
    skip_if,
)
from surveysim.knowledge import build_expert_knowledge  # noqa: E402
from surveysim.models import (  # noqa: E402
    BetaBinomialModel,
    BinomialModel,
    CategoricalModel,
    GammaModel,
    GaussianModel,
    HurdleModel,
    LogNormalModel,
    NegBinModel,
    PoissonModel,
)
from surveysim.prepare import ANSWERED, MISSING, NOT_APPLICABLE, prepare  # noqa: E402
from surveysim.scoring import Scorer  # noqa: E402
from surveysim.search import HillClimb  # noqa: E402


# --------------------------------------------------------------------------- #
# schema
# --------------------------------------------------------------------------- #
def test_status_node_creation():
    q_plain = Question("a", Continuous(), missing=False)
    q_missing = Question("b", Continuous(), missing=True)
    q_skip = Question("c", Continuous(), missing=False,
                      skip_rules=[skip_if(lambda r: True, depends_on=["a"])])
    assert not q_plain.has_status
    assert q_missing.has_status and not q_missing.can_skip
    assert q_skip.has_status and q_skip.can_skip
    assert q_skip.skip_dependencies() == {"a"}


def test_survey_lookup_and_nodes():
    survey = Survey([Question("a", Continuous()), Question("b", Binary())])
    assert survey["a"].name == "a"
    assert survey.names == ["a", "b"]
    assert survey.value_nodes() == ["a", "b"]


# --------------------------------------------------------------------------- #
# data preparation
# --------------------------------------------------------------------------- #
def test_prepare_status_derivation():
    survey = Survey([
        Question("use", Binary(), missing=False),
        Question("amount", Count(), missing=True,
                 skip_rules=[skip_if(lambda r: r["use"] == "no", depends_on=["use"])]),
    ])
    raw = pd.DataFrame({
        "use": ["yes", "yes", "no"],
        "amount": [5.0, np.nan, np.nan],
    })
    prepared, nodes = prepare(survey, raw)
    status = prepared["amount__status"].tolist()
    assert status == [ANSWERED, MISSING, NOT_APPLICABLE]
    # value node mask = answered rows only
    assert nodes["amount"].mask.tolist() == [True, False, False]
    # not-applicable value is masked out
    assert pd.isna(prepared["amount"].iloc[2])


# --------------------------------------------------------------------------- #
# expert knowledge
# --------------------------------------------------------------------------- #
def test_expert_knowledge_constraints():
    survey = Survey([
        Question("a", Continuous(), missing=False),
        Question("b", Count(), missing=True),
    ])
    _, nodes = prepare(survey, pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, np.nan]}))
    ek = build_expert_knowledge(survey, list(nodes))
    assert ("b__status", "b") in ek.required          # status -> value required
    assert not ek.allows("b", "b__status")            # value -> status forbidden
    assert ek.allows("b", "a")                        # no question-order constraint
    assert ek.allows("a", "b")


def test_skip_relationships_excluded_from_search():
    survey = Survey([
        Question("smoker", Binary(), missing=False),
        Question("cigs", Count(), missing=True,
                 skip_rules=[skip_if(lambda r: r["smoker"] == "no", depends_on=["smoker"])]),
    ])
    _, nodes = prepare(survey, pd.DataFrame({
        "smoker": ["yes", "no", "yes"],
        "cigs": [3.0, np.nan, np.nan],
    }))
    ek = build_expert_knowledge(survey, list(nodes))
    assert not ek.allows("smoker", "cigs__status")
    assert not ek.allows("cigs__status", "smoker")


# --------------------------------------------------------------------------- #
# distribution families fit + sample in range
# --------------------------------------------------------------------------- #
def _empty(n):
    return pd.DataFrame(index=range(n))


def test_distribution_families():
    rng = np.random.default_rng(0)
    n = 500
    par = _empty(n)

    gm = GaussianModel(lower=0).fit(pd.Series(rng.normal(5, 2, n)), par)
    assert (gm.sample(_empty(50), rng) >= 0).all()

    ln = LogNormalModel().fit(pd.Series(np.exp(rng.normal(1, 0.5, n))), par)
    assert (ln.sample(_empty(50), rng) > 0).all()

    ga = GammaModel(lower=0).fit(pd.Series(rng.gamma(2, 2, n)), par)
    assert (ga.sample(_empty(50), rng) >= 0).all()

    po = PoissonModel().fit(pd.Series(rng.poisson(3, n)), par)
    assert (po.sample(_empty(50), rng) >= 0).all()

    nb = NegBinModel().fit(pd.Series(rng.negative_binomial(3, 0.4, n)), par)
    assert (nb.sample(_empty(50), rng) >= 0).all()

    bn = BinomialModel(n_trials=30).fit(pd.Series(rng.binomial(30, 0.3, n)), par)
    s = bn.sample(_empty(50), rng)
    assert (s >= 0).all() and (s <= 30).all()

    bb = BetaBinomialModel(n_trials=30).fit(pd.Series(rng.binomial(30, rng.beta(2, 2, n))), par)
    s = bb.sample(_empty(50), rng)
    assert (s >= 0).all() and (s <= 30).all()

    cat = CategoricalModel().fit(pd.Series(rng.choice(["x", "y", "z"], n)), par)
    assert set(cat.sample(_empty(50), rng)) <= {"x", "y", "z"}

    hu = HurdleModel(NegBinModel).fit(pd.Series(np.where(rng.random(n) < 0.4, 0, rng.poisson(5, n) + 1)), par)
    assert (hu.sample(_empty(50), rng) >= 0).all()


def test_conditional_dependence_recovered():
    """A model with a parent should beat one without when the parent matters."""
    rng = np.random.default_rng(1)
    n = 800
    x = rng.normal(0, 1, n)
    y = 2 + 3 * x + rng.normal(0, 1, n)
    par = pd.DataFrame({"x": x})
    with_parent = GaussianModel().fit(pd.Series(y), par)
    without = GaussianModel().fit(pd.Series(y), _empty(n))
    assert with_parent.local_score() > without.local_score()


# --------------------------------------------------------------------------- #
# structure search
# --------------------------------------------------------------------------- #
def test_hill_climb_recovers_edge():
    rng = np.random.default_rng(2)
    n = 1000
    a = rng.normal(0, 1, n)
    b = 1.5 * a + rng.normal(0, 0.5, n)
    survey = Survey([
        Question("a", Continuous(), missing=False),
        Question("b", Continuous(), missing=False),
    ])
    prepared, nodes = prepare(survey, pd.DataFrame({"a": a, "b": b}))
    ek = build_expert_knowledge(survey, list(nodes))
    ek.forbid("b", "a")
    scorer = Scorer(prepared, nodes)
    parents = HillClimb(list(nodes), scorer, ek).run()
    assert "a" in parents["b"]      # a -> b recovered
    assert "b" not in parents["a"]  # reverse explicitly forbidden for this test


# --------------------------------------------------------------------------- #
# end to end
# --------------------------------------------------------------------------- #
def _toy_survey():
    return Survey([
        Question("age", Continuous(lower=18, upper=90), missing=False),
        Question("smoker", Binary(), missing=False),
        Question("cigs", Count(family="negbin"), missing=True,
                 skip_rules=[skip_if(lambda r: r["smoker"] == "no", depends_on=["smoker"])]),
    ])


def _toy_data(n=2000, seed=3):
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(40, 12, n), 18, 90)
    smoker = np.where(rng.random(n) < 0.3, "yes", "no")
    cigs = np.full(n, np.nan)
    m = smoker == "yes"
    cigs[m] = rng.poisson(10, m.sum())
    cigs[m & (rng.random(n) < 0.1)] = np.nan  # some missing
    return pd.DataFrame({"age": age, "smoker": smoker, "cigs": cigs})


def test_end_to_end_skip_consistency():
    survey = _toy_survey()
    real = _toy_data()
    model = SurveyModel(survey, max_parents=2).fit(real)
    sim = model.simulate(2000, seed=9)
    # non-smokers must never have a cigs value
    assert sim.loc[sim["smoker"] == "no", "cigs"].isna().all()
    report = model.validate(real, sim)
    assert report.skip_violations == 0
    # marginal smoker rate roughly preserved
    real_rate = (real["smoker"] == "yes").mean()
    sim_rate = (sim["smoker"] == "yes").mean()
    assert abs(real_rate - sim_rate) < 0.05


def test_ordinal_recovers_monotone_dependence():
    from surveysim.models import OrdinalModel

    levels = ["lo", "mid", "hi"]
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.normal(size=n)
    # higher x -> higher ordinal level (monotone)
    z = x + rng.normal(scale=0.5, size=n)
    y = pd.Series(np.where(z < -0.5, "lo", np.where(z < 0.5, "mid", "hi")))
    m = OrdinalModel(categories=levels).fit(y, pd.DataFrame({"x": x}))
    assert m.fallback is None  # did not collapse to the marginal

    def exp_rank(xv):
        P = m.predict_proba(pd.DataFrame({"x": [xv]}))[0]
        return float(np.dot(P, np.arange(len(levels))))
    # expected level must increase monotonically with the parent
    assert exp_rank(-2.0) < exp_rank(0.0) < exp_rank(2.0)
    draws = m.sample(pd.DataFrame({"x": rng.normal(size=50)}), rng)
    assert set(np.unique(draws)).issubset(set(levels))


def test_ordinal_specials_routed_to_status():
    from surveysim import Ordinal, Question, Survey
    from surveysim.prepare import ANSWERED, prepare

    survey = Survey([
        Question("q", Ordinal(categories=["a", "b", "c"], special=["DK"]),
                 missing=False),
    ])
    assert survey["q"].has_status  # specials force a status node
    raw = pd.DataFrame({"q": ["a", "b", "DK", "c", "DK"]})
    prepared, nodes = prepare(survey, raw)
    status = prepared["q__status"].tolist()
    assert status == [ANSWERED, ANSWERED, "DK", ANSWERED, "DK"]
    # DK rows carry no ordinal value
    assert prepared["q"].isna().tolist() == [False, False, True, False, True]
    # value node is scored only on the answered ordinal rows
    assert nodes["q"].mask.tolist() == [True, True, False, True, False]


def test_ordinal_unknown_level_raises():
    from surveysim import Ordinal, Question, Survey
    from surveysim.prepare import prepare

    survey = Survey([Question("q", Ordinal(categories=["a", "b"]))])
    try:
        prepare(survey, pd.DataFrame({"q": ["a", "b", "z"]}))
    except ValueError as e:
        assert "z" in str(e)
    else:
        raise AssertionError("expected ValueError for undeclared ordinal level")


def test_ordinal_end_to_end_with_specials():
    from surveysim import Ordinal, Question, Survey, SurveyModel

    rng = np.random.default_rng(1)
    n = 1500
    base = pd.Series(rng.choice(["x", "y"], size=n))
    freq = []
    for b in base:
        if b == "x":
            freq.append(rng.choice(["Never", "Rarely", "Sometimes", "Often"], p=[.5, .3, .15, .05]))
        else:
            freq.append(rng.choice(["Never", "Rarely", "Sometimes", "Often"], p=[.05, .15, .3, .5]))
    freq = pd.Series(freq)
    # inject some "Don't know" specials
    dk = rng.random(n) < 0.05
    freq[dk] = "Don't know"
    real = pd.DataFrame({"base": base, "freq": freq})

    survey = Survey([
        Question("base", Binary(categories=["x", "y"]), missing=False),
        Question("freq", Ordinal(categories=["Never", "Rarely", "Sometimes", "Often"],
                                 special=["Don't know"])),
    ])
    model = SurveyModel(survey, max_parents=2).fit(real)
    sim = model.simulate(3000, seed=2)
    report = model.validate(real, sim)
    assert report.skip_violations == 0
    # "Don't know" is reproduced as a value-column label, not dropped
    assert "Don't know" in set(sim["freq"].dropna())
    freq_tvd = report.marginals.set_index("question").loc["freq", "value"]
    assert freq_tvd < 0.05


def test_categorical_preserves_dependence_under_separation():
    # A rare category that is near-perfectly predicted by a parent makes the
    # unpenalised multinomial logit diverge.  The model must NOT collapse to the
    # unconditional marginal -- the predicted distribution has to still depend on
    # the parent (this is the sunscreen_highest_spf failure mode).
    rng = np.random.default_rng(0)
    n = 600
    p = pd.Series(rng.choice(["a", "b", "c"], size=n))
    y = []
    for pi in p:
        if pi == "a":
            y.append("x0")  # separation: group "a" is deterministically x0
        elif pi == "b":
            y.append(rng.choice(["x1", "x2"], p=[0.7, 0.3]))
        else:
            y.append(rng.choice(["x1", "x2", "rare"], p=[0.55, 0.43, 0.02]))
    model = CategoricalModel().fit(pd.Series(y), pd.DataFrame({"p": p}))

    assert model.fallback != "marginal"  # parents were retained
    pa = model.predict_proba(pd.DataFrame({"p": ["a"]}))[0]
    pc = model.predict_proba(pd.DataFrame({"p": ["c"]}))[0]
    # distributions must differ across parent values (dependence preserved)
    assert np.abs(pa - pc).sum() > 0.5
    # and "a" should put nearly all its mass on x0
    assert pa[model.code["x0"]] > 0.8


def test_categorical_marginal_flag_and_independence():
    # With no parents the fit is a legitimate marginal (not a degradation) and is
    # constant across rows.
    rng = np.random.default_rng(1)
    y = pd.Series(rng.choice(["x", "y", "z"], size=200, p=[0.5, 0.3, 0.2]))
    model = CategoricalModel().fit(y, pd.DataFrame(index=range(200)))
    assert model.fallback is None
    P = model.predict_proba(pd.DataFrame(index=range(3)))
    assert np.allclose(P[0], P[1]) and np.allclose(P[1], P[2])


def test_cramers_v_detects_association():
    # Cramer's V should be ~1 for a deterministic relation and ~0 for independence.
    from surveysim.validation import _cramers_v

    n = 2000
    rng = np.random.default_rng(0)
    a = pd.Series(rng.integers(0, 3, n).astype(str))
    dependent = a.copy()  # b is a deterministic function of a
    independent = pd.Series(rng.integers(0, 3, n).astype(str))
    assert _cramers_v(a, dependent) > 0.95
    assert _cramers_v(a, independent) < 0.15


def test_associations_reported_and_self_consistent():
    # Two independent draws from the same model should have similar categorical
    # associations, and the association table should cover all categorical pairs.
    survey = _toy_survey()
    real = _toy_data()
    model = SurveyModel(survey, max_parents=2).fit(real)
    a = model.simulate(4000, seed=1)
    b = model.simulate(4000, seed=2)
    report = model.validate(a, b)
    cats = [q.name for q in survey if q.response.dtype == "categorical"]
    expected_pairs = len(cats) * (len(cats) - 1) // 2
    assert len(report.associations) == expected_pairs
    if expected_pairs:
        assert {"pair", "real_assoc", "sim_assoc", "abs_diff"} <= set(report.associations.columns)
        assert float(report.associations["abs_diff"].max()) < 0.2


def test_user_knowledge_forbid_respected():
    survey = _toy_survey()
    real = _toy_data()
    ek = ExpertKnowledge().forbid("age", "smoker")
    model = SurveyModel(survey, knowledge=ek, max_parents=2).fit(real)
    assert ("age", "smoker") not in model.edges()


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #
def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
