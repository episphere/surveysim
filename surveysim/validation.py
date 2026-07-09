"""Validate simulated data against the real data.

Checks the four things the project cares about: marginal distributions,
missingness rates, skip-logic consistency and pairwise dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .prepare import applicability
from .progress import make_progress
from .schema import Survey


@dataclass
class ValidationReport:
    marginals: pd.DataFrame
    missingness: pd.DataFrame
    skip_violations: int
    dependencies: pd.DataFrame = field(default_factory=pd.DataFrame)
    associations: pd.DataFrame = field(default_factory=pd.DataFrame)

    def summary(self) -> str:
        lines = ["=" * 64, "Validation report", "=" * 64]
        lines.append("\nMarginal distributions (real vs simulated):")
        lines.append(self.marginals.to_string(index=False))
        lines.append("\nMissingness / skip rates (real vs simulated):")
        lines.append(self.missingness.to_string(index=False))
        if not self.dependencies.empty:
            lines.append("\nPairwise dependence (abs corr, real vs sim):")
            lines.append(self.dependencies.to_string(index=False))
        if not self.associations.empty:
            lines.append("\nCategorical associations (Cramer's V, real vs sim; top by abs_diff):")
            lines.append(self.associations.head(15).to_string(index=False))
        verdict = "OK" if self.skip_violations == 0 else "VIOLATIONS"
        lines.append(f"\nSkip-logic consistency: {self.skip_violations} violations  [{verdict}]")
        return "\n".join(lines)

    def __str__(self):
        return self.summary()


def validate(survey: Survey, real: pd.DataFrame, sim: pd.DataFrame, progress=None) -> ValidationReport:
    reporter = make_progress(progress)
    reporter.write("Validating synthetic data")
    results = {}
    steps = [
        ("marginals", "marginals", lambda: _marginals(survey, real, sim)),
        ("missingness", "missingness", lambda: _missingness(survey, real, sim)),
        ("skip logic", "skip_violations", lambda: _skip_violations(survey, sim)),
        ("numeric dependencies", "dependencies", lambda: _dependencies(survey, real, sim)),
        ("categorical associations", "associations", lambda: _associations(survey, real, sim)),
    ]
    with reporter.bar(total=len(steps), desc="Validating synthetic data", unit="step") as bar:
        for label, key, fn in steps:
            results[key] = fn()
            bar.update(1, detail=label)
    return ValidationReport(**results)


def _marginals(survey, real, sim) -> pd.DataFrame:
    rows = []
    for q in survey:
        r, s = real[q.name].dropna(), sim[q.name].dropna()
        if q.response.dtype != "numeric":  # categorical or ordinal -> TVD over labels
            rf = r.astype(str).value_counts(normalize=True)
            sf = s.astype(str).value_counts(normalize=True)
            cats = rf.index.union(sf.index)
            tvd = 0.5 * float(np.abs(rf.reindex(cats, fill_value=0) - sf.reindex(cats, fill_value=0)).sum())
            rows.append({"question": q.name, "type": q.response.dtype,
                         "real_mean": np.nan, "sim_mean": np.nan,
                         "metric": "TVD", "value": round(tvd, 3)})
        else:
            r = pd.to_numeric(r, errors="coerce").dropna()
            s = pd.to_numeric(s, errors="coerce").dropna()
            ks = float(stats.ks_2samp(r, s).statistic) if len(r) and len(s) else np.nan
            rows.append({"question": q.name, "type": q.response.dtype,
                         "real_mean": round(float(r.mean()), 2) if len(r) else np.nan,
                         "sim_mean": round(float(s.mean()), 2) if len(s) else np.nan,
                         "metric": "KS", "value": round(ks, 3)})
    return pd.DataFrame(rows)


def _missingness(survey, real, sim) -> pd.DataFrame:
    real_app = applicability(survey, real)
    sim_app = applicability(survey, sim)
    rows = []
    for q in survey:
        if not q.has_status:
            continue
        rows.append({
            "question": q.name,
            "real_NA": round(float((~real_app[q.name]).mean()), 3),
            "sim_NA": round(float((~sim_app[q.name]).mean()), 3),
            "real_missing": round(_missing_rate(real[q.name], real_app[q.name]), 3),
            "sim_missing": round(_missing_rate(sim[q.name], sim_app[q.name]), 3),
        })
    return pd.DataFrame(rows)


def _missing_rate(values, applic):
    applic = applic.to_numpy()
    if applic.sum() == 0:
        return 0.0
    return float(values[applic].isna().mean())


def _skip_violations(survey, sim) -> int:
    """Count rows where a skip rule fired but the value is nonetheless present."""
    app = applicability(survey, sim)
    total = 0
    for q in survey:
        if not q.can_skip:
            continue
        not_applic = ~app[q.name].to_numpy()
        present = ~sim[q.name].isna().to_numpy()
        total += int(np.sum(not_applic & present))
    return total


def _dependencies(survey, real, sim) -> pd.DataFrame:
    num = [q.name for q in survey if q.response.dtype == "numeric"]
    if len(num) < 2:
        return pd.DataFrame()
    rows = []
    rc = real[num].apply(pd.to_numeric, errors="coerce").corr().abs()
    sc = sim[num].apply(pd.to_numeric, errors="coerce").corr().abs()
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            rows.append({"pair": f"{a}~{b}",
                         "real_corr": round(float(rc.loc[a, b]), 3) if not np.isnan(rc.loc[a, b]) else np.nan,
                         "sim_corr": round(float(sc.loc[a, b]), 3) if not np.isnan(sc.loc[a, b]) else np.nan})
    return pd.DataFrame(rows)


def _associations(survey, real, sim) -> pd.DataFrame:
    """Pairwise categorical association (Cramer's V), real vs simulated.

    Marginals can match perfectly while the *joint* structure is wrong, so this
    checks every pair of categorical questions.  Cramer's V is a 0..1 measure of
    association (0 = independent); we report it on the real and the simulated
    data and sort by the absolute gap so the worst-reproduced relationships
    surface first.  Each pair uses only rows where both answers are present.
    """
    cats = [q.name for q in survey if q.response.dtype != "numeric"]  # categorical + ordinal
    if len(cats) < 2:
        return pd.DataFrame()
    rows = []
    for i, a in enumerate(cats):
        for b in cats[i + 1:]:
            rv = _pair_cramers_v(real, a, b)
            sv = _pair_cramers_v(sim, a, b)
            diff = abs(rv - sv) if (rv == rv and sv == sv) else np.nan
            rows.append({"pair": f"{a}~{b}", "metric": "CramersV",
                         "real_assoc": round(rv, 3) if rv == rv else np.nan,
                         "sim_assoc": round(sv, 3) if sv == sv else np.nan,
                         "abs_diff": round(diff, 3) if diff == diff else np.nan})
    df = pd.DataFrame(rows)
    return df.sort_values("abs_diff", ascending=False, na_position="last").reset_index(drop=True)


def _pair_cramers_v(data: pd.DataFrame, a: str, b: str) -> float:
    if a not in data or b not in data:
        return np.nan
    sub = data[[a, b]].dropna()
    if len(sub) < 2:
        return np.nan
    return _cramers_v(sub[a].astype(str), sub[b].astype(str))


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-corrected Cramer's V (Bergsma 2013) for two categorical series."""
    table = pd.crosstab(a, b)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    counts = table.to_numpy()
    n = counts.sum()
    if n == 0:
        return np.nan
    try:
        chi2 = float(stats.chi2_contingency(counts, correction=False)[0])
    except ValueError:
        return np.nan
    r, k = table.shape
    phi2 = chi2 / n
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    if denom <= 0:
        return np.nan
    return float(np.sqrt(phi2corr / denom))
