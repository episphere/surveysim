"""Local conditional models for survey nodes.

Each model describes the conditional distribution of a single node given its
parents, ``P(child | parents)``.  The same objects are used in two phases:

* **Structure scoring** -- fit a fast approximate local model and report a
  decomposable BIC-penalised log-likelihood.
* **Final fitting / simulation** -- after the DAG is chosen, the fitted model
  *is* the CPD and is asked to ``sample`` new values from parent values.

This keeps a single, consistent notion of "how a node depends on its parents"
across the whole pipeline.  A model only ever has to compare *different parent
sets for the same node*, so likelihoods never need to be comparable across
families.

All models share the interface::

    model.fit(y, parents) -> model            # parents is a DataFrame (may be empty)
    model.loglik          -> float            # log-likelihood on the fit rows
    model.n_params        -> int              # free parameters (for the penalty)
    model.n_obs           -> int
    model.local_score()   -> float            # loglik - 0.5 * k * log(n)   (= -BIC/2)
    model.sample(parents, rng) -> np.ndarray  # one draw per row of ``parents``

``parents`` may contain numeric and/or categorical columns and may contain
NaNs (a value-node parent is NaN wherever it was not answered); the
:class:`DesignMatrix` encoder handles both.
"""

from __future__ import annotations

import contextlib
import warnings

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statsmodels.api as sm
    from statsmodels.discrete.discrete_model import NegativeBinomial
from scipy import optimize, stats
from scipy.special import expit


@contextlib.contextmanager
def _quiet():
    """Suppress the (expected) convergence / FP warnings from local fits."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        yield


# --------------------------------------------------------------------------- #
# Design matrix
# --------------------------------------------------------------------------- #
class DesignMatrix:
    """Encode a parents DataFrame into a numeric design matrix with intercept.

    The encoding learned at :meth:`fit` is reused at :meth:`transform` so the
    same columns appear during scoring, final fitting and simulation.

    * numeric column -> mean-centred value (NaNs imputed to the mean, with a
      ``<col>__isna`` indicator column when NaNs were present at fit time);
    * categorical column -> one-hot, dropping the most frequent level for
      identifiability; unseen levels at transform time fall back to baseline.
    """

    def __init__(self, parents: pd.DataFrame):
        self.numeric: list[str] = []
        self.categorical: list[str] = []
        self.means: dict[str, float] = {}
        self.has_na: dict[str, bool] = {}
        self.levels: dict[str, list] = {}
        for col in parents.columns:
            s = parents[col]
            if _is_numeric(s):
                self.numeric.append(col)
                self.means[col] = float(np.nanmean(_to_float(s))) if len(s) else 0.0
                if not np.isfinite(self.means[col]):
                    self.means[col] = 0.0
                self.has_na[col] = bool(_to_float(s).isna().any())
            else:
                self.categorical.append(col)
                vc = s.astype("object").where(~s.isna(), "__NA__").value_counts()
                kept = [lv for lv in vc.index.tolist()]
                # drop the most frequent level as the reference category
                self.levels[col] = kept[1:] if len(kept) > 1 else []
        self.columns = self._column_names()

    def _column_names(self) -> list[str]:
        names = ["__const__"]
        for c in self.numeric:
            names.append(c)
            if self.has_na[c]:
                names.append(f"{c}__isna")
        for c in self.categorical:
            for lv in self.levels[c]:
                names.append(f"{c}=={lv}")
        return names

    @property
    def n_cols(self) -> int:
        return len(self.columns)

    def transform(self, parents: pd.DataFrame) -> np.ndarray:
        n = len(parents)
        cols = [np.ones(n)]
        for c in self.numeric:
            x = _to_float(parents[c]).to_numpy()
            na = ~np.isfinite(x)
            x = np.where(na, self.means[c], x) - self.means[c]
            cols.append(x)
            if self.has_na[c]:
                cols.append(na.astype(float))
        for c in self.categorical:
            s = parents[c].astype("object").where(~parents[c].isna(), "__NA__")
            for lv in self.levels[c]:
                cols.append((s == lv).to_numpy(dtype=float))
        return np.column_stack(cols) if cols else np.ones((n, 1))


def _is_numeric(s: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return not pd.api.types.is_bool_dtype(s)
    return False


def _to_float(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #
class ConditionalModel:
    """Base class for all local conditional models."""

    dtype = "numeric"  # or "categorical"

    def __init__(self, **opts):
        self.opts = opts
        self.loglik: float = 0.0
        self.n_params: int = 0
        self.n_obs: int = 0
        self.design: DesignMatrix | None = None

    # -- to be implemented by subclasses ------------------------------------ #
    def fit(self, y: pd.Series, parents: pd.DataFrame) -> "ConditionalModel":
        raise NotImplementedError

    def sample(self, parents: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    # -- shared --------------------------------------------------------------#
    def local_score(self) -> float:
        """Decomposable BIC-style score (higher is better)."""
        n = max(self.n_obs, 1)
        return self.loglik - 0.5 * self.n_params * np.log(n)

    def bic(self) -> float:
        n = max(self.n_obs, 1)
        return self.n_params * np.log(n) - 2.0 * self.loglik

    def _prep(self, y: pd.Series, parents: pd.DataFrame):
        self.n_obs = len(y)
        self.design = DesignMatrix(parents)
        X = self.design.transform(parents)
        return X


# --------------------------------------------------------------------------- #
# Categorical (status nodes + categorical value nodes)
# --------------------------------------------------------------------------- #
class CategoricalModel(ConditionalModel):
    """Multinomial logistic model ``P(category | parents)``.

    Falls back to an unconditional multinomial when there are no parents, a
    single observed category, or when the logistic fit fails to converge.
    """

    dtype = "categorical"

    def fit(self, y, parents):
        y = pd.Series(y).astype("object").reset_index(drop=True)
        X = self._prep(y, parents)
        self.categories = sorted(pd.unique(y).tolist(), key=lambda v: str(v))
        self.code = {c: i for i, c in enumerate(self.categories)}
        k = len(self.categories)
        codes = y.map(self.code).to_numpy()
        # how the conditional distribution was fit; ``None`` for a clean fit (or
        # a legitimately parentless node), "regularized" / "marginal" otherwise.
        self.fallback: str | None = None
        self._fit = None  # statsmodels MNLogit result
        self._sk = None   # regularized (sklearn) result

        if k <= 1:  # degenerate -- always the single category
            self.only = self.categories[0] if k == 1 else None
            self.loglik, self.n_params = 0.0, 0
            return self

        if X.shape[1] == 1:  # no parents -> marginal multinomial (not a failure)
            self._set_marginal(codes, k)
            return self

        try:
            with _quiet():
                model = sm.MNLogit(codes, X).fit(disp=0, maxiter=100)
            llf = float(model.llf)
            if not np.isfinite(llf):
                raise ValueError("non-finite log-likelihood")
            self._fit = model
            self.loglik = llf
            self.n_params = (k - 1) * X.shape[1]
            return self
        except Exception:
            pass

        # The unpenalised multinomial logit can diverge -- e.g. quasi-complete
        # separation when a rare category is near-perfectly predicted -- giving a
        # non-finite likelihood.  Before discarding the parents (which would make
        # the node independent of everything and silently destroy its
        # associations), try an L2-penalised fit; the ridge penalty bounds the
        # coefficients and keeps the conditional structure.
        if self._fit_regularized(codes, X):
            self.fallback = "regularized"
            return self

        # Last resort: unconditional marginal, with the parents dropped.
        self._set_marginal(codes, k)
        self.fallback = "marginal"
        return self

    def _set_marginal(self, codes, k):
        counts = np.bincount(codes, minlength=k).astype(float)
        self.probs = counts / counts.sum()
        self.loglik = float(np.sum(counts * np.log(np.clip(self.probs, 1e-12, 1))))
        self.n_params = k - 1
        self._fit = None
        self._sk = None

    def _fit_regularized(self, codes, X) -> bool:
        """L2-penalised multinomial fit; returns True on success.  Optional --
        if scikit-learn is unavailable the caller falls back to the marginal."""
        try:
            from sklearn.linear_model import LogisticRegression
        except Exception:
            return False
        try:
            with _quiet():
                # X already carries the intercept column, so fit_intercept=False.
                clf = LogisticRegression(
                    penalty="l2", C=1.0, solver="lbfgs",
                    fit_intercept=False, max_iter=500,
                ).fit(X, codes)
            P = np.clip(clf.predict_proba(X), 1e-12, 1.0)
            col = {int(c): j for j, c in enumerate(clf.classes_)}
            idx = np.array([col[c] for c in codes])
            ll = float(np.sum(np.log(P[np.arange(len(codes)), idx])))
            if not np.isfinite(ll):
                return False
        except Exception:
            return False
        self._sk = clf
        self.loglik = ll
        self.n_params = (len(self.categories) - 1) * X.shape[1]
        return True

    def predict_proba(self, parents) -> np.ndarray:
        n = len(parents)
        k = len(self.categories)
        if k == 0:
            return np.zeros((n, 0))
        if k == 1:
            return np.ones((n, 1))
        if self._fit is not None:
            X = self.design.transform(parents)
            return np.asarray(self._fit.predict(X)).reshape(n, k)
        if self._sk is not None:
            X = self.design.transform(parents)
            P = self._sk.predict_proba(X)
            out = np.zeros((n, k))
            for j, cls in enumerate(self._sk.classes_):
                out[:, int(cls)] = P[:, j]
            return out
        return np.tile(self.probs, (n, 1))

    def sample(self, parents, rng):
        n = len(parents)
        if len(self.categories) == 1:
            return np.array([self.only] * n, dtype=object)
        P = self.predict_proba(parents)
        P = P / P.sum(axis=1, keepdims=True)
        out = np.empty(n, dtype=object)
        cats = np.array(self.categories, dtype=object)
        for i in range(n):
            out[i] = rng.choice(cats, p=P[i])
        return out


# --------------------------------------------------------------------------- #
# Ordinal (ordered categorical value nodes)
# --------------------------------------------------------------------------- #
class OrdinalModel(ConditionalModel):
    """Proportional-odds cumulative-logit model for an ordered categorical.

    ``levels`` are given from lowest to highest.  The model estimates ``K-1``
    ordered thresholds plus one slope per parent design column, shared across
    thresholds (the proportional-odds assumption)::

        P(Y <= j | x) = sigmoid(theta_j - x . beta)

    A mild ridge penalty on the slopes keeps quasi-complete separation from
    sending a coefficient to infinity, so -- unlike a free multinomial -- this
    cannot silently collapse to an unconditional fit.  Modelling the order
    directly also uses far fewer parameters than a nominal multinomial.
    """

    dtype = "ordinal"

    def __init__(self, categories, ridge=1.0, **opts):
        super().__init__(**opts)
        self.levels = list(categories)
        self.ridge = float(ridge)
        self.fallback = None

    def fit(self, y, parents):
        y = pd.Series(y).astype("object").reset_index(drop=True)
        Xfull = self._prep(y, parents)            # col 0 is the intercept
        K = len(self.levels)
        rank = {lv: i for i, lv in enumerate(self.levels)}
        codes = y.map(rank)
        ok = codes.notna().to_numpy()
        codes = codes[ok].to_numpy().astype(int)
        X = Xfull[ok, 1:]                          # drop intercept: thresholds are the intercepts
        self.n_obs = int(ok.sum())
        p = X.shape[1]
        self._beta = np.zeros(p)
        self._thr = None

        if K <= 1:  # degenerate -- a single level
            self.only = self.levels[0] if K == 1 else None
            self.loglik, self.n_params = 0.0, 0
            return self
        if self.n_obs < 2:
            self._set_marginal(codes, K)
            self.fallback = "marginal"
            return self

        counts = np.bincount(codes, minlength=K).astype(float) + 0.5
        cum = np.clip(np.cumsum(counts)[:-1] / counts.sum(), 1e-3, 1 - 1e-3)
        theta0 = np.concatenate([_thr_to_unconstrained(np.log(cum / (1 - cum))), np.zeros(p)])
        try:
            with _quiet():
                res = optimize.minimize(self._nll, theta0, args=(X, codes, K), method="L-BFGS-B")
            if not np.isfinite(res.fun):
                raise ValueError("non-finite objective")
            self._thr = _unconstrained_to_thr(res.x[: K - 1])
            self._beta = res.x[K - 1:]
            self.loglik = -float(self._nll(res.x, X, codes, K, penalize=False))
            self.n_params = (K - 1) + p
        except Exception:
            self._set_marginal(codes, K)
            self.fallback = "marginal"
        return self

    def _nll(self, theta, X, codes, K, penalize=True):
        thr = _unconstrained_to_thr(theta[: K - 1])
        beta = theta[K - 1:]
        eta = X @ beta if X.shape[1] else np.zeros(len(codes))
        P = _ordinal_probs(thr, eta, K)
        nll = -float(np.log(P[np.arange(len(codes)), codes]).sum())
        if penalize:
            nll += 0.5 * self.ridge * float(beta @ beta)
        return nll

    def _set_marginal(self, codes, K):
        counts = np.bincount(codes, minlength=K).astype(float)
        self._marg = counts / counts.sum() if counts.sum() else np.full(K, 1.0 / K)
        self._thr = None
        self.loglik = float(np.sum(counts * np.log(np.clip(self._marg, 1e-12, 1))))
        self.n_params = K - 1

    def predict_proba(self, parents) -> np.ndarray:
        n = len(parents)
        K = len(self.levels)
        if K <= 1:
            return np.ones((n, 1))
        if self._thr is None:                      # marginal fallback
            return np.tile(self._marg, (n, 1))
        X = self.design.transform(parents)[:, 1:]
        eta = X @ self._beta if X.shape[1] else np.zeros(n)
        return _ordinal_probs(self._thr, eta, K)

    def sample(self, parents, rng):
        n = len(parents)
        K = len(self.levels)
        if K == 1:
            return np.array([self.only] * n, dtype=object)
        P = self.predict_proba(parents)
        P = P / P.sum(axis=1, keepdims=True)
        idx = (rng.random(n)[:, None] < np.cumsum(P, axis=1)).argmax(axis=1)
        return np.array(self.levels, dtype=object)[idx]


def _ordinal_probs(thr, eta, K) -> np.ndarray:
    """Category probabilities from thresholds ``thr`` (K-1,) and ``eta`` (n,)."""
    cdf = expit(thr[None, :] - eta[:, None])       # P(Y <= j), shape (n, K-1)
    P = np.empty((len(eta), K))
    P[:, 0] = cdf[:, 0]
    if K > 2:
        P[:, 1:K - 1] = cdf[:, 1:] - cdf[:, :-1]
    P[:, K - 1] = 1.0 - cdf[:, -1]
    return np.clip(P, 1e-12, 1.0)


def _thr_to_unconstrained(thr):
    """Map increasing thresholds to unconstrained params (first level + softplus gaps)."""
    u = np.empty_like(thr)
    u[0] = thr[0]
    gaps = np.clip(np.diff(thr), 1e-3, None)
    u[1:] = np.log(np.expm1(gaps))                 # inverse softplus
    return u


def _unconstrained_to_thr(u):
    thr = np.empty_like(u)
    thr[0] = u[0]
    if len(u) > 1:
        gaps = np.log1p(np.exp(np.clip(u[1:], -30, 30)))   # softplus -> positive gaps
        thr[1:] = thr[0] + np.cumsum(gaps)
    return thr


# --------------------------------------------------------------------------- #
# Continuous families
# --------------------------------------------------------------------------- #
class GaussianModel(ConditionalModel):
    """Linear regression with Gaussian residuals; optional bounds clip."""

    def fit(self, y, parents):
        y = _to_float(pd.Series(y)).reset_index(drop=True)
        X = self._prep(y, parents)
        yv = y.to_numpy()
        try:
            model = sm.OLS(yv, X).fit()
            resid = yv - model.predict(X)
            self.sigma = float(np.sqrt(np.mean(resid**2)))
            self.sigma = max(self.sigma, 1e-6)
            self._fit = model
            self.loglik = _gaussian_ll(resid, self.sigma)
            self.n_params = X.shape[1] + 1
        except Exception:
            self._fallback(yv)
        return self

    def _fallback(self, yv):
        mu, sd = float(np.mean(yv)), max(float(np.std(yv)), 1e-6)
        self._fit = None
        self.mu, self.sigma = mu, sd
        self.loglik = _gaussian_ll(yv - mu, sd)
        self.n_params = 2

    def _mean(self, parents):
        if self._fit is None:
            return np.full(len(parents), self.mu)
        return self._fit.predict(self.design.transform(parents))

    def sample(self, parents, rng):
        mu = self._mean(parents)
        out = rng.normal(mu, self.sigma)
        return _clip(out, self.opts.get("lower"), self.opts.get("upper"))


class LogNormalModel(ConditionalModel):
    """Gaussian model on ``log(y)`` (y > 0)."""

    def fit(self, y, parents):
        y = _to_float(pd.Series(y)).reset_index(drop=True)
        pos = y > 0
        ly = np.log(y.where(pos, np.nan))
        X = self._prep(y, parents)
        yv = ly.to_numpy()
        mask = np.isfinite(yv)
        try:
            model = sm.OLS(yv[mask], X[mask]).fit()
            resid = yv[mask] - model.predict(X[mask])
            self.sigma = max(float(np.sqrt(np.mean(resid**2))), 1e-6)
            self._fit = model
            # Jacobian: ll in y-space = ll(log y) - sum(log y)
            self.loglik = _gaussian_ll(resid, self.sigma) - float(np.sum(yv[mask]))
            self.n_params = X.shape[1] + 1
        except Exception:
            mu = float(np.nanmean(yv))
            self.mu = mu
            self.sigma = max(float(np.nanstd(yv)), 1e-6)
            self._fit = None
            self.loglik = _gaussian_ll(yv[mask] - mu, self.sigma) - float(np.sum(yv[mask]))
            self.n_params = 2
        return self

    def sample(self, parents, rng):
        if self._fit is None:
            mu = np.full(len(parents), self.mu)
        else:
            mu = self._fit.predict(self.design.transform(parents))
        out = np.exp(rng.normal(mu, self.sigma))
        return _clip(out, self.opts.get("lower"), self.opts.get("upper"))


class GammaModel(ConditionalModel):
    """Gamma GLM with log link."""

    def fit(self, y, parents):
        y = _to_float(pd.Series(y)).reset_index(drop=True)
        X = self._prep(y, parents)
        yv = np.clip(y.to_numpy(), 1e-6, None)
        try:
            with _quiet():
                model = sm.GLM(yv, X, family=sm.families.Gamma(sm.families.links.Log())).fit()
            self._fit = model
            self.shape = 1.0 / max(model.scale, 1e-6)
            self.loglik = float(model.llf)
            self.n_params = X.shape[1] + 1
            if not np.isfinite(self.loglik):
                raise ValueError
        except Exception:
            mu = max(float(np.mean(yv)), 1e-6)
            var = max(float(np.var(yv)), 1e-6)
            self.shape = mu * mu / var
            self.mu = mu
            self._fit = None
            self.loglik = float(np.sum(stats.gamma.logpdf(yv, self.shape, scale=mu / self.shape)))
            self.n_params = 2
        return self

    def sample(self, parents, rng):
        if self._fit is None:
            mu = np.full(len(parents), self.mu)
        else:
            mu = self._fit.predict(self.design.transform(parents))
        mu = np.clip(mu, 1e-6, None)
        out = rng.gamma(self.shape, mu / self.shape)
        return _clip(out, self.opts.get("lower"), self.opts.get("upper"))


# --------------------------------------------------------------------------- #
# Count families
# --------------------------------------------------------------------------- #
class PoissonModel(ConditionalModel):
    def fit(self, y, parents):
        y = _to_float(pd.Series(y)).reset_index(drop=True)
        X = self._prep(y, parents)
        yv = np.clip(np.round(y.to_numpy()), 0, None)
        try:
            with _quiet():
                model = sm.GLM(yv, X, family=sm.families.Poisson()).fit()
            self._fit = model
            self.loglik = float(model.llf)
            self.n_params = X.shape[1]
            if not np.isfinite(self.loglik):
                raise ValueError
        except Exception:
            self.mu = max(float(np.mean(yv)), 1e-6)
            self._fit = None
            self.loglik = float(np.sum(stats.poisson.logpmf(yv, self.mu)))
            self.n_params = 1
        return self

    def _mu(self, parents):
        if self._fit is None:
            return np.full(len(parents), self.mu)
        return np.clip(self._fit.predict(self.design.transform(parents)), 1e-9, None)

    def logpmf(self, y, parents):
        return stats.poisson.logpmf(y, self._mu(parents))

    def prob_zero(self, parents):
        return np.exp(-self._mu(parents))

    def sample(self, parents, rng):
        out = rng.poisson(self._mu(parents)).astype(float)
        return _clip(out, self.opts.get("lower"), self.opts.get("upper"))


class NegBinModel(ConditionalModel):
    """Negative-binomial GLM (mean + dispersion ``alpha``)."""

    def fit(self, y, parents):
        y = _to_float(pd.Series(y)).reset_index(drop=True)
        X = self._prep(y, parents)
        yv = np.clip(np.round(y.to_numpy()), 0, None)
        try:
            with _quiet():
                model = NegativeBinomial(yv, X).fit(disp=0, maxiter=100)
            llf = float(model.llf)
            if not np.isfinite(llf):
                raise ValueError
            self._fit = model
            self.alpha = float(model.params[-1])
            self.loglik = llf
            self.n_params = X.shape[1] + 1
        except Exception:
            mu = max(float(np.mean(yv)), 1e-6)
            var = max(float(np.var(yv)), mu + 1e-6)
            self.alpha = max((var - mu) / (mu * mu), 1e-6)
            self.mu = mu
            self._fit = None
            self.loglik = float(np.sum(self._logpmf_arr(yv, np.full_like(yv, mu))))
            self.n_params = 2
        return self

    def _mu(self, parents):
        if self._fit is None:
            return np.full(len(parents), self.mu)
        X = self.design.transform(parents)
        params = self._fit.params[:-1]
        return np.clip(np.exp(X @ params), 1e-9, 1e9)

    def _logpmf_arr(self, y, mu):
        alpha = max(self.alpha, 1e-9)
        r = 1.0 / alpha
        p = r / (r + mu)
        return stats.nbinom.logpmf(y, r, p)

    def logpmf(self, y, parents):
        return self._logpmf_arr(np.asarray(y, float), self._mu(parents))

    def prob_zero(self, parents):
        mu = self._mu(parents)
        r = 1.0 / max(self.alpha, 1e-9)
        return (r / (r + mu)) ** r

    def sample(self, parents, rng):
        mu = self._mu(parents)
        r = 1.0 / max(self.alpha, 1e-9)
        p = r / (r + mu)
        out = rng.negative_binomial(r, p).astype(float)
        return _clip(out, self.opts.get("lower"), self.opts.get("upper"))


# --------------------------------------------------------------------------- #
# Bounded count families (0..n)
# --------------------------------------------------------------------------- #
class BinomialModel(ConditionalModel):
    """Binomial GLM for a bounded count in ``0..n_trials``."""

    def fit(self, y, parents):
        self.n_trials = int(self.opts.get("n_trials", self.opts.get("upper", 1)))
        y = _to_float(pd.Series(y)).reset_index(drop=True)
        X = self._prep(y, parents)
        yv = np.clip(np.round(y.to_numpy()), 0, self.n_trials)
        endog = np.column_stack([yv, self.n_trials - yv])
        try:
            with _quiet():
                model = sm.GLM(endog, X, family=sm.families.Binomial()).fit()
            self._fit = model
            self.loglik = float(model.llf)
            self.n_params = X.shape[1]
            if not np.isfinite(self.loglik):
                raise ValueError
        except Exception:
            self.p = float(np.clip(np.mean(yv) / self.n_trials, 1e-6, 1 - 1e-6))
            self._fit = None
            self.loglik = float(np.sum(stats.binom.logpmf(yv, self.n_trials, self.p)))
            self.n_params = 1
        return self

    def _p(self, parents):
        if self._fit is None:
            return np.full(len(parents), self.p)
        return np.clip(self._fit.predict(self.design.transform(parents)), 1e-9, 1 - 1e-9)

    def sample(self, parents, rng):
        return rng.binomial(self.n_trials, self._p(parents)).astype(float)


class BetaBinomialModel(ConditionalModel):
    """Beta-binomial for over-dispersed bounded counts in ``0..n``.

    Mean via logistic regression on parents, with a single scalar
    over-dispersion ``rho`` in (0, 1).
    """

    def fit(self, y, parents):
        self.n_trials = int(self.opts.get("n_trials", self.opts.get("upper", 1)))
        y = _to_float(pd.Series(y)).reset_index(drop=True)
        X = self._prep(y, parents)
        yv = np.clip(np.round(y.to_numpy()), 0, self.n_trials)
        N = self.n_trials
        p0 = np.clip(yv.mean() / N, 1e-3, 1 - 1e-3)
        beta0 = np.zeros(X.shape[1])
        beta0[0] = np.log(p0 / (1 - p0))

        def nll(theta):
            beta, lr = theta[:-1], theta[-1]
            rho = 1.0 / (1.0 + np.exp(-lr))
            mu = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
            phi = (1 - rho) / rho
            a = np.clip(mu * phi, 1e-6, 1e6)
            b = np.clip((1 - mu) * phi, 1e-6, 1e6)
            return -np.sum(stats.betabinom.logpmf(yv, N, a, b))

        try:
            res = optimize.minimize(nll, np.r_[beta0, 0.0], method="L-BFGS-B")
            if not np.isfinite(res.fun):
                raise ValueError
            self.beta = res.x[:-1]
            self.rho = 1.0 / (1.0 + np.exp(-res.x[-1]))
            self.loglik = -float(res.fun)
            self.n_params = X.shape[1] + 1
        except Exception:
            self.beta = beta0
            self.rho = 0.1
            mu = p0
            phi = (1 - self.rho) / self.rho
            self.loglik = float(np.sum(stats.betabinom.logpmf(yv, N, mu * phi, (1 - mu) * phi)))
            self.n_params = 2
        return self

    def _ab(self, parents):
        mu = 1.0 / (1.0 + np.exp(-np.clip(self.design.transform(parents) @ self.beta, -30, 30)))
        phi = (1 - self.rho) / self.rho
        return np.clip(mu * phi, 1e-6, 1e6), np.clip((1 - mu) * phi, 1e-6, 1e6)

    def sample(self, parents, rng):
        a, b = self._ab(parents)
        p = rng.beta(a, b)
        return rng.binomial(self.n_trials, p).astype(float)


# --------------------------------------------------------------------------- #
# Hurdle wrapper (separate zero process)
# --------------------------------------------------------------------------- #
class HurdleModel(ConditionalModel):
    """Two-part hurdle: a logistic zero/non-zero model plus a zero-truncated
    count model for the positive part.  Wraps a Poisson or negative-binomial
    base count model."""

    def __init__(self, base_cls, **opts):
        super().__init__(**opts)
        self.base_cls = base_cls

    def fit(self, y, parents):
        y = _to_float(pd.Series(y)).reset_index(drop=True)
        parents = parents.reset_index(drop=True)
        self.n_obs = len(y)
        is_zero = (np.round(y.to_numpy()) == 0).astype(int)

        self.zero_model = CategoricalModel().fit(pd.Series(is_zero), parents)

        pos = np.round(y.to_numpy()) > 0
        self.pos_model = self.base_cls(**self.opts)
        if pos.sum() >= 2:
            self.pos_model.fit(y[pos], parents.loc[pos])
        else:  # not enough positives -- degenerate positive part
            self.pos_model.fit(pd.Series(np.ones(max(pos.sum(), 1))), parents.loc[pos] if pos.sum() else parents.iloc[:1])

        # zero-truncated positive log-likelihood
        if pos.sum() > 0:
            lp = self.pos_model.logpmf(y[pos].to_numpy(), parents.loc[pos])
            p0 = np.clip(self.pos_model.prob_zero(parents.loc[pos]), 1e-9, 1 - 1e-9)
            trunc = lp - np.log1p(-p0)
        else:
            trunc = np.array([0.0])

        Pz = np.clip(self.zero_model.predict_proba(parents), 1e-12, 1)
        zcode = self.zero_model.code
        ll_zero = np.log(Pz[is_zero == 1][:, zcode.get(1, 0)]) if (is_zero == 1).any() else np.array([])
        ll_pos = np.log(Pz[is_zero == 0][:, zcode.get(0, 0)]) if (is_zero == 0).any() else np.array([])
        self.loglik = float(np.sum(ll_zero) + np.sum(ll_pos) + np.sum(trunc))
        self.n_params = self.zero_model.n_params + self.pos_model.n_params
        return self

    def sample(self, parents, rng):
        n = len(parents)
        Pz = self.zero_model.predict_proba(parents)
        zcode = self.zero_model.code
        col1 = zcode.get(1, None)
        p_zero = Pz[:, col1] if col1 is not None else np.zeros(n)
        out = np.zeros(n)
        nonzero = rng.random(n) > p_zero
        if nonzero.any():
            draws = self.pos_model.sample(parents.loc[nonzero], rng)
            # zero-truncate by redrawing the zeros a few times
            for _ in range(10):
                zeros = draws == 0
                if not zeros.any():
                    break
                draws[zeros] = self.pos_model.sample(parents.loc[nonzero].loc[zeros], rng)
            draws[draws == 0] = 1
            out[nonzero.to_numpy() if hasattr(nonzero, "to_numpy") else nonzero] = draws
        return _clip(out, self.opts.get("lower"), self.opts.get("upper"))


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _gaussian_ll(resid, sigma) -> float:
    n = len(resid)
    return float(-0.5 * n * np.log(2 * np.pi * sigma**2) - 0.5 * np.sum(resid**2) / sigma**2)


def _clip(x, lower, upper):
    if lower is not None:
        x = np.maximum(x, lower)
    if upper is not None:
        x = np.minimum(x, upper)
    return x
