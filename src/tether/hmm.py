"""A Gaussian Hidden Markov Model, written from scratch with numpy.

Why not a library? hmmlearn (the usual choice) has no ready-made install for
the newest Python versions, which stopped the daily job on a fresh laptop.
This file has no dependency beyond numpy, and tests/test_hmm.py checks it
gives the same answers as hmmlearn.

The model, in plain words
  * Each hidden mood k has a bell curve (multivariate normal) with its own
    centre (means_[k]) and spread (covars_[k]).
  * transmat_[i, j] = P(tomorrow's mood = j | today's mood = i)
  * startprob_[k]   = P(first day's mood = k)

Fitting = Baum-Welch (Expectation-Maximisation), repeated until the fit stops
improving:
  E-step: with the current parameters, run the forward-backward algorithm to
          get, for every day, how likely each mood is (gamma), and how often
          each mood is followed by each other mood (xi).
  M-step: re-estimate every parameter from those soft counts.
Each round can only improve (or keep) the log-likelihood, so it climbs to the
nearest hilltop; several random starts guard against a poor one.
"""

from __future__ import annotations

import numpy as np

LOG_2PI = np.log(2 * np.pi)


def log_gaussian(X: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
    """log f(x_t | mood k) for every day t and mood k (multivariate normal)."""
    n, d = X.shape
    out = np.empty((n, len(means)))
    for k, (mu, cov) in enumerate(zip(means, covars)):
        chol = np.linalg.cholesky(cov)
        z = np.linalg.solve(chol, (X - mu).T)          # whitened distances
        out[:, k] = -0.5 * (np.sum(z * z, axis=0) + d * LOG_2PI) \
            - np.sum(np.log(np.diag(chol)))
    return out


def _kmeans(X: np.ndarray, k: int, rng: np.random.Generator, n_iter: int = 100) -> np.ndarray:
    """Simple k-means (k-means++ start) to place the initial bell-curve centres."""
    centres = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centres], axis=0)
        centres.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    centres = np.array(centres)
    for _ in range(n_iter):
        labels = np.argmin(((X[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
        new = np.array([X[labels == j].mean(0) if np.any(labels == j) else centres[j]
                        for j in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return centres


class GaussianHMM:
    """Full-covariance Gaussian HMM with the same attribute names as hmmlearn."""

    def __init__(self, n_components: int, covariance_type: str = "full",
                 n_iter: int = 500, tol: float = 1e-4, random_state: int | None = None,
                 init_params: str = "stmc", min_covar: float = 1e-3,
                 covars_prior: float = 1e-2):
        if covariance_type != "full":
            raise ValueError("only covariance_type='full' is implemented")
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.n_iter, self.tol = n_iter, tol
        self.random_state = random_state
        self.init_params = init_params
        self.min_covar, self.covars_prior = min_covar, covars_prior
        self.n_iter_done = 0

    # ---------------------------------------------------------------- set-up
    def _initialise(self, X: np.ndarray) -> None:
        k, d = self.n_components, X.shape[1]
        rng = np.random.default_rng(self.random_state)
        if "s" in self.init_params:
            self.startprob_ = np.full(k, 1 / k)
        if "t" in self.init_params:
            self.transmat_ = np.full((k, k), 1 / k)
        if "m" in self.init_params:
            self.means_ = _kmeans(X, k, rng)
        if "c" in self.init_params:
            cov = np.atleast_2d(np.cov(X.T)) + self.min_covar * np.eye(d)
            self.covars_ = np.tile(cov, (k, 1, 1))

    # ---------------------------------------------------------------- E-step
    def _forward_backward(self, X: np.ndarray):
        """Scaled forward-backward. Returns log-likelihood, gamma (n,k), xi sum (k,k)."""
        log_b = log_gaussian(X, self.means_, self.covars_)
        shift = log_b.max(axis=1, keepdims=True)      # keep exp() in a safe range
        B = np.exp(log_b - shift)
        A, n, k = self.transmat_, len(X), self.n_components
        alpha, c = np.empty((n, k)), np.empty(n)
        a = self.startprob_ * B[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        for t in range(1, n):                         # forward: past -> today
            a = (alpha[t - 1] @ A) * B[t]
            c[t] = a.sum()
            alpha[t] = a / c[t]
        beta = np.empty((n, k))
        beta[-1] = 1.0
        for t in range(n - 2, -1, -1):                # backward: future -> today
            beta[t] = A @ (B[t + 1] * beta[t + 1]) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi_sum = A * (alpha[:-1].T @ (B[1:] * beta[1:] / c[1:, None]))
        log_lik = np.sum(np.log(c)) + shift.sum()
        return log_lik, gamma, xi_sum

    # ---------------------------------------------------------------- M-step
    def _m_step(self, X: np.ndarray, gamma: np.ndarray, xi_sum: np.ndarray) -> None:
        self.startprob_ = gamma[0] / gamma[0].sum()
        self.transmat_ = xi_sum / xi_sum.sum(axis=1, keepdims=True)
        weight = gamma.sum(axis=0)                    # soft number of days per mood
        self.means_ = (gamma.T @ X) / weight[:, None]
        covs = []
        for j in range(self.n_components):
            diff = X - self.means_[j]
            scatter = (gamma[:, j, None] * diff).T @ diff
            covs.append((self.covars_prior + scatter) / weight[j])
        self.covars_ = np.array(covs)

    # ---------------------------------------------------------------- public
    def fit(self, X: np.ndarray) -> "GaussianHMM":
        X = np.asarray(X, dtype=float)
        self.n_features = X.shape[1]
        self._initialise(X)
        prev = -np.inf
        for i in range(self.n_iter):
            log_lik, gamma, xi_sum = self._forward_backward(X)
            self._m_step(X, gamma, xi_sum)
            self.n_iter_done = i + 1
            if log_lik - prev < self.tol:
                break
            prev = log_lik
        return self

    def score(self, X: np.ndarray) -> float:
        """Log-likelihood of the data under the current parameters."""
        return float(self._forward_backward(np.asarray(X, dtype=float))[0])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(mood on day t | ALL days) - uses the future; for exploration only."""
        return self._forward_backward(np.asarray(X, dtype=float))[1]
