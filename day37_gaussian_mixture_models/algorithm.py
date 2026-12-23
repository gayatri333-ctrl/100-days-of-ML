import numpy as np


def logsumexp(a, axis=1):
    """log(sum(exp(a))) computed without overflow or underflow."""
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


class GaussianMixtureScratch:
    """
    A Gaussian mixture model fitted with the Expectation-Maximization (EM) algorithm.

        p(x) = sum over k of  weight_k * Normal(x | mean_k, covariance_k)

    Every point is imagined to come from ONE of K bell-shaped clusters, but we never see which.
    That hidden cluster label is a "latent variable". Gaussian Naive Bayes (Day 31) fitted bell
    curves when the labels were known; here they are not, so we alternate:

      E-step ("expectation"): with the current parameters, compute each point's RESPONSIBILITIES
          r[i, k] = P(cluster k | x_i) = weight_k * N(x_i | mean_k, cov_k) / p(x_i)
          Soft assignments: a point between two clusters is, say, 60% one and 40% the other.

      M-step ("maximization"): re-estimate the parameters, counting each point in proportion
          to its responsibility. These are the weighted versions of the ordinary maximum
          likelihood formulas from Days 31 and 34:
              N_k      = sum_i r[i, k]
              weight_k = N_k / N
              mean_k   = sum_i r[i, k] x_i / N_k
              cov_k    = sum_i r[i, k] (x_i - mean_k)(x_i - mean_k)' / N_k   (+ reg_covar on the diagonal)

    Each E+M round is guaranteed never to DECREASE the log-likelihood of the data. EM stops when the
    improvement falls below `tol`. It finds a LOCAL maximum, which depends on the starting point, so
    n_init > 1 runs several random restarts and keeps the best.

    covariance_type:
        "full" -> each cluster has its own full covariance matrix (tilted, stretched ellipses)
        "diag" -> each cluster has only per-feature variances (axis-aligned ellipses). This is the
                  same assumption Gaussian Naive Bayes makes.

    reg_covar is a small number added to every variance. Without it, a cluster could collapse onto
    a single point (variance 0), whose density is infinite, and the fit would break.

    Initialization here is deliberately simple: K random data points become the starting means.
    (Day 62 covers K-means++, the smarter way to choose starting points.)
    """

    def __init__(self, n_components=2, covariance_type="full", max_iter=200, tol=1e-6, reg_covar=1e-6,
                 n_init=1, random_state=None, weights_init=None, means_init=None, covariances_init=None):
        if covariance_type not in ("full", "diag"):
            raise ValueError("covariance_type must be 'full' or 'diag'")
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.n_init = n_init
        self.random_state = random_state
        self.weights_init = weights_init
        self.means_init = means_init
        self.covariances_init = covariances_init

        self.weights_ = None
        self.means_ = None
        self.covariances_ = None
        self.converged_ = False
        self.n_iter_ = 0
        self.log_likelihood_history_ = None      # mean log-likelihood after each round, for the best run
        self.run_log_likelihoods_ = None         # final mean log-likelihood of EVERY restart

    # ------------------------------------------------------------------
    def _log_gaussian(self, X, mean, cov):
        """log N(x | mean, cov) for every row of X."""
        d = X.shape[1]
        diff = X - mean
        if self.covariance_type == "diag":
            logdet = np.sum(np.log(cov))
            quad = np.sum(diff ** 2 / cov, axis=1)
        else:
            chol = np.linalg.cholesky(cov)
            solved = np.linalg.solve(chol, diff.T)          # solves chol @ y = diff'
            logdet = 2.0 * np.sum(np.log(np.diag(chol)))
            quad = np.sum(solved ** 2, axis=0)
        return -0.5 * (d * np.log(2 * np.pi) + logdet + quad)

    def _weighted_log_prob(self, X, weights, means, covs):
        """log(weight_k) + log N(x_i | mean_k, cov_k) for every point and every cluster."""
        out = np.zeros((X.shape[0], self.n_components))
        for k in range(self.n_components):
            out[:, k] = np.log(weights[k]) + self._log_gaussian(X, means[k], covs[k])
        return out

    def _e_step(self, X, params):
        weights, means, covs = params
        log_prob = self._weighted_log_prob(X, weights, means, covs)
        log_norm = logsumexp(log_prob, axis=1)               # log p(x_i)
        resp = np.exp(log_prob - log_norm[:, None])
        return float(np.mean(log_norm)), resp

    def _m_step(self, X, resp):
        n, d = X.shape
        nk = resp.sum(axis=0) + 10 * np.finfo(float).eps     # tiny guard against an empty cluster
        weights = nk / n
        means = (resp.T @ X) / nk[:, None]
        if self.covariance_type == "diag":
            covs = np.zeros((self.n_components, d))
            for k in range(self.n_components):
                covs[k] = (resp[:, k, None] * (X - means[k]) ** 2).sum(axis=0) / nk[k] + self.reg_covar
        else:
            covs = np.zeros((self.n_components, d, d))
            for k in range(self.n_components):
                diff = X - means[k]
                covs[k] = (resp[:, k, None] * diff).T @ diff / nk[k] + self.reg_covar * np.eye(d)
        return weights, means, covs

    def _initial_params(self, X, rng):
        n, d = X.shape
        K = self.n_components
        if self.means_init is not None:
            weights = np.array(self.weights_init if self.weights_init is not None else np.full(K, 1.0 / K), dtype=float)
            means = np.array(self.means_init, dtype=float)
            covs = np.array(self.covariances_init, dtype=float)
            return weights, means, covs

        means = X[rng.choice(n, size=K, replace=False)].copy()
        if self.covariance_type == "diag":
            covs = np.tile(X.var(axis=0) + self.reg_covar, (K, 1))
        else:
            overall = np.atleast_2d(np.cov(X.T)) + self.reg_covar * np.eye(d)
            covs = np.tile(overall, (K, 1, 1))
        return np.full(K, 1.0 / K), means, covs

    def _run_em(self, X, rng):
        params = self._initial_params(X, rng)
        history = []
        prev = -np.inf
        converged = False
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            ll, resp = self._e_step(X, params)
            history.append(ll)
            params = self._m_step(X, resp)
            if n_iter > 1 and abs(ll - prev) < self.tol:
                converged = True
                break
            prev = ll
        final_ll, _ = self._e_step(X, params)    # likelihood of the parameters we actually return
        history.append(final_ll)
        return params, history, converged, n_iter

    # ------------------------------------------------------------------
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        rng = np.random.default_rng(self.random_state)

        best = None
        self.run_log_likelihoods_ = []
        for _ in range(self.n_init):
            params, history, converged, n_iter = self._run_em(X, rng)
            self.run_log_likelihoods_.append(history[-1])
            if best is None or history[-1] > best[1][-1]:
                best = (params, history, converged, n_iter)

        (self.weights_, self.means_, self.covariances_), self.log_likelihood_history_, self.converged_, self.n_iter_ = best
        return self

    def predict_proba(self, X):
        """Responsibilities: P(cluster k | x) for every point."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        _, resp = self._e_step(X, (self.weights_, self.means_, self.covariances_))
        return resp

    def predict(self, X):
        """Hard assignment: the cluster with the largest responsibility."""
        return np.argmax(self.predict_proba(X), axis=1)

    def score_samples(self, X):
        """log p(x) for every point under the fitted mixture."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        return logsumexp(self._weighted_log_prob(X, self.weights_, self.means_, self.covariances_), axis=1)

    def score(self, X):
        """Average log-likelihood per point."""
        return float(np.mean(self.score_samples(X)))

    def n_parameters(self):
        d = self.means_.shape[1]
        K = self.n_components
        cov_params = K * d * (d + 1) / 2 if self.covariance_type == "full" else K * d
        return int(cov_params + K * d + (K - 1))

    def bic(self, X):
        """Bayesian information criterion: -2 log-likelihood + (number of parameters) * log(N). Lower is better."""
        n = len(X)
        return -2.0 * self.score(X) * n + self.n_parameters() * np.log(n)

    def aic(self, X):
        """Akaike information criterion: -2 log-likelihood + 2 * (number of parameters). Lower is better."""
        n = len(X)
        return -2.0 * self.score(X) * n + 2.0 * self.n_parameters()

    def sample(self, n_samples, random_state=None):
        """Draw new points from the fitted mixture. Returns (points, which cluster made each one)."""
        rng = np.random.default_rng(random_state)
        labels = rng.choice(self.n_components, size=n_samples, p=self.weights_)
        d = self.means_.shape[1]
        points = np.zeros((n_samples, d))
        for k in range(self.n_components):
            idx = labels == k
            if self.covariance_type == "diag":
                points[idx] = self.means_[k] + rng.normal(size=(idx.sum(), d)) * np.sqrt(self.covariances_[k])
            else:
                points[idx] = rng.multivariate_normal(self.means_[k], self.covariances_[k], size=idx.sum())
        return points, labels


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    true_weights = np.array([0.5, 0.3, 0.2])
    true_means = np.array([[0.0, 0.0], [5.0, 5.0], [0.0, 6.0]])
    true_covs = [np.array([[1.0, 0.0], [0.0, 1.0]]),
                 np.array([[1.5, 0.9], [0.9, 1.0]]),
                 np.array([[0.6, 0.0], [0.0, 1.2]])]
    n = 600
    labels = rng.choice(3, size=n, p=true_weights)
    X = np.zeros((n, 2))
    for k in range(3):
        idx = labels == k
        X[idx] = rng.multivariate_normal(true_means[k], true_covs[k], size=idx.sum())

    gmm = GaussianMixtureScratch(n_components=3, n_init=5, random_state=0).fit(X)

    order = np.argsort(gmm.means_[:, 0] + 10 * gmm.means_[:, 1])           # sort clusters so they line up with the truth
    true_order = np.argsort(true_means[:, 0] + 10 * true_means[:, 1])
    print("===== 600 points from 3 overlapping Gaussians =====")
    print("weights  (true) ", true_weights[true_order])
    print("weights  (EM)   ", np.round(gmm.weights_[order], 3))
    print("means    (true)\n", true_means[true_order])
    print("means    (EM)\n", np.round(gmm.means_[order], 2))

    hist = np.array(gmm.log_likelihood_history_)
    print(f"\nEM ran {gmm.n_iter_} rounds (converged: {gmm.converged_}). Mean log-likelihood: first {hist[0]:.4f} -> last {hist[-1]:.4f}")
    print("The log-likelihood never decreased:", bool(np.all(np.diff(hist) >= -1e-10)))

    print("\nChoosing the number of clusters with BIC (lower is better):")
    for K in range(1, 6):
        m = GaussianMixtureScratch(n_components=K, n_init=5, random_state=0).fit(X)
        print(f"    K = {K}: BIC = {m.bic(X):9.1f}")