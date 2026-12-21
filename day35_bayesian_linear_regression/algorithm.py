import numpy as np


def polynomial_design(x, degree):
    """
    Design matrix for 1-D inputs: columns are x^0 (the bias, all ones), x^1, ..., x^degree.
    The model is always  y = Phi @ w + noise,  whatever features Phi holds.
    """
    x = np.asarray(x, dtype=float).ravel()
    return np.vander(x, degree + 1, increasing=True)


def ridge_weights(Phi, y, lam):
    """Ridge regression (Day 5) with EVERY weight penalized, including the bias: (Phi'Phi + lam I)^-1 Phi'y."""
    Phi = np.asarray(Phi, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(Phi.shape[1]), Phi.T @ y)


class BayesianLinearRegressionScratch:
    """
    Bayesian linear regression: instead of ONE best weight vector, keep a whole
    probability distribution over the weights.

    The model has two ingredients, both Gaussian:
        prior:       w ~ N(0, (1 / prior_precision) * I)       "before seeing data, weights are probably small"
        likelihood:  y_i ~ N(w . phi_i, 1 / noise_precision)    "observations are the line plus Gaussian noise"

    (precision = 1 / variance. A large prior_precision means a confident belief that weights are near 0.)

    Because a Gaussian prior times a Gaussian likelihood is again Gaussian, the posterior,
    the belief about w AFTER seeing the data, has a closed form:

        S = (prior_precision * I + noise_precision * Phi'Phi)^-1          posterior covariance
        m = noise_precision * S @ Phi' y                                  posterior mean

    Things worth noticing:
      * m is EXACTLY ridge regression with lambda = prior_precision / noise_precision (Day 5).
        Ridge is the most probable weight vector under a Gaussian prior (the "MAP" estimate).
        Letting prior_precision -> 0 (a flat prior) turns it into ordinary least squares (Days 1 and 34).
      * S says how uncertain we still are about each weight. It shrinks as data arrives.
      * Predictions come with error bars. For a new input phi*:
            mean     = m . phi*
            variance = 1 / noise_precision  +  phi*' S phi*
                       (noise in the observations)   (uncertainty about the weights)
        The second term grows when phi* is far from the training data. A plain least-squares
        fit has no such warning.
      * log_evidence_ is the (log) probability of the data with the weights integrated out. It
        automatically balances fit against complexity, so it can pick a polynomial degree or a
        prior strength without any validation set.
    """

    def __init__(self, prior_precision=1.0, noise_precision=25.0):
        self.prior_precision = prior_precision
        self.noise_precision = noise_precision
        self.mean_ = None        # posterior mean of the weights
        self.cov_ = None         # posterior covariance of the weights
        self.precision_ = None   # inverse of cov_
        self.log_evidence_ = None

    def fit(self, Phi, y):
        Phi = np.asarray(Phi, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, m = Phi.shape
        a, b = self.prior_precision, self.noise_precision

        A = a * np.eye(m) + b * Phi.T @ Phi
        self.precision_ = A
        self.cov_ = np.linalg.inv(A)
        self.mean_ = b * self.cov_ @ Phi.T @ y

        # log p(y | alpha, beta): the data's probability with the weights integrated out
        resid = y - Phi @ self.mean_
        energy = 0.5 * b * resid @ resid + 0.5 * a * self.mean_ @ self.mean_
        _, logdet_A = np.linalg.slogdet(A)
        self.log_evidence_ = (0.5 * m * np.log(a) + 0.5 * n * np.log(b)
                              - energy - 0.5 * logdet_A - 0.5 * n * np.log(2 * np.pi))
        return self

    def partial_fit(self, Phi, y):
        """
        Sequential Bayesian updating: today's posterior becomes tomorrow's prior.
        Feeding the data in pieces gives exactly the same posterior as fitting it all at once.
        """
        Phi = np.asarray(Phi, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        m = Phi.shape[1]
        if self.precision_ is None:   # nothing seen yet: start from the prior
            self.precision_ = self.prior_precision * np.eye(m)
            self.mean_ = np.zeros(m)

        A_old, m_old = self.precision_, self.mean_
        A_new = A_old + self.noise_precision * Phi.T @ Phi
        cov_new = np.linalg.inv(A_new)
        self.mean_ = cov_new @ (A_old @ m_old + self.noise_precision * Phi.T @ y)
        self.precision_, self.cov_ = A_new, cov_new
        self.log_evidence_ = None
        return self

    def predict(self, Phi, return_std=False):
        """Predictive mean, and optionally the predictive standard deviation (noise + weight uncertainty)."""
        Phi = np.asarray(Phi, dtype=float)
        mean = Phi @ self.mean_
        if not return_std:
            return mean
        variance = 1.0 / self.noise_precision + np.sum((Phi @ self.cov_) * Phi, axis=1)
        return mean, np.sqrt(variance)

    def function_std(self, Phi):
        """Uncertainty about the underlying curve only (no observation noise)."""
        Phi = np.asarray(Phi, dtype=float)
        return np.sqrt(np.sum((Phi @ self.cov_) * Phi, axis=1))

    def sample_weights(self, n_samples, random_state=None):
        """Draw weight vectors from the posterior: each one is a curve the data considers plausible."""
        rng = np.random.default_rng(random_state)
        return rng.multivariate_normal(self.mean_, self.cov_, size=n_samples)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    true_w = np.array([0.5, 2.0])
    sigma = 0.3
    x = rng.uniform(-1, 1, 20)
    y = true_w[0] + true_w[1] * x + rng.normal(0, sigma, 20)
    Phi = polynomial_design(x, 1)

    alpha, beta = 1.0, 1 / sigma ** 2
    model = BayesianLinearRegressionScratch(alpha, beta).fit(Phi, y)
    ols = np.linalg.pinv(Phi.T @ Phi) @ Phi.T @ y
    ridge = ridge_weights(Phi, y, alpha / beta)

    print("===== 20 noisy points from y = 0.5 + 2x (noise std 0.3) =====")
    print("True weights:                         ", true_w)
    print("Ordinary least squares:               ", np.round(ols, 4))
    print("Bayesian posterior mean:              ", np.round(model.mean_, 4))
    print(f"Ridge with lambda = alpha/beta = {alpha / beta:.3f}: ", np.round(ridge, 4), "  <- same as the posterior mean:", np.allclose(model.mean_, ridge))
    print("Posterior std of each weight:         ", np.round(np.sqrt(np.diag(model.cov_)), 4), "  (the prior std was 1.0)")

    inside, outside = polynomial_design([0.0], 1), polynomial_design([3.0], 1)
    _, std_in = model.predict(inside, return_std=True)
    _, std_out = model.predict(outside, return_std=True)
    print(f"\nPredictive std at x = 0 (inside the data):   {std_in[0]:.3f}   (noise alone is {sigma:.3f})")
    print(f"Predictive std at x = 3 (far outside):       {std_out[0]:.3f}")

    seq = BayesianLinearRegressionScratch(alpha, beta)
    seq.partial_fit(Phi[:7], y[:7]).partial_fit(Phi[7:15], y[7:15]).partial_fit(Phi[15:], y[15:])
    print(f"\nFeeding the data in 3 pieces gives the same posterior as all at once: "
          f"{np.allclose(seq.mean_, model.mean_) and np.allclose(seq.cov_, model.cov_)}")

    print("\n===== Log evidence by polynomial degree (the data really is a straight line) =====")
    for degree in range(0, 6):
        m = BayesianLinearRegressionScratch(alpha, beta).fit(polynomial_design(x, degree), y)
        print(f"degree {degree}: log evidence = {m.log_evidence_:8.2f}")