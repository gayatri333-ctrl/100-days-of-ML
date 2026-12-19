import numpy as np


# =====================================================================
# Log-likelihoods: how probable is the observed data, as a function of the parameters?
# =====================================================================
def bernoulli_log_likelihood(data, p):
    """
    Log-likelihood of coin flips (1 = heads, 0 = tails) when P(heads) = p.

        log L(p) = k * log(p) + (n - k) * log(1 - p)      (k heads out of n flips)

    p can be a single number or an array of candidate values.
    """
    data = np.asarray(data, dtype=float)
    k, n = data.sum(), len(data)
    p = np.clip(p, 1e-12, 1 - 1e-12)   # keep log() finite at exactly 0 or 1
    return k * np.log(p) + (n - k) * np.log(1 - p)


def gaussian_log_likelihood(data, mu, sigma):
    """
    Log-likelihood of data drawn from a normal distribution N(mu, sigma^2).

        log L(mu, sigma) = -n/2 * log(2 pi) - n * log(sigma) - sum((x - mu)^2) / (2 sigma^2)

    mu and sigma can be numbers or arrays (they broadcast together), which is handy
    for drawing a likelihood surface over a grid of candidate values.
    """
    data = np.asarray(data, dtype=float)
    n = len(data)
    s, ss = data.sum(), np.sum(data ** 2)
    sum_sq_dev = ss - 2 * np.asarray(mu) * s + n * np.asarray(mu) ** 2   # sum of (x - mu)^2
    return -0.5 * n * np.log(2 * np.pi) - n * np.log(sigma) - sum_sq_dev / (2 * np.asarray(sigma) ** 2)


# =====================================================================
# Closed-form maximum likelihood estimates
# =====================================================================
def mle_bernoulli(data):
    """MLE of P(heads) is simply the fraction of heads."""
    return float(np.mean(data))


def mle_gaussian(data):
    """
    MLE of (mean, standard deviation) for a normal distribution:
        mu_hat     = sample mean
        sigma_hat^2 = mean of squared deviations, dividing by n   (NOT n - 1)

    That division by n makes the variance estimate biased low. It is exactly what
    Gaussian Naive Bayes (Day 31) computed with Xk.var(axis=0).
    """
    data = np.asarray(data, dtype=float)
    mu = data.mean()
    return float(mu), float(np.sqrt(np.mean((data - mu) ** 2)))


def unbiased_variance(data):
    """The 'n - 1' variance estimate: not the maximum likelihood estimate, but unbiased."""
    return float(np.var(np.asarray(data, dtype=float), ddof=1))


# =====================================================================
# A generic maximum likelihood optimizer
# =====================================================================
def numerical_gradient(f, theta, eps=1e-6):
    """Slope of f in every direction, estimated by nudging each parameter slightly up and down."""
    theta = np.asarray(theta, dtype=float)
    grad = np.zeros_like(theta)
    for i in range(len(theta)):
        step = np.zeros_like(theta)
        step[i] = eps
        grad[i] = (f(theta + step) - f(theta - step)) / (2 * eps)
    return grad


def maximize(f, theta0, lr=0.1, n_iterations=1000, grad_tol=1e-8):
    """
    Gradient ASCENT: climb the log-likelihood f(theta) step by step.

    This works for ANY model whose log-likelihood you can write as a function of its
    parameters, with no closed-form solution and no hand-derived gradient. Compare with
    Day 2, where gradient DEscent walked down the loss; maximizing log-likelihood and
    minimizing negative log-likelihood are the same thing.

    Returns (best_theta, history_of_f_values).
    """
    theta = np.asarray(theta0, dtype=float).copy()
    history = [f(theta)]
    for _ in range(n_iterations):
        g = numerical_gradient(f, theta)
        if np.linalg.norm(g) < grad_tol:
            break
        theta = theta + lr * g
        history.append(f(theta))
    return theta, history


# =====================================================================
# Log-likelihoods of models you already built (average per data point)
# =====================================================================
def gaussian_regression_mean_ll(X, y):
    """
    Model: y = X.w + b + noise, with noise ~ N(0, sigma^2)      (the assumption behind Days 1-7)
    theta = [w_1 ... w_d, b, log_sigma]    (log sigma keeps sigma positive during optimization)
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    def f(theta):
        w, b, log_sigma = theta[:-2], theta[-2], theta[-1]
        resid = y - (X @ w + b)
        return np.mean(-0.5 * np.log(2 * np.pi) - log_sigma - 0.5 * (resid / np.exp(log_sigma)) ** 2)

    return f


def logistic_regression_mean_ll(X, y):
    """
    Model: P(y = 1 | x) = sigmoid(x.w + b)                      (Day 8)
    theta = [w_1 ... w_d, b]

    Each point's log-likelihood is  y*log(p) + (1-y)*log(1-p)  =  y*z - log(1 + e^z),  with z = x.w + b.
    Its negative is exactly the binary cross-entropy you minimized on Day 8.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    def f(theta):
        w, b = theta[:-1], theta[-1]
        z = X @ w + b
        return np.mean(y * z - np.logaddexp(0, z))

    return f


if __name__ == "__main__":
    # ---- 1. Coin flips ----
    flips = np.array([1] * 7 + [0] * 3)   # 7 heads, 3 tails
    grid = np.linspace(0.001, 0.999, 999)
    ll = bernoulli_log_likelihood(flips, grid)

    print("===== Coin flips: 7 heads out of 10 =====")
    print("Closed-form MLE (fraction of heads):", mle_bernoulli(flips))
    print("Best p found by trying 999 candidates:", round(float(grid[np.argmax(ll)]), 3))
    print(f"Log-likelihood at p=0.5: {bernoulli_log_likelihood(flips, 0.5):.3f}   at p=0.7: {bernoulli_log_likelihood(flips, 0.7):.3f}")

    no_heads = np.zeros(5)
    print(f"\nWith 0 heads in 5 flips, the MLE of P(heads) is {mle_bernoulli(no_heads)}: the model now says heads is impossible.")
    print("(This is the zero-probability problem that smoothing fixed in Days 32 and 33.)")

    # ---- 2. Gaussian: closed form vs numerical optimization ----
    rng = np.random.default_rng(42)
    data = rng.normal(5.0, 2.0, 200)

    mu_closed, sigma_closed = mle_gaussian(data)
    f = lambda th: gaussian_log_likelihood(data, th[0], np.exp(th[1])) / len(data)
    theta, history = maximize(f, [0.0, 0.0], lr=0.1, n_iterations=3000)

    print("\n===== Gaussian: 200 samples from N(mean 5, std 2) =====")
    print(f"Closed form:       mean {mu_closed:.5f}, std {sigma_closed:.5f}")
    print(f"Gradient ascent:   mean {theta[0]:.5f}, std {np.exp(theta[1]):.5f}   ({len(history) - 1} steps, started from mean 0, std 1)")

    # ---- 3. The MLE of the variance is biased ----
    n_small, trials, true_var = 5, 20000, 4.0
    mle_vars, unbiased_vars = [], []
    for _ in range(trials):
        sample = rng.normal(0.0, np.sqrt(true_var), n_small)
        mle_vars.append(mle_gaussian(sample)[1] ** 2)
        unbiased_vars.append(unbiased_variance(sample))

    print(f"\n===== Bias of the variance MLE ({trials} samples of size {n_small}, true variance {true_var}) =====")
    print(f"Average MLE variance (divide by n):       {np.mean(mle_vars):.3f}   (theory: {true_var * (n_small - 1) / n_small:.3f})")
    print(f"Average unbiased variance (divide by n-1): {np.mean(unbiased_vars):.3f}   (theory: {true_var:.3f})")