import os
import importlib.util
import numpy as np
import matplotlib.pyplot as plt

from algorithm import (
    bernoulli_log_likelihood,
    gaussian_log_likelihood,
    mle_bernoulli,
    mle_gaussian,
    unbiased_variance,
    maximize,
    gaussian_regression_mean_ll,
    logistic_regression_mean_ll,
)


def load_attr(folder, name):
    """Loads a class from another day's algorithm.py by exact path (every day's file has the same name)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", folder, "algorithm.py")
    spec = importlib.util.spec_from_file_location(folder, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


LinearRegressionScratch = load_attr("day01_linear_regression", "LinearRegressionScratch")
LogisticRegressionScratch = load_attr("day08_logistic_regression", "LogisticRegressionScratch")
GaussianNaiveBayesScratch = load_attr("day31_gaussian_naive_bayes", "GaussianNaiveBayesScratch")
CountVectorizerScratch = load_attr("day32_multinomial_naive_bayes", "CountVectorizerScratch")
MultinomialNaiveBayesScratch = load_attr("day32_multinomial_naive_bayes", "MultinomialNaiveBayesScratch")

# =====================================================================
# PART 1: More data makes the likelihood sharper
# =====================================================================
print("===== Part 1: More data makes the likelihood sharper (70% heads every time) =====")
grid = np.linspace(0.001, 0.999, 2000)
flip_counts = [10, 100, 1000]
coin_curves = {}
print(f"{'flips':<8}{'MLE':<8}{'plausible range of p (log-likelihood within 1.92 of the best, about 95%)':<75}")
for n in flip_counts:
    heads = int(0.7 * n)
    flips = np.array([1] * heads + [0] * (n - heads))
    ll = bernoulli_log_likelihood(flips, grid)
    ll_rel = ll - ll.max()
    coin_curves[n] = ll_rel
    plausible = grid[ll_rel >= -1.92]
    print(f"{n:<8}{mle_bernoulli(flips):<8.2f}{plausible.min():.3f} to {plausible.max():.3f}   (width {plausible.max() - plausible.min():.3f})")
print("The best guess never changes, but the data rules out more and more of the alternatives.")

# =====================================================================
# PART 2: The likelihood surface of a Gaussian
# =====================================================================
rng = np.random.default_rng(7)
sample = rng.normal(5.0, 2.0, 30)
mu_hat, sigma_hat = mle_gaussian(sample)

mu_axis = np.linspace(3.5, 6.5, 200)
sigma_axis = np.linspace(0.8, 4.0, 200)
MU, SIGMA = np.meshgrid(mu_axis, sigma_axis)
LL_surface = gaussian_log_likelihood(sample, MU, SIGMA)
best = np.unravel_index(np.argmax(LL_surface), LL_surface.shape)

print("\n===== Part 2: Likelihood surface for 30 samples from N(mean 5, std 2) =====")
print(f"Closed-form MLE:            mean {mu_hat:.3f}, std {sigma_hat:.3f}")
print(f"Best cell on a 200x200 grid: mean {mu_axis[best[1]]:.3f}, std {sigma_axis[best[0]]:.3f}")
print("True values: mean 5.000, std 2.000   (the MLE is the best guess for THIS sample, not the truth itself)")

# =====================================================================
# PART 3: Consistency: the error shrinks as the sample grows
# =====================================================================
print("\n===== Part 3: Error of the MLE as the sample size grows (400 repeats each; true mean 5, std 2) =====")
sizes = [5, 10, 20, 50, 100, 500, 2000]
err_mu, err_sigma = [], []
rng = np.random.default_rng(0)
print(f"{'n':<8}{'avg |mean error|':<20}{'avg |std error|':<18}")
for n in sizes:
    draws = rng.normal(5.0, 2.0, (400, n))
    err_mu.append(np.mean(np.abs(draws.mean(axis=1) - 5.0)))
    err_sigma.append(np.mean(np.abs(draws.std(axis=1) - 2.0)))   # ddof=0 is the MLE
    print(f"{n:<8}{err_mu[-1]:<20.4f}{err_sigma[-1]:<18.4f}")
print("Quadrupling the data roughly halves the error (error shrinks like 1 / sqrt(n)).")

# =====================================================================
# PART 4: Linear regression IS Gaussian maximum likelihood
# =====================================================================
np.random.seed(42)
X1 = 2 * np.random.rand(100, 1)
y1 = 5 + 3 * X1.flatten() + np.random.randn(100) * 0.5

day1 = LinearRegressionScratch().fit(X1, y1)
resid = y1 - day1.predict(X1)
rmse = np.sqrt(np.mean(resid ** 2))

f_reg = gaussian_regression_mean_ll(X1, y1)
theta_reg, hist_reg = maximize(f_reg, [0.0, 0.0, 0.0], lr=0.1, n_iterations=20000)

print("\n===== Part 4: Rediscovering Day 1 from the likelihood alone =====")
print("Assumption: y = w*x + b + noise, with noise ~ N(0, sigma^2). Start the search from w=0, b=0, sigma=1.")
print(f"Day 1 (normal equation):      w = {day1.weights[0]:.4f}, b = {day1.bias:.4f}")
print(f"Maximum likelihood ascent:    w = {theta_reg[0]:.4f}, b = {theta_reg[1]:.4f}   ({len(hist_reg) - 1} steps)")
print(f"Noise level: root-mean-square residual of Day 1 = {rmse:.4f} | MLE of sigma = {np.exp(theta_reg[2]):.4f}")
at_day1 = np.r_[day1.weights, day1.bias, np.log(rmse)]
nudged = at_day1 + np.array([0.1, 0.0, 0.0])
print(f"Average log-likelihood at the Day 1 weights: {f_reg(at_day1):.5f}   after nudging w by 0.1: {f_reg(nudged):.5f}")
print("Least squares is not a separate idea: it is what maximum likelihood says when the noise is Gaussian.")

# =====================================================================
# PART 5: Logistic regression IS Bernoulli maximum likelihood
# =====================================================================
np.random.seed(42)
blob0 = np.random.randn(50, 2) * 1.3 + np.array([-1, -1])
blob1 = np.random.randn(50, 2) * 1.3 + np.array([1, 1])
X2 = np.vstack([blob0, blob1])
y2 = np.array([0] * 50 + [1] * 50)

f_log = logistic_regression_mean_ll(X2, y2)
theta_log, hist_log = maximize(f_log, [0.0, 0.0, 0.0], lr=0.5, n_iterations=5000)

print("\n===== Part 5: Rediscovering Day 8 from the likelihood alone =====")
print(f"Maximum likelihood ascent:     w = {np.round(theta_log[:2], 4)}, b = {theta_log[2]:.4f}   (average log-likelihood {hist_log[-1]:.5f})")
day8_models = {}
for iters in (1000, 5000):
    m = LogisticRegressionScratch(learning_rate=0.1, n_iterations=iters).fit(X2, y2)
    day8_models[iters] = m
    ll_value = f_log(np.r_[m.weights, m.bias])
    print(f"Day 8, {iters:>4} iterations:        w = {np.round(m.weights, 4)}, b = {m.bias:.4f}   (average log-likelihood {ll_value:.5f})")
m5000 = day8_models[5000]
print(f"Day 8's cross-entropy loss at the end: {m5000.loss_history[-1]:.5f}   |   minus the average log-likelihood: {-f_log(np.r_[m5000.weights, m5000.bias]):.5f}")
print("Minimizing cross-entropy and maximizing the Bernoulli likelihood are the same job.")
print("At 1000 iterations Day 8 had not quite finished climbing; given enough steps it reaches the same peak.")

# =====================================================================
# PART 6: The Naive Bayes parameters were maximum likelihood estimates all along
# =====================================================================
print("\n===== Part 6: Naive Bayes parameters are MLEs =====")
gnb = GaussianNaiveBayesScratch().fit(X2, y2)
class0_feature0 = X2[y2 == 0][:, 0]
mu_c, sigma_c = mle_gaussian(class0_feature0)
print("Day 31 (Gaussian NB), feature 1 of class 0:")
print(f"    Day 31 learned mean {gnb.theta_[0, 0]:.5f}, std {np.sqrt(gnb.var_[0, 0]):.5f}")
print(f"    MLE from today     mean {mu_c:.5f}, std {sigma_c:.5f}   (same numbers: {np.isclose(gnb.theta_[0, 0], mu_c) and np.isclose(np.sqrt(gnb.var_[0, 0]), sigma_c, atol=1e-6)})")

docs = [
    "win the game", "great game and a big win", "the team won the game",
    "bake the cake", "bake bread and cake", "the cake needs sugar",
]
doc_labels = np.array([0, 0, 0, 1, 1, 1])
vec = CountVectorizerScratch().fit(docs)
Xc = vec.transform(docs)
vocab = vec.get_feature_names()
raw = MultinomialNaiveBayesScratch(alpha=0.0).fit(Xc, doc_labels)
smooth = MultinomialNaiveBayesScratch(alpha=1.0).fit(Xc, doc_labels)
mle_probs = raw.feature_count_ / raw.feature_count_.sum(axis=1, keepdims=True)
print("\nDay 32 (Multinomial NB), word probabilities with alpha = 0 equal 'count / total words in the class':")
print(f"    exp(feature_log_prob_) matches the MLE: {np.allclose(np.exp(raw.feature_log_prob_), mle_probs)}")
j = vocab.index("cake")
print(f"    P('cake' | sports): MLE = {np.exp(raw.feature_log_prob_[0, j]):.3f}   smoothed with alpha=1 = {np.exp(smooth.feature_log_prob_[0, j]):.3f}")
print("The MLE says 'cake' can never appear in a sports document, because it was never seen there.")
print("Smoothing nudges the estimate away from the MLE; Day 35 shows that nudge is a Bayesian prior.")

# =====================================================================
# PART 7: The MLE of the variance is biased
# =====================================================================
rng = np.random.default_rng(1)
n_small, trials, true_var = 5, 20000, 4.0
small = rng.normal(0.0, np.sqrt(true_var), (trials, n_small))
var_mle = small.var(axis=1)             # divide by n
var_unbiased = small.var(axis=1, ddof=1)  # divide by n - 1

print(f"\n===== Part 7: Bias of the variance MLE ({trials} samples of size {n_small}, true variance {true_var}) =====")
print(f"Average divide-by-n estimate (the MLE):  {var_mle.mean():.3f}   (theory {true_var * (n_small - 1) / n_small:.3f})")
print(f"Average divide-by-(n-1) estimate:        {var_unbiased.mean():.3f}   (theory {true_var:.3f})")
print(f"The MLE underestimates the variance on average, and the shortfall vanishes as n grows (see Part 3).")

# =====================================================================
# PLOTS
# =====================================================================
# ---- Figure 1: likelihood curves and the likelihood surface ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for n, color in zip(flip_counts, ["salmon", "darkorange", "seagreen"]):
    axes[0].plot(grid, coin_curves[n], color=color, label=f"{n} flips")
axes[0].axvline(0.7, color="black", linestyle="--", alpha=0.5, label="MLE = 0.7")
axes[0].set_ylim(-8, 0.5)
axes[0].set_xlabel("p = P(heads)")
axes[0].set_ylabel("log-likelihood minus its maximum")
axes[0].set_title("More data, sharper likelihood (70% heads each time)")
axes[0].legend()

top = LL_surface.max()
contour = axes[1].contourf(MU, SIGMA, LL_surface, levels=np.linspace(top - 20, top, 21), cmap="viridis", extend="min")
fig.colorbar(contour, ax=axes[1], label="log-likelihood")
axes[1].scatter([mu_hat], [sigma_hat], color="red", marker="*", s=220, label="MLE", zorder=3)
axes[1].scatter([5.0], [2.0], color="white", marker="x", s=120, label="true values", zorder=3)
axes[1].set_xlabel("mean")
axes[1].set_ylabel("standard deviation")
axes[1].set_title("Gaussian likelihood surface (30 samples)")
axes[1].legend()

plt.suptitle("Day 34: What the Likelihood Looks Like")
plt.tight_layout()
plt.savefig("day34_likelihood_curves.png")
plt.show()

# ---- Figure 2: consistency and bias ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
axes[0].loglog(sizes, err_mu, marker="o", color="steelblue", label="error of the mean estimate")
axes[0].loglog(sizes, err_sigma, marker="s", color="crimson", label="error of the std estimate")
axes[0].loglog(sizes, err_mu[0] * np.sqrt(sizes[0] / np.array(sizes)), "k--", alpha=0.5, label="1 / sqrt(n) reference")
axes[0].set_xlabel("sample size n")
axes[0].set_ylabel("average absolute error")
axes[0].set_title("The MLE converges to the truth as data grows")
axes[0].legend()

bins = np.linspace(0, 14, 60)
axes[1].hist(var_mle, bins=bins, alpha=0.55, color="crimson", label=f"MLE (divide by n), mean {var_mle.mean():.2f}")
axes[1].hist(var_unbiased, bins=bins, alpha=0.55, color="steelblue", label=f"divide by n-1, mean {var_unbiased.mean():.2f}")
axes[1].axvline(true_var, color="black", linestyle="--", label=f"true variance {true_var}")
axes[1].set_xlabel("estimated variance (samples of size 5)")
axes[1].set_ylabel("count")
axes[1].set_title("The MLE of the variance runs low")
axes[1].legend()

plt.suptitle("Day 34: Strengths and a Flaw of Maximum Likelihood")
plt.tight_layout()
plt.savefig("day34_consistency_and_bias.png")
plt.show()