import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge as SklearnRidge

from algorithm import BayesianLinearRegressionScratch, polynomial_design, ridge_weights

NOISE_STD = 0.2
BETA = 1.0 / NOISE_STD ** 2   # noise precision (we assume the noise level is known: 25)

# =====================================================================
# PART 1: The posterior tightens as data arrives (a straight line)
# =====================================================================
rng = np.random.default_rng(1)
true_w = np.array([-0.3, 0.5])
x_line = rng.uniform(-1, 1, 20)
y_line = true_w[0] + true_w[1] * x_line + rng.normal(0, NOISE_STD, 20)
Phi_line = polynomial_design(x_line, 1)
ALPHA_LINE = 2.0

print("===== Part 1: Belief about y = -0.3 + 0.5x as points arrive (prior precision 2, noise std 0.2) =====")
print(f"{'points seen':<13}{'mean intercept':<16}{'mean slope':<13}{'std intercept':<15}{'std slope':<10}")
line_models = {}
for k in [0, 1, 2, 5, 20]:
    m = BayesianLinearRegressionScratch(ALPHA_LINE, BETA).partial_fit(Phi_line[:k], y_line[:k])
    line_models[k] = m
    sd = np.sqrt(np.diag(m.cov_))
    print(f"{k:<13}{m.mean_[0]:<16.3f}{m.mean_[1]:<13.3f}{sd[0]:<15.3f}{sd[1]:<10.3f}")
print("(true intercept -0.3, true slope 0.5). With no data the belief is just the prior, and the uncertainty shrinks as points arrive")
print("(a point near x = 0 says almost nothing about the slope, which is why the slope std can stay put for a point or two).")

one_by_one = BayesianLinearRegressionScratch(ALPHA_LINE, BETA)
for i in range(20):
    one_by_one.partial_fit(Phi_line[i:i + 1], y_line[i:i + 1])
batch = BayesianLinearRegressionScratch(ALPHA_LINE, BETA).fit(Phi_line, y_line)
print(f"Updating one point at a time gives the same posterior as one batch fit: "
      f"{np.allclose(one_by_one.mean_, batch.mean_) and np.allclose(one_by_one.cov_, batch.cov_)}")

# =====================================================================
# PART 2: Error bars on a curved fit (sin, degree-7 polynomial)
# =====================================================================
def make_sine(n, rng):
    x = rng.uniform(-1, 1, n)
    return x, np.sin(np.pi * x) + rng.normal(0, NOISE_STD, n)


DEGREE = 7
ALPHA_SINE = 0.1
x_grid = np.linspace(-1.5, 1.5, 300)
Phi_grid = polynomial_design(x_grid, DEGREE)
inside = np.abs(x_grid) <= 1.0

rng = np.random.default_rng(3)
x_all, y_all = make_sine(80, rng)
sizes = [4, 8, 20, 80]

print(f"\n===== Part 2: Predictive uncertainty, degree-{DEGREE} polynomial fitted to noisy sin(pi x) =====")
print(f"{'training points':<17}{'avg std inside [-1, 1]':<25}{'avg std outside (|x| > 1)':<28}{'RMSE of the mean vs the truth (inside)':<10}")
sine_models = {}
for n in sizes:
    m = BayesianLinearRegressionScratch(ALPHA_SINE, BETA).fit(polynomial_design(x_all[:n], DEGREE), y_all[:n])
    sine_models[n] = m
    mean, std = m.predict(Phi_grid, return_std=True)
    rmse = np.sqrt(np.mean((mean[inside] - np.sin(np.pi * x_grid[inside])) ** 2))
    print(f"{n:<17}{std[inside].mean():<25.3f}{std[~inside].mean():<28.3f}{rmse:<10.3f}")
print(f"With enough data the error bar inside the range falls toward the noise level ({NOISE_STD}); outside the data it blows up. A least-squares fit gives no such warning.")

# =====================================================================
# PART 3: The posterior mean IS ridge regression
# =====================================================================
x20, y20 = x_all[:20], y_all[:20]
Phi20 = polynomial_design(x20, DEGREE)
rng_test = np.random.default_rng(99)
x_test, y_test = make_sine(300, rng_test)
Phi_test = polynomial_design(x_test, DEGREE)
ols = np.linalg.lstsq(Phi20, y20, rcond=None)[0]

print(f"\n===== Part 3: Prior strength = ridge penalty (20 points, degree {DEGREE}, lambda = prior_precision / noise_precision) =====")
print(f"{'prior precision':<17}{'lambda':<12}{'size of weights':<17}{'test MSE':<11}{'= my ridge':<13}{'= sklearn Ridge':<15}")
alphas_ridge = [1e-8, 1e-3, 1e-1, 1.0, 10.0, 100.0]
weight_norms, test_mses_alpha = [], []
for a in alphas_ridge:
    m = BayesianLinearRegressionScratch(a, BETA).fit(Phi20, y20)
    lam = a / BETA
    mine_ridge = ridge_weights(Phi20, y20, lam)
    sk_ridge = SklearnRidge(alpha=lam, fit_intercept=False).fit(Phi20, y20).coef_
    test_mse = np.mean((Phi_test @ m.mean_ - y_test) ** 2)
    weight_norms.append(np.linalg.norm(m.mean_))
    test_mses_alpha.append(test_mse)
    print(f"{a:<17g}{lam:<12.2g}{weight_norms[-1]:<17.2f}{test_mse:<11.4f}{str(np.allclose(m.mean_, mine_ridge)):<13}{str(np.allclose(m.mean_, sk_ridge, atol=1e-6)):<15}")
print(f"Ordinary least squares on the same data: size of weights {np.linalg.norm(ols):.2f}, test MSE {np.mean((Phi_test @ ols - y_test) ** 2):.4f}")
print("A flat prior (precision near 0) recovers least squares; a stronger prior shrinks the weights, exactly like Day 5's regularization path.")

# =====================================================================
# PART 4: The evidence chooses the model without a validation set
# =====================================================================
rng = np.random.default_rng(5)
x15, y15 = make_sine(15, rng)
degrees = list(range(0, 12))
evidence_deg, train_mse_deg, test_mse_deg = [], [], []
for d in degrees:
    m = BayesianLinearRegressionScratch(ALPHA_SINE, BETA).fit(polynomial_design(x15, d), y15)
    evidence_deg.append(m.log_evidence_)
    train_mse_deg.append(np.mean((polynomial_design(x15, d) @ m.mean_ - y15) ** 2))
    test_mse_deg.append(np.mean((polynomial_design(x_test, d) @ m.mean_ - y_test) ** 2))

print("\n===== Part 4: Choosing the polynomial degree from 15 points (prior precision 0.1) =====")
print(f"{'degree':<9}{'train MSE':<12}{'test MSE':<12}{'log evidence':<14}")
for d, tr, te, ev in zip(degrees, train_mse_deg, test_mse_deg, evidence_deg):
    print(f"{d:<9}{tr:<12.4f}{te:<12.4f}{ev:<14.2f}")
print(f"Best degree by evidence (uses only the 15 training points): {degrees[int(np.argmax(evidence_deg))]}")
print(f"Best degree by test error (uses 300 extra held-out points): {degrees[int(np.argmin(test_mse_deg))]}")
order = np.argsort(evidence_deg)[::-1]
print(f"The evidence of the top two degrees ({degrees[order[0]]} and {degrees[order[1]]}) differs by only {evidence_deg[order[0]] - evidence_deg[order[1]]:.2f}, effectively a tie.")
print(f"What the evidence does decisively is rule out the too-simple models: degree 0 scores {evidence_deg[0]:.1f}, degree 1 {evidence_deg[1]:.1f}, degree 2 {evidence_deg[2]:.1f}.")
print("Training error can only improve as the model gets more flexible (it is flat from degree 4 on); the evidence turns down, because it also asks how plausible a model that flexible was.")

alphas = np.logspace(-4, 3, 40)
Phi15 = polynomial_design(x15, DEGREE)
evidence_alpha, test_mse_alpha = [], []
for a in alphas:
    m = BayesianLinearRegressionScratch(a, BETA).fit(Phi15, y15)
    evidence_alpha.append(m.log_evidence_)
    test_mse_alpha.append(np.mean((Phi_test @ m.mean_ - y_test) ** 2))
best_alpha_ev = alphas[int(np.argmax(evidence_alpha))]
best_alpha_te = alphas[int(np.argmin(test_mse_alpha))]
print(f"\nChoosing the prior strength for a degree-{DEGREE} fit to the same 15 points:")
print(f"    best prior precision by evidence:   {best_alpha_ev:.3g}")
print(f"    best prior precision by test error: {best_alpha_te:.3g}")
te_at_ev = test_mse_alpha[int(np.argmax(evidence_alpha))]
print(f"    test MSE using the evidence's choice: {te_at_ev:.4f} | using the test-optimal choice: {min(test_mse_alpha):.4f} | with almost no regularization (precision {alphas[0]:.0e}): {test_mse_alpha[0]:.4f}")
print("The evidence picks a prior strength in the same good region without touching any held-out data.")

# =====================================================================
# PLOTS
# =====================================================================
# ---- Figure 1: the posterior tightening around the truth ----
fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), sharey=True)
x_plot = np.linspace(-1, 1, 50)
Phi_plot = polynomial_design(x_plot, 1)
for ax, k in zip(axes, [0, 1, 2, 5, 20]):
    m = line_models[k]
    for w in m.sample_weights(12, random_state=k):
        ax.plot(x_plot, Phi_plot @ w, color="crimson", alpha=0.35)
    ax.plot(x_plot, Phi_plot @ m.mean_, color="navy", linewidth=2, label="posterior mean")
    ax.plot(x_plot, Phi_plot @ true_w, color="black", linestyle="--", label="true line")
    ax.scatter(x_line[:k], y_line[:k], color="black", zorder=3, s=22)
    ax.set_title("prior (no data)" if k == 0 else f"{k} point{'s' if k > 1 else ''}")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-2, 2)
axes[0].legend(loc="upper left", fontsize=8)
plt.suptitle("Day 35: Each Red Line Is a Line the Data Considers Plausible; the Bundle Tightens as Points Arrive")
plt.tight_layout()
plt.savefig("day35_posterior_tightening.png")
plt.show()

# ---- Figure 2: error bars on the sine fit ----
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharey=True)
for ax, n in zip(axes, sizes):
    m = sine_models[n]
    mean, std = m.predict(Phi_grid, return_std=True)
    ax.fill_between(x_grid, mean - 2 * std, mean + 2 * std, color="steelblue", alpha=0.25, label="mean +/- 2 std")
    ax.plot(x_grid, np.sin(np.pi * x_grid), color="black", linestyle=":", label="true function")
    ax.plot(x_grid, mean, color="navy", linewidth=2, label="posterior mean")
    ax.scatter(x_all[:n], y_all[:n], color="crimson", zorder=3, s=22)
    ax.axvspan(-1.5, -1, color="gray", alpha=0.12)
    ax.axvspan(1, 1.5, color="gray", alpha=0.12)
    ax.set_title(f"{n} training points")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-2.5, 2.5)
axes[0].legend(loc="upper left", fontsize=8)
plt.suptitle("Day 35: Predictive Uncertainty (grey = no training data there; the bands explode)")
plt.tight_layout()
plt.savefig("day35_predictive_uncertainty.png")
plt.show()

# ---- Figure 3: evidence picks the degree and the prior strength ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
ax.plot(degrees, evidence_deg, marker="o", color="seagreen", label="log evidence (left axis)")
ax.set_xlabel("polynomial degree")
ax.set_ylabel("log evidence")
ax2 = ax.twinx()
ax2.plot(degrees, test_mse_deg, marker="s", color="crimson", label="test MSE (right axis)")
ax2.plot(degrees, train_mse_deg, marker="^", color="gray", label="train MSE (right axis)")
ax2.set_ylim(0, max(0.5, 3 * min(test_mse_deg)))
ax2.set_ylabel("MSE")
ax.set_title("Choosing the degree (15 training points)")
lines = ax.get_lines() + ax2.get_lines()
ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8)

ax = axes[1]
ax.semilogx(alphas, evidence_alpha, color="seagreen", label="log evidence (left axis)")
ax.axvline(best_alpha_ev, color="seagreen", linestyle="--", alpha=0.6)
ax.set_xlabel("prior precision (larger = stronger regularization)")
ax.set_ylabel("log evidence")
ax3 = ax.twinx()
ax3.semilogx(alphas, test_mse_alpha, color="crimson", label="test MSE (right axis)")
ax3.set_ylim(0, max(0.5, 3 * min(test_mse_alpha)))
ax3.set_ylabel("test MSE")
ax.set_title(f"Choosing the prior strength (degree {DEGREE})")
lines = ax.get_lines()[:1] + ax3.get_lines()
ax.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8)

plt.suptitle("Day 35: The Evidence Does the Job of a Validation Set")
plt.tight_layout()
plt.savefig("day35_evidence.png")
plt.show()