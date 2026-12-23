import itertools
import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.mixture import GaussianMixture as SklearnGMM

from algorithm import GaussianMixtureScratch

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
RGB = np.array([plt.matplotlib.colors.to_rgb(c) for c in COLORS])

# =====================================================================
# Data: 4 overlapping Gaussian clusters of different shapes (we know the truth, so we can check)
# =====================================================================
rng = np.random.default_rng(7)
true_weights = np.array([0.30, 0.25, 0.25, 0.20])
true_means = np.array([[0.0, 0.0], [4.5, 0.0], [0.0, 4.5], [4.5, 4.5]])
true_covs = np.array([
    [[1.0, 0.5], [0.5, 1.0]],
    [[1.5, -0.8], [-0.8, 1.0]],
    [[0.8, 0.0], [0.0, 1.5]],
    [[1.0, 0.9], [0.9, 1.4]],
])
n = 800
true_labels = rng.choice(4, size=n, p=true_weights)
X = np.zeros((n, 2))
for k in range(4):
    idx = true_labels == k
    X[idx] = rng.multivariate_normal(true_means[k], true_covs[k], size=idx.sum())


def best_matching(pred, truth, k):
    """The relabelling of fitted components that agrees most with the true labels (clusters have no built-in names)."""
    best_perm, best_acc = None, -1.0
    for perm in itertools.permutations(range(k)):
        acc = np.mean(np.array(perm)[pred] == truth)
        if acc > best_acc:
            best_perm, best_acc = np.array(perm), acc
    return best_perm, best_acc


def draw_ellipse(ax, mean, cov, color, n_std=2.0):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    ax.add_patch(Ellipse(mean, width, height, angle=angle, fill=False, edgecolor=color, linewidth=2))


# =====================================================================
# PART 1: Recover the hidden clusters
# =====================================================================
gmm = GaussianMixtureScratch(n_components=4, n_init=10, random_state=0).fit(X)
perm, acc = best_matching(gmm.predict(X), true_labels, 4)   # perm[j] = which true cluster fitted component j matches
inverse = np.argsort(perm)                                    # inverse[k] = fitted component matching true cluster k

print("===== Part 1: Finding 4 hidden clusters in 800 unlabeled points =====")
print(f"EM stopped after {gmm.n_iter_} rounds (converged: {gmm.converged_}); best of 10 random restarts")
print(f"{'cluster':<9}{'true weight':<13}{'fitted':<9}{'true mean':<16}{'fitted mean':<16}")
for k in range(4):
    j = inverse[k]
    print(f"{k:<9}{true_weights[k]:<13.2f}{gmm.weights_[j]:<9.3f}{str(true_means[k]):<16}{str(np.round(gmm.means_[j], 2)):<16}")
print(f"Hard-assignment accuracy against the true (hidden) labels: {acc:.3f}")

supervised = GaussianMixtureScratch(n_components=4)
supervised.weights_ = np.array([np.mean(true_labels == k) for k in range(4)])
supervised.means_ = np.array([X[true_labels == k].mean(axis=0) for k in range(4)])
supervised.covariances_ = np.array([np.cov(X[true_labels == k].T, bias=True) + 1e-6 * np.eye(2) for k in range(4)])
print(f"\nMean log-likelihood of the data: EM (never saw the labels) {gmm.score(X):.4f} | fitted using the TRUE labels {supervised.score(X):.4f}")
print("EM can match or beat the label-based fit on this measure: it maximizes the likelihood of the data itself,")
print("which is not the same thing as matching the labels the data happened to be generated with.")

# =====================================================================
# PART 2: Same start, same answer as sklearn?
# =====================================================================
start_idx = np.random.default_rng(1).choice(n, size=4, replace=False)
w0 = np.full(4, 0.25)
m0 = X[start_idx].copy()
c0 = np.tile(np.cov(X.T) + 1e-6 * np.eye(2), (4, 1, 1))

mine = GaussianMixtureScratch(n_components=4, tol=1e-10, max_iter=2000, weights_init=w0, means_init=m0, covariances_init=c0).fit(X)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sk = SklearnGMM(n_components=4, covariance_type="full", tol=1e-10, max_iter=2000, reg_covar=1e-6,
                    weights_init=w0, means_init=m0, precisions_init=np.linalg.inv(c0)).fit(X)

print("\n===== Part 2: Same starting point as sklearn's GaussianMixture =====")
print(f"Largest difference in weights:     {np.max(np.abs(mine.weights_ - sk.weights_)):.2e}")
print(f"Largest difference in means:       {np.max(np.abs(mine.means_ - sk.means_)):.2e}")
print(f"Largest difference in covariances: {np.max(np.abs(mine.covariances_ - sk.covariances_)):.2e}")
print(f"Mean log-likelihood: mine {mine.score(X):.6f} | sklearn {sk.score(X):.6f}")

# =====================================================================
# PART 3: The log-likelihood only ever goes up
# =====================================================================
hist = np.array(gmm.log_likelihood_history_)
print("\n===== Part 3: EM never makes things worse =====")
print("Mean log-likelihood after the first rounds:", np.round(hist[:6], 4))
print(f"Total rounds: {len(hist) - 1}. Largest single-round DROP anywhere: {max(0.0, float(np.max(-np.diff(hist)))):.2e}  (the guarantee says 0)")

# =====================================================================
# PART 4: Local optima, and why restarts matter
# =====================================================================
n_runs = 50
single_runs = []
for seed in range(n_runs):
    g = GaussianMixtureScratch(n_components=4, n_init=1, random_state=seed).fit(X)
    single_runs.append((g.score(X), g))
final_lls = np.array([r[0] for r in single_runs])
best_ll = final_lls.max()
reached_best = final_lls > best_ll - 1e-3
worst_model = single_runs[int(np.argmin(final_lls))][1]

print(f"\n===== Part 4: {n_runs} separate runs, each from ONE random start =====")
print(f"Best mean log-likelihood found: {best_ll:.4f} | worst: {final_lls.min():.4f}")
print(f"Runs that reached the best optimum: {reached_best.sum()} of {n_runs}   (the rest got stuck at a worse local optimum)")
values, counts = np.unique(np.round(final_lls, 2), return_counts=True)
print("Distinct final values and how many runs ended there:")
for v, c in zip(values[::-1], counts[::-1]):
    print(f"    {v:.2f}  x {c}")

p_success = reached_best.mean()
trials = 10
hits = 0
for t in range(trials):
    g = GaussianMixtureScratch(n_components=4, n_init=10, random_state=1000 + t).fit(X)
    hits += g.score(X) > best_ll - 1e-3
print(f"\nWith 10 restarts per fit (keeping the best): {hits} of {trials} fits reached the best optimum.")
print(f"(If each restart succeeds {p_success:.0%} of the time, the chance that ALL 10 restarts fail is only {(1 - p_success) ** 10:.1e}.)")

# =====================================================================
# PART 5: How many clusters? BIC and AIC
# =====================================================================
Ks = list(range(1, 9))
bics, aics = [], []
for K in Ks:
    g = GaussianMixtureScratch(n_components=K, n_init=5, random_state=0).fit(X)
    bics.append(g.bic(X))
    aics.append(g.aic(X))

print("\n===== Part 5: Choosing the number of clusters (the truth is 4) =====")
print(f"{'K':<5}{'BIC':<12}{'AIC':<12}{'parameters':<12}")
for K, b, a in zip(Ks, bics, aics):
    p = GaussianMixtureScratch(n_components=K)
    p.means_ = np.zeros((K, 2))
    print(f"{K:<5}{b:<12.1f}{a:<12.1f}{p.n_parameters():<12}")
print(f"Best K by BIC: {Ks[int(np.argmin(bics))]} | best K by AIC: {Ks[int(np.argmin(aics))]}")
print("Both reward fit and punish the number of parameters; BIC punishes harder, so it prefers smaller models.")

diag = GaussianMixtureScratch(n_components=4, covariance_type="diag", n_init=5, random_state=0).fit(X)
print(f"\nAt K = 4: full covariances BIC {gmm.bic(X):.1f} | diagonal covariances BIC {diag.bic(X):.1f}  (lower is better)")
print("Diagonal covariances are Gaussian Naive Bayes' assumption (Day 31). Several of these clusters are tilted, so forcing")
print("axis-aligned ellipses costs fit that the saved parameters cannot make up for.")

# =====================================================================
# PART 6: Soft assignments
# =====================================================================
resp = gmm.predict_proba(X)
max_resp = resp.max(axis=1)
print("\n===== Part 6: Soft assignments (responsibilities) =====")
print(f"Points where the top cluster has under 90% responsibility: {np.sum(max_resp < 0.9)} of {n}")
ambiguous = np.argsort(max_resp)[:5]
print("The 5 most ambiguous points (responsibilities listed in the order of the true clusters 0, 1, 2, 3):")
for i in ambiguous:
    print(f"    point {np.round(X[i], 2)} -> {np.round(resp[i][inverse], 2)}   (its true cluster: {true_labels[i]})")
print("A hard clustering method would force each of these into one cluster; the mixture says how torn it is.")

sampled, _ = gmm.sample(n, random_state=0)
print(f"\nA fitted mixture can also GENERATE data. Mean log-likelihood of the real points {gmm.score(X):.3f} vs {gmm.score(sampled):.3f} for 800 points sampled from it.")

# =====================================================================
# PLOTS
# =====================================================================
# ---- Figure 1: truth, fitted mixture with soft colors, and the EM log-likelihood ----
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for k in range(4):
    axes[0].scatter(X[true_labels == k, 0], X[true_labels == k, 1], s=12, color=COLORS[k], alpha=0.7)
axes[0].set_title("The truth (hidden from the algorithm)")

blend = resp[:, inverse] @ RGB      # colour each point by a blend of its clusters' colours, weighted by responsibility
axes[1].scatter(X[:, 0], X[:, 1], s=14, color=blend)
for j in range(4):
    draw_ellipse(axes[1], gmm.means_[j], gmm.covariances_[j], COLORS[perm[j]])
    axes[1].scatter(*gmm.means_[j], marker="X", s=140, color="black", zorder=4)
axes[1].set_title("EM's answer: colours blend where a point is torn between clusters\n(ellipses = 2 standard deviations)")

axes[2].plot(np.arange(len(hist)), hist, marker="o", markersize=3, color="seagreen")
axes[2].set_xlabel("EM round")
axes[2].set_ylabel("mean log-likelihood of the data")
axes[2].set_title("Every round improves the likelihood")
for ax in axes[:2]:
    ax.set_xlabel("feature 1")
    ax.set_ylabel("feature 2")
plt.suptitle("Day 37: Finding Hidden Clusters with a Gaussian Mixture")
plt.tight_layout()
plt.savefig("day37_gmm_fit.png")
plt.show()

# ---- Figure 2: local optima and model selection ----
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
_, worst_perm_acc = best_matching(worst_model.predict(X), true_labels, 4)
axes[0].scatter(X[:, 0], X[:, 1], s=10, color="lightgray")
for j in range(4):
    draw_ellipse(axes[0], worst_model.means_[j], worst_model.covariances_[j], COLORS[j])
    axes[0].scatter(*worst_model.means_[j], marker="X", s=140, color="black", zorder=4)
axes[0].set_title(f"The worst single run (mean log-likelihood {final_lls.min():.3f})\nA bad local optimum: the components are not one-per-cluster")

order = np.argsort(final_lls)
axes[1].scatter(np.arange(n_runs), final_lls[order], color=np.where(reached_best[order], "seagreen", "crimson"))
axes[1].axhline(best_ll, color="gray", linestyle="--", label="best optimum found")
axes[1].set_xlabel("run (sorted by final likelihood)")
axes[1].set_ylabel("final mean log-likelihood")
axes[1].set_title(f"{n_runs} single-start runs: green reached the best optimum")
axes[1].legend()

axes[2].plot(Ks, bics, marker="o", color="navy", label="BIC")
axes[2].plot(Ks, aics, marker="s", color="darkorange", label="AIC")
axes[2].axvline(4, color="gray", linestyle="--", label="true K = 4")
axes[2].set_xlabel("number of components K")
axes[2].set_ylabel("information criterion (lower is better)")
axes[2].set_title("Choosing K")
axes[2].legend()
plt.suptitle("Day 37: EM Finds Local Optima; Restarts and BIC Make It Usable")
plt.tight_layout()
plt.savefig("day37_local_optima_and_bic.png")
plt.show()