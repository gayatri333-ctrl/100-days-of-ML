import sys
import os
import importlib.util
import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB

from algorithm import GaussianNaiveBayesScratch, gaussian_pdf

# allow importing utils/ from parent folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import accuracy
from utils.preprocessing import train_test_split

# Load Day 8's logistic regression by exact path (avoids the algorithm.py name collision)
day08_path = os.path.join(os.path.dirname(__file__), "..", "day08_logistic_regression", "algorithm.py")
spec = importlib.util.spec_from_file_location("day08_algorithm", day08_path)
day08_algorithm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(day08_algorithm)
LogisticRegressionScratch = day08_algorithm.LogisticRegressionScratch


def log_loss(y_true, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


rng = np.random.default_rng(42)
n = 400  # points per class

# =====================================================================
# Two scenarios, one built to favor each model
# =====================================================================
# Scenario 1: SAME center, DIFFERENT spread. Features are independent inside each class,
# so Naive Bayes' assumption holds. The true boundary is a circle, which a straight line can't draw.
s1_X = np.vstack([rng.normal(0, 1.0, (n, 2)), rng.normal(0, 3.0, (n, 2))])
s1_y = np.array([0] * n + [1] * n)

# Scenario 2: both classes share a strongly CORRELATED covariance, with centers 1.5 apart along x.
# Naive Bayes ignores the correlation (assumption violated); logistic regression can exploit it.
cov = [[1.0, 0.9], [0.9, 1.0]]
s2_X = np.vstack([rng.multivariate_normal([0, 0], cov, n), rng.multivariate_normal([1.5, 0], cov, n)])
s2_y = np.array([0] * n + [1] * n)

scenarios = {
    "Scenario 1: different spreads, independent features": (s1_X, s1_y),
    "Scenario 2: strongly correlated features": (s2_X, s2_y),
}

# =====================================================================
# PART 1: Is my implementation correct? Compare with sklearn's GaussianNB
# =====================================================================
X_tr, X_te, y_tr, y_te = train_test_split(s1_X, s1_y, test_size=0.3, random_state=42)

mine = GaussianNaiveBayesScratch().fit(X_tr, y_tr)
sk = GaussianNB().fit(X_tr, y_tr)

print("===== Part 1: Check against sklearn's GaussianNB (2 classes) =====")
print(f"Priors match:    {np.allclose(mine.class_prior_, sk.class_prior_)}")
print(f"Means match:     {np.allclose(mine.theta_, sk.theta_)}")
print(f"Variances match: {np.allclose(mine.var_, sk.var_)}")
print(f"Largest difference in predicted probabilities: {np.max(np.abs(mine.predict_proba(X_te) - sk.predict_proba(X_te))):.2e}")
print(f"Test accuracy: mine {accuracy(y_te, mine.predict(X_te)):.4f} | sklearn {accuracy(y_te, sk.predict(X_te)):.4f}")

# multiclass check
c0 = rng.normal(0, 1, (80, 3)) + np.array([-2, 0, 0])
c1 = rng.normal(0, 1, (80, 3)) + np.array([2, 0, 0])
c2 = rng.normal(0, 1, (80, 3)) + np.array([0, 2.5, 2])
Xm = np.vstack([c0, c1, c2])
ym = np.array([0] * 80 + [1] * 80 + [2] * 80)
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.3, random_state=1)
mine_m = GaussianNaiveBayesScratch().fit(Xm_tr, ym_tr)
sk_m = GaussianNB().fit(Xm_tr, ym_tr)
print("\n3 classes, 3 features:")
print(f"Largest difference in predicted probabilities: {np.max(np.abs(mine_m.predict_proba(Xm_te) - sk_m.predict_proba(Xm_te))):.2e}")
print(f"Test accuracy: mine {accuracy(ym_te, mine_m.predict(Xm_te)):.4f} | sklearn {accuracy(ym_te, sk_m.predict(Xm_te)):.4f}")

# =====================================================================
# PART 2: Gaussian Naive Bayes vs Day 8 logistic regression
# =====================================================================
print("\n===== Part 2: Naive Bayes vs Logistic Regression (test accuracy) =====")
print(f"{'scenario':<55}{'Naive Bayes':<14}{'Logistic Reg':<14}")

results = {}
for title, (X, y) in scenarios.items():
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    gnb = GaussianNaiveBayesScratch().fit(X_tr, y_tr)
    lr = LogisticRegressionScratch(learning_rate=0.1, n_iterations=1000)
    lr.fit(X_tr, y_tr)
    acc_gnb = accuracy(y_te, gnb.predict(X_te))
    acc_lr = accuracy(y_te, lr.predict(X_te))
    results[title] = (gnb, lr, X_tr, X_te, y_tr, y_te, acc_gnb, acc_lr)
    print(f"{title:<55}{acc_gnb:<14.4f}{acc_lr:<14.4f}")

print("\nRoughly the best ANY classifier could do: about 0.84 in scenario 1 and about 0.96 in scenario 2.")
print("Scenario 1: Naive Bayes learns a different spread per class and bends the boundary into a circle;")
print("            a straight line (logistic regression) has no way to do that.")
print("Scenario 2: the correlation carries the information, and Naive Bayes throws it away by treating")
print("            the two features as independent.")

s2_title = "Scenario 2: strongly correlated features"
gnb2, lr2, X_tr2, X_te2, y_tr2, y_te2, _, _ = results[s2_title]
class0_rows = X_tr2[y_tr2 == 0]
print(f"\nIn scenario 2, the true correlation between the two features inside class 0 is "
      f"{np.corrcoef(class0_rows.T)[0, 1]:.2f}; Naive Bayes assumes it is 0.")

# =====================================================================
# PART 3: Overconfidence when the independence assumption fails
# =====================================================================
p_gnb = gnb2.predict_proba(X_te2)[:, 1]
p_lr = lr2.predict_proba(X_te2)

print("\n===== Part 3: Probability quality in scenario 2 =====")
print(f"Log loss (lower is better): Naive Bayes {log_loss(y_te2, p_gnb):.3f} | Logistic Regression {log_loss(y_te2, p_lr):.3f}")

for label, p in [("Naive Bayes", p_gnb), ("Logistic Regression", p_lr)]:
    confident = np.maximum(p, 1 - p) > 0.99
    share = confident.mean()
    if confident.any():
        acc_conf = np.mean((p[confident] >= 0.5) == y_te2[confident])
        print(f"{label:<20} says '>99% sure' for {share:6.1%} of test points, and is right on {acc_conf:.1%} of those")
    else:
        print(f"{label:<20} says '>99% sure' for 0.0% of test points")
print("A well-calibrated model that is 99% sure should be right about 99% of the time.")
print("Naive Bayes counts the same evidence twice when features are correlated, so its probabilities are too extreme.")

# =====================================================================
# PART 4: Why the computation happens in log space
# =====================================================================
d = 1000
Xh = np.vstack([rng.normal(-0.1, 1.0, (200, d)), rng.normal(0.1, 1.0, (200, d))])
yh = np.array([0] * 200 + [1] * 200)
Xh_tr, Xh_te, yh_tr, yh_te = train_test_split(Xh, yh, test_size=0.3, random_state=3)
gnb_h = GaussianNaiveBayesScratch().fit(Xh_tr, yh_tr)

x = Xh_te[0]
naive_products = [np.prod(gaussian_pdf(x, gnb_h.theta_[k], gnb_h.var_[k])) for k in range(2)]
log_sums = [np.log(gnb_h.class_prior_[k]) + np.sum(np.log(gaussian_pdf(x, gnb_h.theta_[k], gnb_h.var_[k]))) for k in range(2)]

print(f"\n===== Part 4: Underflow with {d} features =====")
print(f"Multiplying the {d} densities directly, for the 2 classes: {naive_products}   <- both underflow to exactly 0.0")
print(f"Adding their logs instead:                              {np.round(log_sums, 1)}   <- finite, and comparable")
print(f"Accuracy of the log-space classifier on {d} features: {accuracy(yh_te, gnb_h.predict(Xh_te)):.4f}")

# =====================================================================
# PLOTS
# =====================================================================
def plot_regions(ax, model, X, y, title):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], colors=["#FFB6B6", "#B6D7FF"], alpha=0.6)
    ax.scatter(X[y == 0][:, 0], X[y == 0][:, 1], color="red", edgecolor="k", s=14)
    ax.scatter(X[y == 1][:, 0], X[y == 1][:, 1], color="blue", edgecolor="k", s=14)
    ax.set_title(title, fontsize=10)


# ---- Figure 1: decision regions, scenarios x models ----
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for row, (title, (gnb, lr, X_tr, X_te, y_tr, y_te, acc_gnb, acc_lr)) in enumerate(results.items()):
    plot_regions(axes[row, 0], gnb, X_te, y_te, f"Naive Bayes (test acc {acc_gnb:.3f})")
    plot_regions(axes[row, 1], lr, X_te, y_te, f"Logistic Regression (test acc {acc_lr:.3f})")
    axes[row, 0].set_ylabel(title.split(":")[0], fontsize=11)
plt.suptitle("Day 31: Where Naive Bayes Wins and Where It Loses (test points shown)")
plt.tight_layout()
plt.savefig("day31_decision_regions.png")
plt.show()

# ---- Figure 2: reliability diagram for scenario 2 ----
plt.figure(figsize=(7, 6))
bins = np.linspace(0, 1, 11)
for label, p, color in [("Naive Bayes", p_gnb, "crimson"), ("Logistic Regression", p_lr, "steelblue")]:
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if mask.sum() >= 3:
            xs.append(p[mask].mean())
            ys.append(y_te2[mask].mean())
    plt.plot(xs, ys, marker="o", color=color, label=label)
plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
plt.xlabel("Predicted probability of class 1")
plt.ylabel("Actual fraction of class 1")
plt.title("Day 31: Calibration in Scenario 2 (Correlated Features)")
plt.legend()
plt.tight_layout()
plt.savefig("day31_calibration.png")
plt.show()