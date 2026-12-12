import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

from algorithm import XGBoostScratch, log_loss

# allow importing utils/ from parent folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import mse, r2_score, accuracy, f1_score
from utils.preprocessing import train_test_split


# =====================================================================
# PART 1: Regression on a noisy sine wave
# =====================================================================
np.random.seed(42)
X = np.sort(np.random.rand(200, 1) * 10, axis=0)
y = np.sin(X[:, 0]) + np.random.randn(200) * 0.15

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# ---- 1a. Compare against sklearn ----
# HistGradientBoosting is the closest sklearn relative of XGBoost. It is NOT an
# exact match: it bins features into histograms and has no gamma parameter,
# so expect similar quality rather than identical numbers.
my_model = XGBoostScratch(n_estimators=100, learning_rate=0.1, max_depth=3, reg_lambda=1.0, gamma=0.0)
my_model.fit(X_train, y_train)
my_preds = my_model.predict(X_test)

sk_model = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_depth=3,
                                         l2_regularization=1.0, min_samples_leaf=1, random_state=42)
sk_model.fit(X_train, y_train)
sk_preds = sk_model.predict(X_test)

print("===== Regression: Test Metrics =====")
print(f"My XGBoost-style  -> MSE: {mse(y_test, my_preds):.4f}, R2: {r2_score(y_test, my_preds):.4f}")
print(f"Sklearn HistGB    -> MSE: {mse(y_test, sk_preds):.4f}, R2: {r2_score(y_test, sk_preds):.4f}")

# ---- 1b. Effect of lambda (L2 penalty on leaf weights) ----
print("\n===== Effect of reg_lambda (gamma=0, 100 rounds) =====")
for lam in [0.0, 1.0, 10.0, 100.0]:
    m = XGBoostScratch(n_estimators=100, learning_rate=0.1, max_depth=3, reg_lambda=lam, gamma=0.0)
    m.fit(X_train, y_train)
    print(f"reg_lambda={lam:<6} -> Train MSE: {mse(y_train, m.predict(X_train)):.4f} | "
          f"Test MSE: {mse(y_test, m.predict(X_test)):.4f}")

# ---- 1c. Effect of gamma (minimum gain needed to split) ----
print("\n===== Effect of gamma (reg_lambda=1, 100 rounds) =====")
for gam in [0.0, 0.01, 0.05, 0.2, 0.5, 2.0]:
    m = XGBoostScratch(n_estimators=100, learning_rate=0.1, max_depth=3, reg_lambda=1.0, gamma=gam)
    m.fit(X_train, y_train)
    print(f"gamma={gam:<5} -> avg leaves/tree: {m.avg_leaves_per_tree():.2f} | "
          f"Train MSE: {mse(y_train, m.predict(X_train)):.4f} | "
          f"Test MSE: {mse(y_test, m.predict(X_test)):.4f}")

# ---- 1d. Train vs test error after every round ----
long_model = XGBoostScratch(n_estimators=200, learning_rate=0.1, max_depth=3, reg_lambda=1.0, gamma=0.0)
long_model.fit(X_train, y_train)
train_curve = [mse(y_train, F) for F in long_model.staged_raw(X_train)]
test_curve = [mse(y_test, F) for F in long_model.staged_raw(X_test)]
best_round = int(np.argmin(test_curve)) + 1
print(f"\nBest number of rounds by test MSE: {best_round} (test MSE = {min(test_curve):.4f})")


# =====================================================================
# PART 2: Binary classification (objective = binary:logistic)
# =====================================================================
np.random.seed(42)
n_per_class = 150
class0 = np.random.randn(n_per_class, 2) * 1.3 + np.array([-1, -1])
class1 = np.random.randn(n_per_class, 2) * 1.3 + np.array([1, 1])
Xc = np.vstack([class0, class1])
yc = np.array([0] * n_per_class + [1] * n_per_class)

Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.3, random_state=42)

my_clf = XGBoostScratch(n_estimators=100, learning_rate=0.1, max_depth=3, reg_lambda=1.0,
                        objective="binary:logistic")
my_clf.fit(Xc_train, yc_train)
my_clf_preds = my_clf.predict(Xc_test)
my_clf_proba = my_clf.predict_proba(Xc_test)

sk_clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=3,
                                        l2_regularization=1.0, min_samples_leaf=1, random_state=42)
sk_clf.fit(Xc_train, yc_train)
sk_clf_preds = sk_clf.predict(Xc_test)
sk_clf_proba = sk_clf.predict_proba(Xc_test)[:, 1]

print("\n===== Classification: Test Metrics =====")
print(f"My XGBoost-style -> Accuracy: {accuracy(yc_test, my_clf_preds):.4f}, "
      f"F1: {f1_score(yc_test, my_clf_preds):.4f}, Log loss: {log_loss(yc_test, my_clf_proba):.4f}")
print(f"Sklearn HistGB   -> Accuracy: {accuracy(yc_test, sk_clf_preds):.4f}, "
      f"F1: {f1_score(yc_test, sk_clf_preds):.4f}, Log loss: {log_loss(yc_test, sk_clf_proba):.4f}")
print(f"Feature importances (share of total split gain): {np.round(my_clf.feature_importances(), 3)}")


# =====================================================================
# PLOTS
# =====================================================================

# ---- Plot 1: how regularization changes the fitted curve ----
X_smooth = np.linspace(0, 10, 300).reshape(-1, 1)
settings = [(0.0, 0.0), (10.0, 0.0), (1.0, 0.5)]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (lam, gam) in zip(axes, settings):
    m = XGBoostScratch(n_estimators=100, learning_rate=0.1, max_depth=3, reg_lambda=lam, gamma=gam)
    m.fit(X_train, y_train)
    ax.scatter(X_train, y_train, color="gray", alpha=0.6, s=20, label="Train data")
    ax.plot(X_smooth, np.sin(X_smooth[:, 0]), color="black", linestyle=":", label="True function")
    ax.plot(X_smooth, m.predict(X_smooth), color="red", linewidth=2, label="Prediction")
    ax.set_title(f"lambda={lam}, gamma={gam}\ntest MSE={mse(y_test, m.predict(X_test)):.4f}")
    ax.set_ylim(-2, 2)
    ax.legend(fontsize=8)

plt.suptitle("Day 27: XGBoost-Style Regularization - How lambda and gamma Change the Fit")
plt.tight_layout()
plt.savefig("day27_regularization_fits.png")
plt.show()

# ---- Plot 2: train vs test MSE per round ----
plt.figure(figsize=(8, 5))
plt.plot(range(1, 201), train_curve, color="blue", label="Train MSE")
plt.plot(range(1, 201), test_curve, color="red", label="Test MSE")
plt.axvline(best_round, color="green", linestyle="--", alpha=0.6, label=f"Best round ({best_round})")
plt.xlabel("Boosting Round (number of trees)")
plt.ylabel("MSE")
plt.title("Day 27: XGBoost-Style Booster - Train vs Test Error")
plt.legend()
plt.savefig("day27_train_vs_test_curve.png")
plt.show()