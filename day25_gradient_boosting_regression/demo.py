import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor as SklearnGBR

from algorithm import GradientBoostingRegressorScratch

# allow importing utils/ from parent folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import mse, r2_score
from utils.preprocessing import train_test_split


# ---- 1. Noisy sine wave data ----
np.random.seed(42)
X = np.sort(np.random.rand(150, 1) * 10, axis=0)
y = np.sin(X[:, 0]) + np.random.randn(150) * 0.15

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# ---- 2. Compare your Gradient Boosting vs sklearn's ----
n_est, lr, depth = 100, 0.1, 2

my_model = GradientBoostingRegressorScratch(n_estimators=n_est, learning_rate=lr, max_depth=depth)
my_model.fit(X_train, y_train)
my_preds = my_model.predict(X_test)

sk_model = SklearnGBR(n_estimators=n_est, learning_rate=lr, max_depth=depth, random_state=42)
sk_model.fit(X_train, y_train)
sk_preds = sk_model.predict(X_test)

print(f"===== Test Metrics (n_estimators={n_est}, learning_rate={lr}, max_depth={depth}) =====")
print(f"My Gradient Boosting      -> MSE: {mse(y_test, my_preds):.4f}, R2: {r2_score(y_test, my_preds):.4f}")
print(f"Sklearn Gradient Boosting -> MSE: {mse(y_test, sk_preds):.4f}, R2: {r2_score(y_test, sk_preds):.4f}")
print("(Close but not identical: sklearn's trees pick split thresholds slightly differently.)")

# ---- 3. Train vs test error after each boosting round ----
train_curve = [mse(y_train, p) for p in my_model.staged_predict(X_train)]
test_curve = [mse(y_test, p) for p in my_model.staged_predict(X_test)]

best_round = int(np.argmin(test_curve)) + 1
print(f"\nBest number of rounds by test MSE: {best_round} (test MSE = {min(test_curve):.4f})")

# ---- 4. Effect of learning rate ----
print("\n===== Effect of learning_rate (100 rounds each) =====")
learning_rates = [0.01, 0.05, 0.1, 0.5, 1.0]
lr_test_mses = []
for rate in learning_rates:
    m = GradientBoostingRegressorScratch(n_estimators=100, learning_rate=rate, max_depth=2)
    m.fit(X_train, y_train)
    score = mse(y_test, m.predict(X_test))
    lr_test_mses.append(score)
    print(f"learning_rate={rate:<5} -> Test MSE: {score:.4f}")

# ---- 5. Plot 1: train vs test error per boosting round ----
plt.figure(figsize=(8, 5))
plt.plot(range(1, n_est + 1), train_curve, color="blue", label="Train MSE")
plt.plot(range(1, n_est + 1), test_curve, color="red", label="Test MSE")
plt.axvline(best_round, color="green", linestyle="--", alpha=0.6, label=f"Best round ({best_round})")
plt.xlabel("Boosting Round (number of trees)")
plt.ylabel("MSE")
plt.title("Day 25: Gradient Boosting - Train vs Test Error")
plt.legend()
plt.savefig("day25_train_vs_test_curve.png")
plt.show()

# ---- 6. Plot 2: the fit improving as more trees are added ----
X_smooth = np.linspace(0, 10, 300).reshape(-1, 1)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, rounds in zip(axes, [1, 10, 100]):
    m = GradientBoostingRegressorScratch(n_estimators=rounds, learning_rate=0.1, max_depth=2)
    m.fit(X_train, y_train)
    ax.scatter(X_train, y_train, color="gray", alpha=0.6, s=20, label="Train data")
    ax.plot(X_smooth, np.sin(X_smooth[:, 0]), color="black", linestyle=":", label="True function")
    ax.plot(X_smooth, m.predict(X_smooth), color="red", linewidth=2, label="Prediction")
    ax.set_title(f"{rounds} tree(s)")
    ax.set_ylim(-2, 2)
    ax.legend(fontsize=8)

plt.suptitle("Day 25: Gradient Boosting - Each Round Corrects the Previous Rounds' Errors")
plt.tight_layout()
plt.savefig("day25_fit_progression.png")
plt.show()