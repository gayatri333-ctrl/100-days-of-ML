import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier as SklearnGBC

from algorithm import GradientBoostingClassifierScratch, log_loss

# allow importing utils/ from parent folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import accuracy, precision, recall, f1_score
from utils.preprocessing import train_test_split


# ---- 1. Two overlapping blobs (overlap is what makes boosting overfit visible) ----
np.random.seed(42)
n_per_class = 150
class0 = np.random.randn(n_per_class, 2) * 1.3 + np.array([-1, -1])
class1 = np.random.randn(n_per_class, 2) * 1.3 + np.array([1, 1])
X = np.vstack([class0, class1])
y = np.array([0] * n_per_class + [1] * n_per_class)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ---- 2. Compare your Gradient Boosting vs sklearn's ----
n_est, lr, depth = 100, 0.1, 2

my_model = GradientBoostingClassifierScratch(n_estimators=n_est, learning_rate=lr, max_depth=depth)
my_model.fit(X_train, y_train)
my_preds = my_model.predict(X_test)
my_proba = my_model.predict_proba(X_test)

sk_model = SklearnGBC(n_estimators=n_est, learning_rate=lr, max_depth=depth, random_state=42)
sk_model.fit(X_train, y_train)
sk_preds = sk_model.predict(X_test)
sk_proba = sk_model.predict_proba(X_test)[:, 1]

print(f"===== Test Metrics (n_estimators={n_est}, learning_rate={lr}, max_depth={depth}) =====")
print(f"My Gradient Boosting      -> Accuracy: {accuracy(y_test, my_preds):.4f}, "
      f"F1: {f1_score(y_test, my_preds):.4f}, Log loss: {log_loss(y_test, my_proba):.4f}")
print(f"Sklearn Gradient Boosting -> Accuracy: {accuracy(y_test, sk_preds):.4f}, "
      f"F1: {f1_score(y_test, sk_preds):.4f}, Log loss: {log_loss(y_test, sk_proba):.4f}")
print("(Close but not identical: sklearn's trees choose split thresholds a little differently.)")

# ---- 3. A few predicted probabilities ----
print("\n===== Sample Predicted Probabilities (first 5 test points) =====")
for i in range(5):
    print(f"Point {i}: true={y_test[i]}, P(class 1)={my_proba[i]:.3f}, predicted={my_preds[i]}")

# ---- 4. Train vs test log loss after every round (fit a longer model once) ----
long_model = GradientBoostingClassifierScratch(n_estimators=200, learning_rate=lr, max_depth=depth)
long_model.fit(X_train, y_train)

train_curve = [log_loss(y_train, p) for p in long_model.staged_predict_proba(X_train)]
test_curve = [log_loss(y_test, p) for p in long_model.staged_predict_proba(X_test)]
test_acc_curve = [np.mean((p >= 0.5).astype(int) == y_test) for p in long_model.staged_predict_proba(X_test)]

best_round = int(np.argmin(test_curve)) + 1
print(f"\nBest number of rounds by test log loss: {best_round} (test log loss = {min(test_curve):.4f})")

print("\n===== Effect of number of rounds =====")
for rounds in [1, 5, 10, 25, 50, 100, 200]:
    print(f"rounds={rounds:<4} -> Train log loss: {train_curve[rounds-1]:.4f} | "
          f"Test log loss: {test_curve[rounds-1]:.4f} | Test accuracy: {test_acc_curve[rounds-1]:.4f}")

# ---- 5. Plot 1: train vs test log loss per round ----
plt.figure(figsize=(8, 5))
plt.plot(range(1, 201), train_curve, color="blue", label="Train log loss")
plt.plot(range(1, 201), test_curve, color="red", label="Test log loss")
plt.axvline(best_round, color="green", linestyle="--", alpha=0.6, label=f"Best round ({best_round})")
plt.xlabel("Boosting Round (number of trees)")
plt.ylabel("Log Loss")
plt.title("Day 26: Gradient Boosting Classifier - Train vs Test Log Loss")
plt.legend()
plt.savefig("day26_train_vs_test_logloss.png")
plt.show()

# ---- 6. Plot 2: predicted probability map ----
plt.figure(figsize=(8, 6))

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 150), np.linspace(y_min, y_max, 150))
grid_points = np.c_[xx.ravel(), yy.ravel()]

Z = my_model.predict_proba(grid_points).reshape(xx.shape)

plt.contourf(xx, yy, Z, levels=50, cmap="RdBu_r", alpha=0.7)
plt.colorbar(label="P(class = 1)")
plt.contour(xx, yy, Z, levels=[0.5], colors="k", linewidths=1.5)
plt.scatter(X_train[y_train == 0][:, 0], X_train[y_train == 0][:, 1], color="blue", edgecolor="k", s=20, label="Class 0")
plt.scatter(X_train[y_train == 1][:, 0], X_train[y_train == 1][:, 1], color="red", edgecolor="k", s=20, label="Class 1")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Day 26: Gradient Boosting Probability Map (black line = 0.5 boundary)")
plt.legend()
plt.savefig("day26_probability_map.png")
plt.show()