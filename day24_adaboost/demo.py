import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier as SklearnAdaBoost
from sklearn.tree import DecisionTreeClassifier as SklearnStump

from algorithm import AdaBoostScratch

# allow importing utils/ from parent folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import accuracy
from utils.preprocessing import train_test_split


# ---- 1. Generate data with real overlap ----
np.random.seed(42)
n_per_class = 150
class0 = np.random.randn(n_per_class, 2) * 1.2 + np.array([-1, -1])
class1 = np.random.randn(n_per_class, 2) * 1.2 + np.array([1, 1])
X = np.vstack([class0, class1])
y = np.array([0] * n_per_class + [1] * n_per_class)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ---- 2. Compare your AdaBoost vs sklearn's AdaBoost ----
n_est_fixed = 30

my_model = AdaBoostScratch(n_estimators=n_est_fixed)
my_model.fit(X_train, y_train)
my_preds = my_model.predict(X_test)

sklearn_stump = SklearnStump(max_depth=1)
sk_model = SklearnAdaBoost(estimator=sklearn_stump, n_estimators=n_est_fixed, random_state=42)
sk_model.fit(X_train, y_train)
sk_preds = sk_model.predict(X_test)

print(f"===== Test Accuracy Comparison (n_estimators={n_est_fixed}) =====")
print(f"My AdaBoost      -> Accuracy: {accuracy(y_test, my_preds):.4f}")
print(f"Sklearn AdaBoost -> Accuracy: {accuracy(y_test, sk_preds):.4f}")

# ---- 3. Effect of n_estimators (does more boosting rounds help?) ----
print("\n===== Effect of n_estimators on Test Accuracy =====")
estimator_counts = [1, 5, 10, 20, 50, 100]
test_accs = []

for n_est in estimator_counts:
    m = AdaBoostScratch(n_estimators=n_est)
    m.fit(X_train, y_train)
    preds = m.predict(X_test)
    acc = accuracy(y_test, preds)
    test_accs.append(acc)
    print(f"n_estimators={n_est:<4} -> Test Accuracy: {acc:.4f}")

# ---- 4. Plot 1: accuracy vs number of estimators ----
plt.figure(figsize=(8, 5))
plt.plot(estimator_counts, test_accs, marker="o", color="crimson")
plt.xlabel("Number of Stumps (n_estimators)")
plt.ylabel("Test Accuracy")
plt.title("Day 24: AdaBoost — Accuracy vs Number of Weak Learners")
plt.savefig("day24_nestimators_vs_accuracy.png")
plt.show()

# ---- 5. Plot 2: decision boundary ----
plt.figure(figsize=(8, 6))

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
grid_points = np.c_[xx.ravel(), yy.ravel()]

Z = my_model.predict(grid_points).reshape(xx.shape)

plt.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], colors=["#FFB6B6", "#B6D7FF"], alpha=0.6)
plt.scatter(X_train[y_train == 0][:, 0], X_train[y_train == 0][:, 1], color="red", edgecolor="k", label="Class 0")
plt.scatter(X_train[y_train == 1][:, 0], X_train[y_train == 1][:, 1], color="blue", edgecolor="k", label="Class 1")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title(f"Day 24: AdaBoost Decision Boundary ({n_est_fixed} stumps combined)")
plt.legend()
plt.savefig("day24_decision_boundary.png")
plt.show()