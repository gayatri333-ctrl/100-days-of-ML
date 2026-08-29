import sys
import os
import importlib.util
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForest

from algorithm import RandomForestClassifierScratch

# allow importing utils/ from parent folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import accuracy
from utils.preprocessing import train_test_split

# Load Day 19's single tree for comparison
day19_path = os.path.join(os.path.dirname(__file__), "..", "day19_decision_tree_gini", "algorithm.py")
spec = importlib.util.spec_from_file_location("day19_algorithm", day19_path)
day19_algorithm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(day19_algorithm)
DecisionTreeClassifierScratch = day19_algorithm.DecisionTreeClassifierScratch


# ---- 1. Generate noisier data with real overlap (forests shine here) ----
np.random.seed(42)
n_per_class = 150
class0 = np.random.randn(n_per_class, 2) * 1.3 + np.array([-1, -1])
class1 = np.random.randn(n_per_class, 2) * 1.3 + np.array([1, 1])
X = np.vstack([class0, class1])
y = np.array([0] * n_per_class + [1] * n_per_class)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ---- 2. Single Decision Tree vs Random Forest vs sklearn's Random Forest ----
single_tree = DecisionTreeClassifierScratch(max_depth=8)
single_tree.fit(X_train, y_train)
single_tree_preds = single_tree.predict(X_test)

my_forest = RandomForestClassifierScratch(n_trees=20, max_depth=8, max_features="sqrt", random_state=42)
my_forest.fit(X_train, y_train)
my_forest_preds = my_forest.predict(X_test)

sk_forest = SklearnRandomForest(n_estimators=20, max_depth=8, max_features="sqrt", random_state=42)
sk_forest.fit(X_train, y_train)
sk_forest_preds = sk_forest.predict(X_test)

print("===== Test Accuracy: Single Tree vs Random Forest =====")
print(f"Single Decision Tree (Day 19) -> Accuracy: {accuracy(y_test, single_tree_preds):.4f}")
print(f"My Random Forest (20 trees)   -> Accuracy: {accuracy(y_test, my_forest_preds):.4f}")
print(f"Sklearn Random Forest         -> Accuracy: {accuracy(y_test, sk_forest_preds):.4f}")

# ---- 3. Effect of number of trees on accuracy ----
print("\n===== Effect of n_trees on Test Accuracy =====")
tree_counts = [1, 5, 10, 20, 50, 100]
test_accs = []

for n_trees in tree_counts:
    forest = RandomForestClassifierScratch(n_trees=n_trees, max_depth=8, max_features="sqrt", random_state=42)
    forest.fit(X_train, y_train)
    preds = forest.predict(X_test)
    acc = accuracy(y_test, preds)
    test_accs.append(acc)
    print(f"n_trees={n_trees:<4} -> Test Accuracy: {acc:.4f}")

# ---- 4. Plot 1: accuracy vs number of trees ----
plt.figure(figsize=(8, 5))
plt.plot(tree_counts, test_accs, marker="o", color="forestgreen")
plt.axhline(accuracy(y_test, single_tree_preds), color="red", linestyle="--",
            label=f"Single Tree ({accuracy(y_test, single_tree_preds):.4f})")
plt.xlabel("Number of Trees in Forest")
plt.ylabel("Test Accuracy")
plt.title("Day 23: Random Forest — More Trees Generally Helps (Then Plateaus)")
plt.legend()
plt.savefig("day23_ntrees_vs_accuracy.png")
plt.show()

# ---- 5. Plot 2: decision boundary comparison (single tree vs forest) ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 150), np.linspace(y_min, y_max, 150))
grid_points = np.c_[xx.ravel(), yy.ravel()]

Z_single = single_tree.predict(grid_points).reshape(xx.shape)
Z_forest = my_forest.predict(grid_points).reshape(xx.shape)

for ax, Z, title in zip(axes, [Z_single, Z_forest], ["Single Tree (jagged, overfit)", "Random Forest (smoother)"]):
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], colors=["#FFB6B6", "#B6D7FF"], alpha=0.6)
    ax.scatter(X_train[y_train == 0][:, 0], X_train[y_train == 0][:, 1], color="red", edgecolor="k", s=15)
    ax.scatter(X_train[y_train == 1][:, 0], X_train[y_train == 1][:, 1], color="blue", edgecolor="k", s=15)
    ax.set_title(title)

plt.suptitle("Day 23: Random Forest Smooths Out a Single Tree's Overfit Boundary")
plt.tight_layout()
plt.savefig("day23_boundary_comparison.png")
plt.show()