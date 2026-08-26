import sys
import os
import numpy as np
import matplotlib.pyplot as plt

from algorithm import (
    DecisionTreeClassifierScratch,
    prune_tree,
    count_nodes,
    count_leaves,
    _accuracy,
)

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.preprocessing import train_test_split


# ---- 1. Generate data with realistic overlap ----
np.random.seed(42)
class0 = np.random.randn(100, 2) + np.array([-1, -1])
class1 = np.random.randn(100, 2) + np.array([1, 1])
X = np.vstack([class0, class1])
y = np.array([0] * 100 + [1] * 100)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(f"Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")

# ---- 2. Compare pruned vs unpruned across several starting depths ----
print("\n===== Pruning Effect Across Different max_depth Values =====")
depths = [3, 5, 8, 12, 20]

results = []
for depth in depths:
    tree = DecisionTreeClassifierScratch(max_depth=depth, min_samples_split=2)
    tree.fit(X_train, y_train)

    nodes_before = count_nodes(tree.root)
    test_acc_before = _accuracy(y_test, tree.predict(X_test))

    tree.root = prune_tree(tree.root, X_val, y_val)

    nodes_after = count_nodes(tree.root)
    test_acc_after = _accuracy(y_test, tree.predict(X_test))

    results.append((depth, nodes_before, nodes_after, test_acc_before, test_acc_after))
    print(f"depth={depth:<4} nodes: {nodes_before:>3} -> {nodes_after:<3} | "
          f"test acc: {test_acc_before:.4f} -> {test_acc_after:.4f}")

# ---- 3. Plot 1: node count before/after pruning ----
depths_arr = [r[0] for r in results]
nodes_before_arr = [r[1] for r in results]
nodes_after_arr = [r[2] for r in results]

plt.figure(figsize=(8, 5))
width = 0.35
x_pos = np.arange(len(depths_arr))
plt.bar(x_pos - width/2, nodes_before_arr, width, label="Before Pruning", color="salmon")
plt.bar(x_pos + width/2, nodes_after_arr, width, label="After Pruning", color="mediumseagreen")
plt.xticks(x_pos, [f"depth={d}" for d in depths_arr])
plt.ylabel("Number of Nodes")
plt.title("Day 22: Pruning Reduces Tree Size at Every Depth")
plt.legend()
plt.savefig("day22_node_count_comparison.png")
plt.show()

# ---- 4. Plot 2: test accuracy before/after pruning ----
test_acc_before_arr = [r[3] for r in results]
test_acc_after_arr = [r[4] for r in results]

plt.figure(figsize=(8, 5))
plt.plot(depths_arr, test_acc_before_arr, marker="o", color="salmon", label="Before Pruning")
plt.plot(depths_arr, test_acc_after_arr, marker="o", color="mediumseagreen", label="After Pruning")
plt.xlabel("Original max_depth")
plt.ylabel("Test Accuracy")
plt.title("Day 22: Pruning Maintains (or Improves) Test Accuracy While Shrinking the Tree")
plt.legend()
plt.savefig("day22_accuracy_comparison.png")
plt.show()

print("\nKey takeaway: pruning gives you a SMALLER, more interpretable tree")
print("without sacrificing (and sometimes improving) generalization performance.")