import sys
import os
import importlib.util
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance as sk_permutation_importance

from algorithm import RandomForestImportanceScratch, permutation_importance

# allow importing utils/ from parent folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import accuracy
from utils.preprocessing import train_test_split

# Load Day 16's KNN by exact file path (avoids the algorithm.py name collision)
day16_path = os.path.join(os.path.dirname(__file__), "..", "day16_knn_classification", "algorithm.py")
spec = importlib.util.spec_from_file_location("day16_algorithm", day16_path)
day16_algorithm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(day16_algorithm)
KNNClassifierScratch = day16_algorithm.KNNClassifierScratch


# =====================================================================
# 1. Data where we know the truth
# =====================================================================
np.random.seed(42)
n = 800
strong = np.random.randn(n)
medium = np.random.randn(n)
weak = np.random.randn(n)
copy_of_strong = strong + np.random.randn(n) * 0.1   # carries no NEW information
noise_continuous = np.random.randn(n)                 # useless, but many possible split points
noise_binary = (np.random.rand(n) > 0.5).astype(float)  # useless, only one possible split point

X = np.column_stack([strong, medium, weak, copy_of_strong, noise_continuous, noise_binary])
y = (2.0 * strong + 1.0 * medium + 0.4 * weak + np.random.randn(n) * 0.5 > 0).astype(int)

feature_names = ["strong", "medium", "weak", "copy_of_strong", "noise_cont", "noise_binary"]
truth = ["2.0", "1.0", "0.4", "0 (copy)", "0 (noise)", "0 (noise)"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"Train: {len(X_train)}, Test: {len(X_test)} (this demo takes roughly half a minute to a minute)")

# =====================================================================
# 2. Fit my forest and sklearn's forest
# =====================================================================
my_forest = RandomForestImportanceScratch(n_trees=60, max_depth=8, max_features="sqrt", random_state=42)
my_forest.fit(X_train, y_train)

sk_forest = RandomForestClassifier(n_estimators=60, max_depth=8, max_features="sqrt", random_state=42)
sk_forest.fit(X_train, y_train)

print("\n===== Test Accuracy =====")
print(f"My forest      -> {accuracy(y_test, my_forest.predict(X_test)):.4f}")
print(f"Sklearn forest -> {accuracy(y_test, sk_forest.predict(X_test)):.4f}")

# =====================================================================
# 3. Importance table: MDI vs permutation
# =====================================================================
mdi_mine = my_forest.feature_importances_
mdi_sk = sk_forest.feature_importances_

perm_mine, perm_mine_std = permutation_importance(my_forest, X_test, y_test, accuracy, n_repeats=5)
perm_sk_myfn, _ = permutation_importance(sk_forest, X_test, y_test, accuracy, n_repeats=5)
perm_sk_skfn = sk_permutation_importance(sk_forest, X_test, y_test, n_repeats=5, random_state=0).importances_mean

print("\n===== Feature Importance (MDI = from training data, Perm = accuracy lost on test data) =====")
print(f"{'feature':<16}{'truth':<11}{'MDI mine':<10}{'MDI sk':<9}{'Perm mine':<11}{'Perm sk (my fn)':<17}{'Perm sk (sk fn)':<15}")
for i, name in enumerate(feature_names):
    print(f"{name:<16}{truth[i]:<11}{mdi_mine[i]:<10.3f}{mdi_sk[i]:<9.3f}{perm_mine[i]:<11.3f}"
          f"{perm_sk_myfn[i]:<17.3f}{perm_sk_skfn[i]:<15.3f}")
print("('Perm sk (my fn)' vs 'Perm sk (sk fn)' is the SAME sklearn model scored by my function and by sklearn's,")
print(" so close agreement there checks that permutation_importance is implemented correctly.)")

# =====================================================================
# 4. What a correlated copy does to the numbers
# =====================================================================
X_train_nc = np.delete(X_train, 3, axis=1)
X_test_nc = np.delete(X_test, 3, axis=1)
forest_nc = RandomForestImportanceScratch(n_trees=60, max_depth=8, max_features="sqrt", random_state=42)
forest_nc.fit(X_train_nc, y_train)
perm_nc, _ = permutation_importance(forest_nc, X_test_nc, y_test, accuracy, n_repeats=3)

print("\n===== Effect of a Correlated Copy =====")
print(f"'strong' MDI:         with copy present = {mdi_mine[0]:.3f} | without the copy = {forest_nc.feature_importances_[0]:.3f}")
print(f"'strong' permutation: with copy present = {perm_mine[0]:.3f} | without the copy = {perm_nc[0]:.3f}")
print(f"'copy_of_strong' (carries no new information): MDI = {mdi_mine[3]:.3f}, permutation = {perm_mine[3]:.3f}")
print("MDI splits the credit between the two. Permutation understates both, because shuffling one")
print("column leaves its twin intact for the model to lean on.")

# =====================================================================
# 5. Why permutation importance should use held-out data
# =====================================================================
perm_train, _ = permutation_importance(my_forest, X_train, y_train, accuracy, n_repeats=3)

print("\n===== Permutation Importance: Train vs Test =====")
print(f"{'feature':<16}{'on TRAIN':<10}{'on TEST':<10}")
for i, name in enumerate(feature_names):
    print(f"{name:<16}{perm_train[i]:<10.3f}{perm_mine[i]:<10.3f}")
print("Noise features can look useful on training data, because the forest partly memorized it.")

# =====================================================================
# 6. Permutation importance is model-agnostic: try it on Day 16's KNN
# =====================================================================
knn = KNNClassifierScratch(k=5)
knn.fit(X_train, y_train)
X_sub, y_sub = X_test[:100], y_test[:100]   # smaller set keeps the slow from-scratch KNN quick
perm_knn, _ = permutation_importance(knn, X_sub, y_sub, accuracy, n_repeats=3)

print("\n===== Permutation Importance on Day 16's KNN (no tree, no built-in importances) =====")
print(f"KNN accuracy on these {len(y_sub)} test points: {accuracy(y_sub, knn.predict(X_sub)):.4f}")
for i, name in enumerate(feature_names):
    print(f"{name:<16}{perm_knn[i]:.3f}")
print("KNN has no feature_importances_ at all, but permutation importance still works.")

# =====================================================================
# PLOTS
# =====================================================================
x_pos = np.arange(len(feature_names))
width = 0.38

# ---- Plot 1: MDI vs permutation ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(x_pos - width / 2, mdi_mine, width, label="My forest", color="steelblue")
axes[0].bar(x_pos + width / 2, mdi_sk, width, label="Sklearn forest", color="lightcoral")
axes[0].set_title("Impurity-based (MDI, computed on training data)")
axes[0].set_ylabel("Importance (sums to 1)")

axes[1].bar(x_pos, perm_mine, width=0.6, yerr=perm_mine_std, capsize=4, color="seagreen")
axes[1].set_title("Permutation importance (held-out test data)")
axes[1].set_ylabel("Accuracy lost when feature is shuffled")

for ax in axes:
    ax.set_xticks(x_pos)
    ax.set_xticklabels(feature_names, rotation=30, ha="right")
axes[0].legend()

plt.suptitle("Day 28: Two Ways to Ask 'Which Features Matter?'")
plt.tight_layout()
plt.savefig("day28_mdi_vs_permutation.png")
plt.show()

# ---- Plot 2: permutation on train vs test ----
plt.figure(figsize=(9, 5))
plt.bar(x_pos - width / 2, perm_train, width, label="Measured on TRAIN data", color="salmon")
plt.bar(x_pos + width / 2, perm_mine, width, label="Measured on TEST data", color="seagreen")
plt.xticks(x_pos, feature_names, rotation=30, ha="right")
plt.ylabel("Accuracy lost when feature is shuffled")
plt.title("Day 28: Permutation Importance - Train vs Held-Out Data")
plt.legend()
plt.tight_layout()
plt.savefig("day28_permutation_train_vs_test.png")
plt.show()