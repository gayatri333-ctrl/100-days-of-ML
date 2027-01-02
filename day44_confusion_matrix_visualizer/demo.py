import os
import sys
import importlib.util
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix as sk_confusion_matrix, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, ".."))
from utils.plotting import (confusion_matrix_counts, plot_confusion_matrix, classification_report,
                            per_class_scores, top_confusions, plot_decision_boundary)


def load_attr(folder, name):
    path = os.path.join(HERE, "..", folder, "algorithm.py")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise SystemExit(f"{folder}\\algorithm.py is missing or empty. Finish that day first.")
    spec = importlib.util.spec_from_file_location(folder, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


GaussianNaiveBayesScratch = load_attr("day31_gaussian_naive_bayes", "GaussianNaiveBayesScratch")
KNNClassifierScratch = load_attr("day16_knn_classification", "KNNClassifierScratch")

# =====================================================================
# Data: four overlapping clusters of very different sizes (so the confusion matrix has something to say)
# =====================================================================
rng = np.random.default_rng(7)
names = ["A (big)", "B", "C", "D (rare)"]
weights = [0.45, 0.30, 0.17, 0.08]
means = np.array([[0.0, 0.0], [3.5, 0.0], [0.0, 3.5], [3.0, 3.0]])
covs = np.array([[[1.0, 0.5], [0.5, 1.0]], [[1.5, -0.8], [-0.8, 1.0]], [[0.8, 0.0], [0.0, 1.5]], [[0.8, 0.5], [0.5, 0.8]]])
n = 1200
labels = rng.choice(4, size=n, p=weights)
X = np.zeros((n, 2))
for k in range(4):
    idx = labels == k
    X[idx] = rng.multivariate_normal(means[k], covs[k], size=idx.sum())

order = rng.permutation(n)
cut = int(0.7 * n)
X_train, y_train, X_test, y_test = X[order[:cut]], labels[order[:cut]], X[order[cut:]], labels[order[cut:]]
print(f"{len(y_train)} training and {len(y_test)} test points; test class sizes: {dict(zip(names, np.bincount(y_test)))}")

models = {
    "Gaussian Naive Bayes (Day 31)": GaussianNaiveBayesScratch().fit(X_train, y_train),
    "KNN, k=5 (Day 16)": KNNClassifierScratch(k=5).fit(X_train, y_train),
}
preds = {name: np.asarray(m.predict(X_test)).astype(int) for name, m in models.items()}
cms = {name: confusion_matrix_counts(y_test, p, n_classes=4) for name, p in preds.items()}

# =====================================================================
# 1. Is the visualizer's arithmetic right? Compare with sklearn
# =====================================================================
print("\n===== Check against sklearn =====")
for name, p in preds.items():
    prec, rec, f1, sup = per_class_scores(cms[name])
    sk_prec, sk_rec, sk_f1, sk_sup = precision_recall_fscore_support(y_test, p, zero_division=0)
    same = (np.array_equal(cms[name], sk_confusion_matrix(y_test, p)) and np.allclose(prec, sk_prec)
            and np.allclose(rec, sk_rec) and np.allclose(f1, sk_f1) and np.array_equal(sup, sk_sup))
    print(f"{name:<32} confusion matrix and per-class precision / recall / F1 / support all match sklearn: {same}")

# =====================================================================
# 2. Reports and the most common mistakes
# =====================================================================
for name, p in preds.items():
    print(f"\n===== {name} =====")
    print(classification_report(y_test, p, names))
    print("Most common mistakes:")
    for t, pr, c, share in top_confusions(cms[name], names, k=3):
        print(f"    true {t} predicted as {pr}: {c} times ({share:.0%} of all {t})")

acc = {name: np.mean(p == y_test) for name, p in preds.items()}
print("\nAccuracy: " + " | ".join(f"{n_}: {a:.3f}" for n_, a in acc.items()))
print("Accuracy alone hides which classes suffer. The rare class D is the one to look at: compare its recall (rows of the")
print("normalized matrix) between the two models.")

# =====================================================================
# PLOTS
# =====================================================================
fig, axes = plt.subplots(2, 3, figsize=(19, 11))
for row, (name, cm) in enumerate(cms.items()):
    plot_confusion_matrix(cm=cm, class_names=names, ax=axes[row, 0], title=f"{name}\ncounts", colorbar=False)
    plot_confusion_matrix(cm=cm, class_names=names, normalize="true", ax=axes[row, 1], title="normalized by TRUE class (diagonal = recall)", colorbar=False)
    plot_confusion_matrix(cm=cm, class_names=names, normalize="pred", ax=axes[row, 2], title="normalized by PREDICTED class (diagonal = precision)", colorbar=False)
plt.suptitle("Day 44: Three Views of the Same Confusion Matrix (red outline = most common mistake)")
plt.tight_layout()
plt.savefig("day44_confusion_matrices.png")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (name, m) in zip(axes, models.items()):
    plot_decision_boundary(m, X_test, y_test, ax=ax, title=f"{name}\nx = a test point it got wrong", mark_errors=True)
plt.suptitle("Day 44: Where the Mistakes Live")
plt.tight_layout()
plt.savefig("day44_decision_regions.png")
plt.show()