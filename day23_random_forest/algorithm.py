import sys
import os
import importlib.util
import numpy as np
from collections import Counter

# Load Day 19's Decision Tree (Gini) by exact file path
day19_path = os.path.join(os.path.dirname(__file__), "..", "day19_decision_tree_gini", "algorithm.py")
spec = importlib.util.spec_from_file_location("day19_algorithm", day19_path)
day19_algorithm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(day19_algorithm)
DecisionTreeClassifierScratch = day19_algorithm.DecisionTreeClassifierScratch


def bootstrap_sample(X, y, random_state=None):
    """
    Draws a BOOTSTRAP sample: n_samples points drawn WITH REPLACEMENT
    from the original data. Some points appear multiple times, others
    (about 1/3, on average) don't appear at all.

    This is the "Bagging" (Bootstrap AGGregatING) part of Random Forest
    — training each tree on a slightly different random subset makes the
    trees diverse, which is exactly what we want when we later average
    their votes (diverse errors cancel out; correlated errors don't).
    """
    n_samples = X.shape[0]
    rng = np.random.default_rng(random_state)
    indices = rng.integers(0, n_samples, size=n_samples)
    return X[indices], y[indices]


class RandomForestClassifierScratch:
    """
    Random Forest Classifier = many Decision Trees (Day 19) combined via:

        1. BAGGING: each tree trains on its own bootstrap sample of the
           data (random rows, with replacement)

        2. FEATURE RANDOMNESS: each tree only "sees" a random SUBSET of
           the features (random columns), forcing trees to find different
           patterns instead of all converging on the same few strong
           features

    At prediction time, every tree votes, and the MAJORITY VOTE wins.

    Why does this work better than a single tree? A single deep tree
    overfits to the specific noise in its training data. But if you
    build many trees, each seeing different random rows AND columns,
    their individual overfitting mistakes tend to be uncorrelated —
    so when you average/vote across all of them, the mistakes cancel
    out while the real signal (which every tree can find) reinforces.
    This is the core idea behind "ensemble methods" as a whole.
    """

    def __init__(self, n_trees=10, max_depth=5, max_features="sqrt", random_state=42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []            # list of (tree, feature_indices) pairs
        self.n_features_total = None

    def _get_n_features(self, n_total):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_total)))
        elif self.max_features == "log2":
            return max(1, int(np.log2(n_total)))
        elif isinstance(self.max_features, int):
            return min(self.max_features, n_total)
        else:
            return n_total  # use all features

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        n_samples, n_total_features = X.shape
        self.n_features_total = n_total_features
        n_features_per_tree = self._get_n_features(n_total_features)

        rng = np.random.default_rng(self.random_state)
        self.trees = []

        for i in range(self.n_trees):
            # Each tree gets its own random seed derived from the master seed,
            # so results are reproducible but each tree still differs
            tree_seed = rng.integers(0, 1_000_000)

            # Step 1: bootstrap sample the ROWS
            X_sample, y_sample = bootstrap_sample(X, y, random_state=tree_seed)

            # Step 2: randomly select a SUBSET of COLUMNS (features) for this tree
            feature_rng = np.random.default_rng(tree_seed)
            feature_indices = feature_rng.choice(n_total_features, size=n_features_per_tree, replace=False)

            X_sample_subset = X_sample[:, feature_indices]

            # Step 3: train a normal Day 19 Decision Tree on this bootstrapped,
            # feature-limited data
            tree = DecisionTreeClassifierScratch(max_depth=self.max_depth)
            tree.fit(X_sample_subset, y_sample)

            self.trees.append((tree, feature_indices))

        return self

    def predict(self, X):
        X = np.array(X)
        n_samples = X.shape[0]

        # Collect predictions from every tree, using only ITS OWN feature subset
        all_predictions = np.zeros((self.n_trees, n_samples), dtype=int)
        for i, (tree, feature_indices) in enumerate(self.trees):
            X_subset = X[:, feature_indices]
            all_predictions[i] = tree.predict(X_subset)

        # Majority vote across trees, for each sample
        final_predictions = []
        for sample_idx in range(n_samples):
            votes = all_predictions[:, sample_idx]
            most_common = Counter(votes).most_common(1)[0][0]
            final_predictions.append(most_common)

        return np.array(final_predictions)

    def feature_importances_(self):
        """
        A simple (approximate) feature importance measure: how often each
        feature was even USED across all the trees (since features were
        randomly subset, features that get picked more AND end up being
        useful tend to appear more in the forest overall).
        """
        counts = np.zeros(self.n_features_total)
        for tree, feature_indices in self.trees:
            for idx in feature_indices:
                counts[idx] += 1
        return counts / counts.sum()


if __name__ == "__main__":
    # Quick manual test: 2 blobs
    np.random.seed(42)
    class0 = np.random.randn(80, 2) + np.array([-1.5, -1.5])
    class1 = np.random.randn(80, 2) + np.array([1.5, 1.5])
    X = np.vstack([class0, class1])
    y = np.array([0] * 80 + [1] * 80)

    forest = RandomForestClassifierScratch(n_trees=10, max_depth=5, max_features="sqrt")
    forest.fit(X, y)

    preds = forest.predict(X)
    accuracy = np.mean(preds == y)
    print("Training accuracy (10 trees):", accuracy)
    print("Feature importances:", forest.feature_importances_())