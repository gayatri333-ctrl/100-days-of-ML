import numpy as np


class _Node:
    """A split node (feature is set) or a leaf (feature is None, value is a class index)."""
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class GiniTreeWithImportance:
    """
    A Gini decision tree (Day 19) that also keeps score of which features did
    the work. Every time a split is made we record how much weighted impurity
    it removed and credit that amount to the split's feature:

        decrease = n_node * gini(node) - (n_left * gini(left) + n_right * gini(right))

    Adding these up per feature and normalizing so they sum to 1 gives the
    impurity-based importance (MDI, "mean decrease in impurity").

    max_features lets each split look at only a random subset of the columns,
    which is how a real Random Forest decorrelates its trees (Day 23 picked
    the subset once per tree; here it is redrawn at every split).
    """

    def __init__(self, max_depth=5, min_samples_split=2, max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.root = None
        self.classes_ = None
        self.feature_importances_ = None

    def _n_split_features(self, n_features):
        if self.max_features is None:
            return n_features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        return min(int(self.max_features), n_features)

    def _best_split(self, X, Yoh, counts):
        """
        Finds the (feature, threshold) with the lowest weighted child impurity.
        Cumulative class counts let us score EVERY threshold of a feature in one
        pass instead of re-counting for each one.
        """
        n, n_features = X.shape
        k = self._n_split_features(n_features)
        candidate_features = self._rng.choice(n_features, size=k, replace=False)

        best_child, best_feature, best_threshold = np.inf, None, None
        n_left = np.arange(1, n)
        n_right = n - n_left

        for f in candidate_features:
            order = np.argsort(X[:, f])
            xs = X[order, f]
            left_counts = np.cumsum(Yoh[order], axis=0)[:-1]
            right_counts = counts - left_counts

            gini_left = 1 - np.sum((left_counts / n_left[:, None]) ** 2, axis=1)
            gini_right = 1 - np.sum((right_counts / n_right[:, None]) ** 2, axis=1)
            child = n_left * gini_left + n_right * gini_right

            child = np.where(xs[:-1] != xs[1:], child, np.inf)  # only split between different values
            i = int(np.argmin(child))

            if child[i] < best_child:
                best_child = child[i]
                best_feature = f
                best_threshold = (xs[i] + xs[i + 1]) / 2

        return best_feature, best_threshold, best_child

    def _build(self, X, Yoh, depth):
        n = X.shape[0]
        counts = Yoh.sum(axis=0)
        gini_node = 1 - np.sum((counts / n) ** 2)
        majority = int(np.argmax(counts))

        if depth >= self.max_depth or n < self.min_samples_split or gini_node == 0:
            return _Node(value=majority)

        feature, threshold, child_impurity = self._best_split(X, Yoh, counts)
        if feature is None or not np.isfinite(child_impurity):
            return _Node(value=majority)

        decrease = n * gini_node - child_impurity
        if decrease <= 1e-12:
            return _Node(value=majority)

        self._raw_importance[feature] += decrease

        mask = X[:, feature] <= threshold
        left = self._build(X[mask], Yoh[mask], depth + 1)
        right = self._build(X[~mask], Yoh[~mask], depth + 1)
        return _Node(feature=feature, threshold=threshold, left=left, right=right)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        Yoh = np.eye(len(self.classes_))[y_idx]

        self._rng = np.random.default_rng(self.random_state)
        self._raw_importance = np.zeros(X.shape[1])
        self.root = self._build(X, Yoh, depth=0)

        total = self._raw_importance.sum()
        self.feature_importances_ = self._raw_importance / total if total > 0 else self._raw_importance
        return self

    def _predict_one(self, x):
        node = self.root
        while node.feature is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return self.classes_[node.value]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x) for x in X])


class RandomForestImportanceScratch:
    """
    Random Forest (bootstrap rows + random feature subset at every split) whose
    feature_importances_ is the AVERAGE of its trees' MDI importances.
    Averaging many trees makes the numbers far steadier than any single tree's.
    """

    def __init__(self, n_trees=50, max_depth=6, max_features="sqrt", random_state=42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        self.classes_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = X.shape[0]
        self.classes_ = np.unique(y)

        rng = np.random.default_rng(self.random_state)
        self.trees = []

        for _ in range(self.n_trees):
            idx = rng.integers(0, n, size=n)  # bootstrap sample of rows
            tree = GiniTreeWithImportance(max_depth=self.max_depth,
                                          max_features=self.max_features,
                                          random_state=int(rng.integers(0, 1_000_000)))
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)

        mean_importance = np.mean([t.feature_importances_ for t in self.trees], axis=0)
        total = mean_importance.sum()
        self.feature_importances_ = mean_importance / total if total > 0 else mean_importance
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        all_preds = np.array([t.predict(X) for t in self.trees])  # (n_trees, n_samples)
        votes = np.array([(all_preds == c).sum(axis=0) for c in self.classes_])  # (n_classes, n_samples)
        return self.classes_[np.argmax(votes, axis=0)]


def permutation_importance(model, X, y, metric_fn, n_repeats=10, random_state=0, higher_is_better=True):
    """
    Permutation importance: how much does the model's score drop when one
    feature's column is shuffled?

        importance_j = baseline_score - score_with_column_j_shuffled

    Shuffling breaks the link between that feature and the target while keeping
    its overall distribution the same. If the model leaned on the feature, the
    score falls; if it ignored it, nothing changes.

    Works with ANY model that has predict(X), so it also works for your KNN,
    AdaBoost, or regression models. Run it on HELD-OUT data so it reflects what
    the model learned that generalizes, not what it memorized.

    metric_fn(y_true, y_pred). Set higher_is_better=False for error metrics
    like MSE. Returns (mean_importance, std_importance), one value per feature.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)

    baseline = metric_fn(y, model.predict(X))
    n_features = X.shape[1]
    means = np.zeros(n_features)
    stds = np.zeros(n_features)

    for j in range(n_features):
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            score = metric_fn(y, model.predict(X_perm))
            drops.append(baseline - score if higher_is_better else score - baseline)
        means[j] = np.mean(drops)
        stds[j] = np.std(drops)

    return means, stds


if __name__ == "__main__":
    # Data where we KNOW the truth: x0 matters a lot, x1 a little, x2 is pure noise
    np.random.seed(42)
    n = 600
    X = np.random.randn(n, 3)
    y = (2.0 * X[:, 0] + 0.5 * X[:, 1] + np.random.randn(n) * 0.5 > 0).astype(int)

    split = int(n * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    forest = RandomForestImportanceScratch(n_trees=50, max_depth=6, max_features=2)
    forest.fit(X_train, y_train)

    test_acc = np.mean(forest.predict(X_test) == y_test)
    print("Test accuracy:", round(test_acc, 4))
    print("\nTrue structure: x0 strong, x1 weak, x2 pure noise")
    print("MDI importances (x0, x1, x2):        ", np.round(forest.feature_importances_, 3))

    perm_mean, perm_std = permutation_importance(
        forest, X_test, y_test, lambda a, b: np.mean(a == b), n_repeats=10)
    print("Permutation importance (x0, x1, x2): ", np.round(perm_mean, 3))