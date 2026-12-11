import os
import importlib.util
import numpy as np

# Load Day 21's regression tree by exact file path (avoids the algorithm.py name collision)
day21_path = os.path.join(os.path.dirname(__file__), "..", "day21_decision_tree_regression", "algorithm.py")
spec = importlib.util.spec_from_file_location("day21_algorithm", day21_path)
day21_algorithm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(day21_algorithm)
DecisionTreeRegressorScratch = day21_algorithm.DecisionTreeRegressorScratch


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def log_loss(y_true, p):
    eps = 1e-15
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def _find_leaf(node, x):
    """Walks one sample down the tree and returns the leaf node it lands in."""
    while not node.is_leaf():
        if x[node.feature_index] <= node.threshold:
            node = node.left
        else:
            node = node.right
    return node


class GradientBoostingClassifierScratch:
    """
    Gradient Boosting for BINARY classification (labels 0 / 1), log loss.

    Same recipe as Day 25, but the ensemble works in LOG-ODDS space:

        1. F0 = log(p / (1 - p)) where p is the share of class 1
        2. Each round:
             p        = sigmoid(F)                  (current probabilities)
             residual = y - p                       (negative gradient of log loss;
                                                     compare with Day 8's p - y)
             fit a regression tree to the residuals
             fix each leaf's value with a Newton step:
                 gamma = sum(residual) / sum(p * (1 - p))
             F += learning_rate * tree output
        3. Final probability = sigmoid(F)

    Why the leaf fix? A plain tree leaf stores the MEAN residual. For log loss
    the better step uses the curvature too (the p * (1 - p) term). Real
    implementations (sklearn, XGBoost, LightGBM) all do this.
    """

    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=2):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.initial_log_odds = None
        self.trees = []
        self.train_loss_history = []

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y, dtype=float)

        # Step 1: starting log-odds from the overall class balance
        p0 = np.clip(np.mean(y), 1e-6, 1 - 1e-6)
        self.initial_log_odds = np.log(p0 / (1 - p0))
        F = np.full(len(y), self.initial_log_odds)

        self.trees = []
        self.train_loss_history = []

        for _ in range(self.n_estimators):
            p = sigmoid(F)
            residuals = y - p

            # Fit a shallow regression tree to the residuals
            tree = DecisionTreeRegressorScratch(max_depth=self.max_depth)
            tree.fit(X, residuals)

            # Group samples by the leaf they land in, then replace each leaf's
            # mean-residual value with the Newton step for log loss
            leaf_members = {}
            for i, x in enumerate(X):
                leaf = _find_leaf(tree.root, x)
                leaf_members.setdefault(id(leaf), (leaf, []))[1].append(i)

            for leaf, idx in leaf_members.values():
                idx = np.array(idx)
                numerator = np.sum(residuals[idx])
                denominator = np.sum(p[idx] * (1 - p[idx]))
                leaf.value = numerator / denominator if denominator > 1e-12 else 0.0

            F = F + self.learning_rate * tree.predict(X)

            self.trees.append(tree)
            self.train_loss_history.append(log_loss(y, sigmoid(F)))

        return self

    def _raw_scores(self, X):
        X = np.array(X)
        F = np.full(X.shape[0], self.initial_log_odds)
        for tree in self.trees:
            F = F + self.learning_rate * tree.predict(X)
        return F

    def predict_proba(self, X):
        """Probability of class 1."""
        return sigmoid(self._raw_scores(X))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def staged_predict_proba(self, X):
        """Yields P(class 1) after each boosting round (useful for plotting)."""
        X = np.array(X)
        F = np.full(X.shape[0], self.initial_log_odds)
        for tree in self.trees:
            F = F + self.learning_rate * tree.predict(X)
            yield sigmoid(F)


if __name__ == "__main__":
    # Quick manual test: two overlapping blobs
    np.random.seed(42)
    class0 = np.random.randn(80, 2) + np.array([-1.5, -1.5])
    class1 = np.random.randn(80, 2) + np.array([1.5, 1.5])
    X = np.vstack([class0, class1])
    y = np.array([0] * 80 + [1] * 80)

    model = GradientBoostingClassifierScratch(n_estimators=50, learning_rate=0.1, max_depth=2)
    model.fit(X, y)

    preds = model.predict(X)
    print("Training accuracy:", np.mean(preds == y))
    print("Log loss after round 1: ", round(model.train_loss_history[0], 4))
    print("Log loss after round 10:", round(model.train_loss_history[9], 4))
    print("Log loss after round 50:", round(model.train_loss_history[49], 4))