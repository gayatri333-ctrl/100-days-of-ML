import numpy as np


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def log_loss(y_true, p):
    eps = 1e-15
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


class _Node:
    """A node in the tree: either a split (feature, threshold) or a leaf (value)."""
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self):
        return self.value is not None


class XGBTree:
    """
    One XGBoost-style tree. It does not look at y directly. Instead it is given,
    for every sample, the gradient g and hessian h of the loss at the current
    prediction (first and second derivative).

    For a group of samples, let G = sum(g) and H = sum(h).

        Leaf weight:   w = -G / (H + lambda)
        Split gain:    0.5 * [ GL^2/(HL+lambda) + GR^2/(HR+lambda)
                               - (GL+GR)^2/(HL+HR+lambda) ]  -  gamma

    lambda (L2 penalty) shrinks leaf weights toward zero, the same idea as
    Ridge on Day 5. gamma is a fixed cost for every extra leaf, so a split is
    only made if it improves the objective by MORE than gamma. That is
    pruning built into the growing step (compare with Day 22, where we grew
    first and pruned afterwards).

    min_child_weight: a split is rejected if either side has a hessian sum
    below this value (a guard against leaves built from almost no evidence).
    """

    def __init__(self, max_depth=3, reg_lambda=1.0, gamma=0.0, min_child_weight=1.0):
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.root = None
        self.feature_gain = None

    def _leaf_weight(self, G, H):
        return -G / (H + self.reg_lambda)

    def _best_split(self, X, g, h, G, H):
        lam = self.reg_lambda
        best_gain, best_feature, best_threshold = 0.0, None, None

        for f in range(X.shape[1]):
            order = np.argsort(X[:, f])
            xs, gs, hs = X[order, f], g[order], h[order]

            # Running sums give GL/HL for EVERY possible split point at once
            GL = np.cumsum(gs)[:-1]
            HL = np.cumsum(hs)[:-1]
            GR, HR = G - GL, H - HL

            valid = (xs[:-1] != xs[1:]) & (HL >= self.min_child_weight) & (HR >= self.min_child_weight)
            if not valid.any():
                continue

            gain = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)) - self.gamma
            gain = np.where(valid, gain, -np.inf)

            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                best_gain = gain[i]
                best_feature = f
                best_threshold = (xs[i] + xs[i + 1]) / 2  # midpoint between neighbouring values

        return best_feature, best_threshold, best_gain

    def _build(self, X, g, h, depth):
        G, H = g.sum(), h.sum()

        if depth >= self.max_depth or len(g) < 2:
            return _Node(value=self._leaf_weight(G, H))

        feature, threshold, gain = self._best_split(X, g, h, G, H)

        # No split beats the gamma cost -> stop here (this is the pruning effect)
        if feature is None:
            return _Node(value=self._leaf_weight(G, H))

        self.feature_gain[feature] += gain

        mask = X[:, feature] <= threshold
        left = self._build(X[mask], g[mask], h[mask], depth + 1)
        right = self._build(X[~mask], g[~mask], h[~mask], depth + 1)
        return _Node(feature=feature, threshold=threshold, left=left, right=right)

    def fit(self, X, g, h):
        X = np.asarray(X, dtype=float)
        g = np.asarray(g, dtype=float)
        h = np.asarray(h, dtype=float)
        self.feature_gain = np.zeros(X.shape[1])
        self.root = self._build(X, g, h, depth=0)
        return self

    def _predict_one(self, x):
        node = self.root
        while not node.is_leaf():
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x) for x in X])

    def n_leaves(self):
        def count(node):
            return 1 if node.is_leaf() else count(node.left) + count(node.right)
        return count(self.root)


class XGBoostScratch:
    """
    A simplified XGBoost: Gradient Boosting (Days 25-26) built from XGBTree.

    Two objectives:
        "reg:squarederror"  ->  loss 0.5 * (F - y)^2    g = F - y,  h = 1
        "binary:logistic"   ->  log loss on sigmoid(F)  g = p - y,  h = p * (1 - p)

    Each round: compute g and h at the current prediction F, grow one
    XGBTree from them, then F += learning_rate * tree output.

    What is simplified compared with real XGBoost: exact greedy split search
    only (no histogram or approximate methods), no missing-value handling,
    no column or row subsampling, and no L1 penalty.
    """

    def __init__(self, n_estimators=100, learning_rate=0.3, max_depth=3,
                 reg_lambda=1.0, gamma=0.0, min_child_weight=1.0,
                 objective="reg:squarederror"):
        if objective not in ("reg:squarederror", "binary:logistic"):
            raise ValueError("objective must be 'reg:squarederror' or 'binary:logistic'")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.objective = objective
        self.base_score = None
        self.trees = []
        self.train_loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if self.objective == "binary:logistic":
            p0 = np.clip(np.mean(y), 1e-6, 1 - 1e-6)
            self.base_score = np.log(p0 / (1 - p0))
        else:
            self.base_score = np.mean(y)

        F = np.full(len(y), self.base_score)
        self.trees = []
        self.train_loss_history = []

        for _ in range(self.n_estimators):
            if self.objective == "binary:logistic":
                p = sigmoid(F)
                g = p - y
                h = p * (1 - p)
            else:
                g = F - y
                h = np.ones_like(y)

            tree = XGBTree(max_depth=self.max_depth, reg_lambda=self.reg_lambda,
                           gamma=self.gamma, min_child_weight=self.min_child_weight)
            tree.fit(X, g, h)

            F = F + self.learning_rate * tree.predict(X)
            self.trees.append(tree)

            if self.objective == "binary:logistic":
                self.train_loss_history.append(log_loss(y, sigmoid(F)))
            else:
                self.train_loss_history.append(np.mean((y - F) ** 2))

        return self

    def _raw(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(X.shape[0], self.base_score)
        for tree in self.trees:
            F = F + self.learning_rate * tree.predict(X)
        return F

    def staged_raw(self, X):
        """Yields the raw score F after each round (log-odds for classification)."""
        X = np.asarray(X, dtype=float)
        F = np.full(X.shape[0], self.base_score)
        for tree in self.trees:
            F = F + self.learning_rate * tree.predict(X)
            yield F.copy()

    def predict_proba(self, X):
        if self.objective != "binary:logistic":
            raise ValueError("predict_proba is only available for binary:logistic")
        return sigmoid(self._raw(X))

    def predict(self, X):
        if self.objective == "binary:logistic":
            return (self.predict_proba(X) >= 0.5).astype(int)
        return self._raw(X)

    def feature_importances(self):
        """Share of total split gain contributed by each feature."""
        total = np.sum([t.feature_gain for t in self.trees], axis=0)
        s = total.sum()
        return total / s if s > 0 else total

    def avg_leaves_per_tree(self):
        return float(np.mean([t.n_leaves() for t in self.trees]))


if __name__ == "__main__":
    # ---- Regression: noisy sine wave, see how gamma limits tree size ----
    np.random.seed(42)
    X = np.sort(np.random.rand(100, 1) * 10, axis=0)
    y = np.sin(X[:, 0]) + np.random.randn(100) * 0.15

    print("===== Regression: effect of gamma (reg_lambda=1, 50 rounds) =====")
    for gamma in [0.0, 0.5, 2.0]:
        model = XGBoostScratch(n_estimators=50, learning_rate=0.3, max_depth=3,
                               reg_lambda=1.0, gamma=gamma)
        model.fit(X, y)
        print(f"gamma={gamma:<4} -> train MSE: {model.train_loss_history[-1]:.4f}, "
              f"avg leaves per tree: {model.avg_leaves_per_tree():.2f}")

    # ---- Classification: two overlapping blobs ----
    np.random.seed(42)
    class0 = np.random.randn(80, 2) + np.array([-1.5, -1.5])
    class1 = np.random.randn(80, 2) + np.array([1.5, 1.5])
    Xc = np.vstack([class0, class1])
    yc = np.array([0] * 80 + [1] * 80)

    clf = XGBoostScratch(n_estimators=50, learning_rate=0.3, max_depth=3,
                         reg_lambda=1.0, objective="binary:logistic")
    clf.fit(Xc, yc)
    print("\n===== Classification =====")
    print("Training accuracy:", np.mean(clf.predict(Xc) == yc))
    print("Log loss after round 1: ", round(clf.train_loss_history[0], 4))
    print("Log loss after round 50:", round(clf.train_loss_history[-1], 4))