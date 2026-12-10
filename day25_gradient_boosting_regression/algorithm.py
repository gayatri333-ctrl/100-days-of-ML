import os
import importlib.util
import numpy as np

# Load Day 21's regression tree by exact file path (avoids the algorithm.py name collision)
day21_path = os.path.join(os.path.dirname(__file__), "..", "day21_decision_tree_regression", "algorithm.py")
spec = importlib.util.spec_from_file_location("day21_algorithm", day21_path)
day21_algorithm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(day21_algorithm)
DecisionTreeRegressorScratch = day21_algorithm.DecisionTreeRegressorScratch


class GradientBoostingRegressorScratch:
    """
    Gradient Boosting for regression (squared-error loss).

    AdaBoost (Day 24) boosted by re-weighting samples. Gradient Boosting
    boosts by fitting each new tree to the RESIDUALS of the ensemble so far:

        1. Start with a constant prediction: the mean of y
        2. Compute residuals:  r = y - current_prediction
        3. Fit a small regression tree to predict those residuals
        4. Update:  current_prediction += learning_rate * tree.predict(X)
        5. Repeat for n_estimators rounds

    Why "gradient"? For squared-error loss, L = 1/2 (y - F)^2, the negative
    gradient with respect to the prediction F is exactly (y - F), the
    residual. So fitting trees to residuals is gradient descent, but in
    FUNCTION space instead of weight space (compare with Day 2).

    learning_rate (shrinkage) scales each tree's contribution. Smaller
    values need more trees but usually generalize better.
    """

    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=2):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.initial_prediction = None
        self.trees = []
        self.train_loss_history = []

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y, dtype=float)

        # Step 1: constant starting prediction (the mean minimizes squared error)
        self.initial_prediction = np.mean(y)
        current_prediction = np.full(len(y), self.initial_prediction)

        self.trees = []
        self.train_loss_history = []

        for _ in range(self.n_estimators):
            # Step 2: residuals = negative gradient of squared-error loss
            residuals = y - current_prediction

            # Step 3: fit a shallow tree to the residuals
            tree = DecisionTreeRegressorScratch(max_depth=self.max_depth)
            tree.fit(X, residuals)

            # Step 4: take a small step in the direction the tree suggests
            current_prediction = current_prediction + self.learning_rate * tree.predict(X)

            self.trees.append(tree)
            self.train_loss_history.append(np.mean((y - current_prediction) ** 2))

        return self

    def predict(self, X):
        X = np.array(X)
        prediction = np.full(X.shape[0], self.initial_prediction)
        for tree in self.trees:
            prediction = prediction + self.learning_rate * tree.predict(X)
        return prediction

    def staged_predict(self, X):
        """Yields the prediction after each boosting round (useful for plotting)."""
        X = np.array(X)
        prediction = np.full(X.shape[0], self.initial_prediction)
        for tree in self.trees:
            prediction = prediction + self.learning_rate * tree.predict(X)
            yield prediction.copy()


if __name__ == "__main__":
    # Quick manual test: noisy sine wave (same style of data as Days 17 and 21)
    np.random.seed(42)
    X = np.sort(np.random.rand(100, 1) * 10, axis=0)
    y = np.sin(X[:, 0]) + np.random.randn(100) * 0.15

    model = GradientBoostingRegressorScratch(n_estimators=50, learning_rate=0.1, max_depth=2)
    model.fit(X, y)

    preds = model.predict(X)
    print("Training MSE after 50 rounds:", np.mean((y - preds) ** 2))
    print("Training MSE after round 1:  ", model.train_loss_history[0])
    print("Training MSE after round 10: ", model.train_loss_history[9])
    print("Training MSE after round 50: ", model.train_loss_history[49])