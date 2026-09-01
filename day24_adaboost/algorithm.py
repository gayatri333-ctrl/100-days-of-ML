import numpy as np


class DecisionStump:
    """
    A "decision stump" — a Decision Tree with max_depth=1. Just ONE
    split on ONE feature. Deliberately weak on its own (barely better
    than random guessing) — that's the whole point in AdaBoost: combine
    many WEAK learners into one STRONG ensemble.

    Predicts +1 or -1 (not 0/1) based on whether a feature is above or
    below a threshold, with a "polarity" that can flip which side means
    which class.
    """

    def __init__(self):
        self.feature_index = None
        self.threshold = None
        self.polarity = 1     # 1 or -1, flips which side predicts +1
        self.alpha = None     # this stump's "vote weight" in the final ensemble

    def predict(self, X):
        X = np.array(X)
        n_samples = X.shape[0]
        feature_values = X[:, self.feature_index]

        predictions = np.ones(n_samples)
        if self.polarity == 1:
            predictions[feature_values < self.threshold] = -1
        else:
            predictions[feature_values >= self.threshold] = -1

        return predictions


class AdaBoostScratch:
    """
    AdaBoost (Adaptive Boosting) — builds weak learners SEQUENTIALLY,
    where each new learner focuses on the mistakes of all previous ones.

    Algorithm:
        1. Start with EQUAL weight on every training sample
        2. Train a weak learner (decision stump) on the WEIGHTED data
        3. Compute the learner's error rate (weighted by sample weights)
        4. Give this learner an "alpha" (vote strength) based on how
           good it was: alpha = 0.5 * ln((1 - error) / error)
           -> better learners get bigger votes
        5. INCREASE the weight of samples this learner got WRONG (so the
           next learner is forced to pay more attention to them), and
           decrease weight on samples it got right
        6. Repeat for n_estimators rounds

    Final prediction: weighted vote across all stumps, using each
    stump's alpha as its voting power.

    Labels must be -1 / +1 (not 0/1) for the math to work cleanly —
    we convert internally and convert back.
    """

    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.stumps = []

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        # Convert labels from {0, 1} to {-1, +1} if needed
        y_signed = np.where(y <= 0, -1, 1)

        n_samples, n_features = X.shape

        # Step 1: initialize equal weights on all samples
        sample_weights = np.full(n_samples, 1 / n_samples)

        self.stumps = []

        for _ in range(self.n_estimators):
            stump = DecisionStump()
            min_error = float("inf")

            # Try every feature and every possible threshold, find the
            # stump that minimizes WEIGHTED classification error
            for feature_index in range(n_features):
                feature_values = X[:, feature_index]
                thresholds = np.unique(feature_values)

                for threshold in thresholds:
                    for polarity in [1, -1]:
                        predictions = np.ones(n_samples)
                        if polarity == 1:
                            predictions[feature_values < threshold] = -1
                        else:
                            predictions[feature_values >= threshold] = -1

                        # Weighted error: sum of weights of MISCLASSIFIED samples
                        misclassified = (predictions != y_signed)
                        weighted_error = np.sum(sample_weights[misclassified])

                        if weighted_error < min_error:
                            min_error = weighted_error
                            stump.feature_index = feature_index
                            stump.threshold = threshold
                            stump.polarity = polarity

            # Avoid division by zero / log(0) issues for perfect or terrible stumps
            eps = 1e-10
            min_error = np.clip(min_error, eps, 1 - eps)

            # Step 4: compute this stump's vote strength (alpha)
            # Better stumps (low error) get a LARGER alpha
            stump.alpha = 0.5 * np.log((1 - min_error) / min_error)

            # Step 5: update sample weights
            predictions = stump.predict(X)
            sample_weights *= np.exp(-stump.alpha * y_signed * predictions)
            sample_weights /= np.sum(sample_weights)  # renormalize to sum to 1

            self.stumps.append(stump)

        return self

    def predict(self, X):
        X = np.array(X)
        n_samples = X.shape[0]

        # Weighted vote: sum up (alpha * prediction) across all stumps
        stump_predictions = np.array([stump.alpha * stump.predict(X) for stump in self.stumps])
        weighted_sum = np.sum(stump_predictions, axis=0)

        # Final prediction is the SIGN of the weighted sum, converted back to {0, 1}
        final_signed = np.sign(weighted_sum)
        return np.where(final_signed <= 0, 0, 1)


if __name__ == "__main__":
    # Quick manual test: 2 blobs with some overlap
    np.random.seed(42)
    class0 = np.random.randn(80, 2) + np.array([-1.5, -1.5])
    class1 = np.random.randn(80, 2) + np.array([1.5, 1.5])
    X = np.vstack([class0, class1])
    y = np.array([0] * 80 + [1] * 80)

    model = AdaBoostScratch(n_estimators=20)
    model.fit(X, y)

    preds = model.predict(X)
    accuracy = np.mean(preds == y)
    print("Training accuracy (20 stumps):", accuracy)
    print("Number of stumps:", len(model.stumps))
    print("Alpha values (vote strength per stump):", np.round([s.alpha for s in model.stumps], 3))