import numpy as np


def gaussian_pdf(x, mean, var):
    """Height of a bell curve with the given mean and variance at point x."""
    return np.exp(-0.5 * (x - mean) ** 2 / var) / np.sqrt(2 * np.pi * var)


def logsumexp(a, axis=1):
    """log(sum(exp(a))) computed without overflow or underflow."""
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


class GaussianNaiveBayesScratch:
    """
    Gaussian Naive Bayes.

    Bayes' theorem says:
        P(class | x)  is proportional to  P(class) * P(x | class)

    "Naive": we assume the features are independent GIVEN the class, so
        P(x | class) = P(x1 | class) * P(x2 | class) * ... * P(xd | class)

    "Gaussian": each P(xj | class) is a bell curve, with its own mean and
    variance learned separately for every (class, feature) pair.

    Training is just counting and averaging: no iterations, no gradient descent.
        prior_k   = fraction of training rows in class k
        mean_kj   = average of feature j among rows of class k
        var_kj    = variance of feature j among rows of class k

    Prediction works in LOG space. Multiplying dozens of small probabilities
    underflows to 0.0, but adding their logs is perfectly safe:
        log P(class k, x) = log prior_k + sum_j log N(xj; mean_kj, var_kj)
    The predicted class is the one with the largest value.

    var_smoothing adds a tiny amount to every variance so a feature that is
    constant within a class (variance 0) cannot cause a division by zero.
    It is scaled by the largest feature variance, the same convention sklearn uses.
    """

    def __init__(self, var_smoothing=1e-9, priors=None):
        self.var_smoothing = var_smoothing
        self.priors = priors
        self.classes_ = None
        self.class_prior_ = None
        self.theta_ = None   # means, shape (n_classes, n_features)
        self.var_ = None     # variances, shape (n_classes, n_features)
        self.epsilon_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_classes, n_features = len(self.classes_), X.shape[1]

        self.epsilon_ = self.var_smoothing * np.var(X, axis=0).max()

        self.theta_ = np.zeros((n_classes, n_features))
        self.var_ = np.zeros((n_classes, n_features))
        counts = np.zeros(n_classes)

        for k in range(n_classes):
            Xk = X[y_idx == k]
            counts[k] = len(Xk)
            self.theta_[k] = Xk.mean(axis=0)
            self.var_[k] = Xk.var(axis=0) + self.epsilon_

        if self.priors is not None:
            self.class_prior_ = np.asarray(self.priors, dtype=float)
        else:
            self.class_prior_ = counts / counts.sum()
        return self

    def _joint_log_likelihood(self, X):
        """log P(class k) + log P(x | class k), for every row and every class."""
        X = np.asarray(X, dtype=float)
        jll = np.zeros((X.shape[0], len(self.classes_)))
        for k in range(len(self.classes_)):
            log_prior = np.log(self.class_prior_[k])
            log_norm = -0.5 * np.sum(np.log(2 * np.pi * self.var_[k]))
            log_exponent = -0.5 * np.sum((X - self.theta_[k]) ** 2 / self.var_[k], axis=1)
            jll[:, k] = log_prior + log_norm + log_exponent
        return jll

    def predict_log_proba(self, X):
        jll = self._joint_log_likelihood(X)
        return jll - logsumexp(jll, axis=1)[:, None]   # normalize so the probabilities sum to 1

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]


if __name__ == "__main__":
    # ---- Two classes ----
    np.random.seed(42)
    class0 = np.random.randn(100, 2) + np.array([-1.5, -1.5])
    class1 = np.random.randn(100, 2) * 1.5 + np.array([1.5, 1.5])
    X = np.vstack([class0, class1])
    y = np.array([0] * 100 + [1] * 100)

    model = GaussianNaiveBayesScratch()
    model.fit(X, y)

    print("===== Two classes =====")
    print("Training accuracy:", np.mean(model.predict(X) == y))
    print("Class priors:", model.class_prior_)
    print("Learned means (rows = classes):\n", np.round(model.theta_, 2), "  (true centers: -1.5 and 1.5)")
    print("Learned variances (rows = classes):\n", np.round(model.var_, 2), "  (true: about 1.0 and 2.25)")

    # ---- Three classes: the same code handles any number of classes ----
    c0 = np.random.randn(60, 2) + np.array([-3, -3])
    c1 = np.random.randn(60, 2) + np.array([3, -3])
    c2 = np.random.randn(60, 2) + np.array([0, 3])
    X3 = np.vstack([c0, c1, c2])
    y3 = np.array([0] * 60 + [1] * 60 + [2] * 60)

    model3 = GaussianNaiveBayesScratch().fit(X3, y3)
    proba = model3.predict_proba(X3[:3])

    print("\n===== Three classes =====")
    print("Training accuracy:", np.mean(model3.predict(X3) == y3))
    print("Probabilities for the first 3 points:\n", np.round(proba, 3))
    print("Each row sums to:", np.round(proba.sum(axis=1), 6))