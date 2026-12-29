
import os
import importlib.util
import numpy as np


def _load_day39():
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "day39_text_preprocessing_tfidf",
        "algorithm.py"
    )

    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise SystemExit(
            "Day 39 algorithm.py is missing or empty. "
            "Check day39_text_preprocessing_tfidf."
        )

    spec = importlib.util.spec_from_file_location("day39_algorithm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_representations(train_msgs, test_msgs, preprocessor, min_df=5):
    day39 = _load_day39()

    vec = day39.TfidfVectorizerScratch(
        preprocessor=preprocessor,
        min_df=min_df
    ).fit(train_msgs)

    c_tr = vec.count_matrix(train_msgs)
    c_te = vec.count_matrix(test_msgs)

    def log_counts(c):
        return np.where(
            c > 0,
            1 + np.log(np.where(c > 0, c, 1)),
            0.0
        )

    return {
        "counts": (c_tr, c_te),
        "binary": (
            (c_tr > 0).astype(float),
            (c_te > 0).astype(float)
        ),
        "log counts": (log_counts(c_tr), log_counts(c_te)),
        "tf-idf": (
            vec.transform(train_msgs),
            vec.transform(test_msgs)
        )
    }


def l2_normalize(X):
    lengths = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(lengths == 0, 1.0, lengths)


class CosineCentroidClassifier:

    def fit(self, X, y):
        Xn = l2_normalize(np.asarray(X, dtype=float))
        y = np.asarray(y)

        centroids = np.array([
            Xn[y == c].mean(axis=0) for c in (0, 1)
        ])

        self.centroids_ = l2_normalize(centroids)
        return self

    def decision_function(self, X):
        sims = l2_normalize(
            np.asarray(X, dtype=float)
        ) @ self.centroids_.T

        return sims[:, 1] - sims[:, 0]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


class CosineKNNClassifier:

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.Xn_ = l2_normalize(np.asarray(X, dtype=float))
        self.y_ = np.asarray(y)
        return self

    def decision_function(self, X):
        sims = l2_normalize(
            np.asarray(X, dtype=float)
        ) @ self.Xn_.T

        k = min(self.k, self.Xn_.shape[0])
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]

        near = np.take_along_axis(sims, idx, axis=1)

        return (
            (near * self.y_[idx]).sum(axis=1)
            / (near.sum(axis=1) + 1e-12)
        )

    def predict(self, X):
        return (self.decision_function(X) > 0.5).astype(int)


class LogisticRegressionL2Scratch:

    def __init__(self, l2=1e-3, n_iterations=300):
        self.l2 = l2
        self.n_iterations = n_iterations

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        n, d = X.shape
        Xa = np.hstack([X, np.ones((n, 1))])

        v = np.random.default_rng(0).normal(size=d + 1)

        sigma_sq = 0.0

        for _ in range(30):
            v = Xa.T @ (Xa @ v)
            sigma_sq = np.linalg.norm(v)

            if sigma_sq == 0:
                break

            v /= sigma_sq

        lr = 1.0 / (sigma_sq / (4 * n) + self.l2)

        self.w_ = np.zeros(d)
        self.b_ = 0.0

        for _ in range(self.n_iterations):
            z = X @ self.w_ + self.b_
            p = 1 / (1 + np.exp(-np.clip(z, -500, 500)))

            err = p - y

            self.w_ -= lr * (
                X.T @ err / n + self.l2 * self.w_
            )
            self.b_ -= lr * err.mean()

        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.w_ + self.b_

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def auc_score(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)

    _, inv, counts = np.unique(
        scores,
        return_inverse=True,
        return_counts=True
    )

    ranks = (
        np.cumsum(counts) - (counts - 1) / 2.0
    )[inv]

    n_pos = labels.sum()
    n_neg = len(labels) - n_pos

    if n_pos == 0 or n_neg == 0:
        return float("nan")

    return float(
        (
            ranks[labels == 1].sum()
            - n_pos * (n_pos + 1) / 2
        ) / (n_pos * n_neg)
    )


def f1_positive(labels, pred):
    labels = np.asarray(labels)
    pred = np.asarray(pred)

    tp = np.sum((pred == 1) & (labels == 1))
    fp = np.sum((pred == 1) & (labels == 0))
    fn = np.sum((pred == 0) & (labels == 1))

    denominator = 2 * tp + fp + fn

    return float(2 * tp / denominator) if denominator else 0.0


if __name__ == "__main__":

    docs = [
        "win a free prize now",
        "free entry win cash now",
        "call now to claim your free prize",
        "are we still meeting for lunch",
        "see you at lunch tomorrow",
        "can you call me after the meeting"
    ]

    labels = np.array([1, 1, 1, 0, 0, 0])

    day39 = _load_day39()
    pre = day39.TextPreprocessor()

    reps = build_representations(
        docs,
        ["free cash prize now", "lunch meeting tomorrow"],
        pre,
        min_df=1
    )

    for name, (Xtr, Xte) in reps.items():

        centroid = CosineCentroidClassifier().fit(Xtr, labels)

        knn = CosineKNNClassifier(k=3).fit(Xtr, labels)

        logreg = LogisticRegressionL2Scratch(
            l2=1e-3,
            n_iterations=200
        ).fit(Xtr, labels)

        print(
            f"{name:<11} predictions: "
            f"centroid {centroid.predict(Xte)} | "
            f"knn {knn.predict(Xte)} | "
            f"logistic {logreg.predict(Xte)}"
        )

    print(
        "AUC check:",
        auc_score(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.4, 0.35, 0.8])
        ),
        "(should be 0.75)"
    )
