import numpy as np


def logsumexp(a, axis=1):
    """log(sum(exp(a))) computed without overflow or underflow."""
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


class BernoulliNaiveBayesScratch:
    """
    Bernoulli Naive Bayes for BINARY features (a word is present or absent).

    Each (class, word) pair gets one number:
        theta[k, w] = P(word w appears in a document | class k)
                    = (documents of class k containing w + alpha)
                      / (documents of class k + 2 * alpha)

    The "2 * alpha" is there because every word has TWO outcomes (present or absent),
    each of which receives alpha pseudo-counts.

    The score of a document x (x_w is 1 or 0) for class k is
        log prior_k + sum over EVERY vocabulary word of
                        x_w * log(theta[k, w])  +  (1 - x_w) * log(1 - theta[k, w])

    The second term is what makes this different from Multinomial Naive Bayes (Day 32):
    words that are ABSENT from the document count as evidence too. If a word appears in
    90% of one class's documents and this document lacks it, that is evidence against
    that class. Multinomial NB ignores absent words entirely.

    The sum can be computed with a single matrix product by rewriting it as
        x @ (log theta - log(1 - theta)).T  +  sum_w log(1 - theta)  +  log prior

    binarize: values above this threshold become 1, the rest 0. Raw word counts go in
    directly (a count of 3 becomes 1). Pass binarize=None if X is already 0/1.

    alpha is kept at 1e-10 or above so that log(0) can never happen (sklearn does the same
    unless you explicitly force alpha = 0).
    """

    def __init__(self, alpha=1.0, binarize=0.0):
        self.alpha = alpha
        self.binarize = binarize
        self.classes_ = None
        self.class_count_ = None
        self.feature_count_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None       # log theta        (word present)
        self.neg_feature_log_prob_ = None   # log (1 - theta)  (word absent)

    def _to_binary(self, X):
        X = np.asarray(X, dtype=float)
        if self.binarize is None:
            return X
        return (X > self.binarize).astype(float)

    def fit(self, X, y):
        Xb = self._to_binary(X)
        y = np.asarray(y)

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_classes, n_features = len(self.classes_), Xb.shape[1]

        self.class_count_ = np.bincount(y_idx, minlength=n_classes).astype(float)
        self.feature_count_ = np.zeros((n_classes, n_features))   # documents containing each word
        for k in range(n_classes):
            self.feature_count_[k] = Xb[y_idx == k].sum(axis=0)

        self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())

        a = max(self.alpha, 1e-10)
        present = self.feature_count_ + a
        absent = (self.class_count_[:, None] - self.feature_count_) + a
        total = self.class_count_[:, None] + 2 * a

        self.feature_log_prob_ = np.log(present) - np.log(total)
        self.neg_feature_log_prob_ = np.log(absent) - np.log(total)
        return self

    def _joint_log_likelihood(self, X):
        Xb = self._to_binary(X)
        diff = self.feature_log_prob_ - self.neg_feature_log_prob_
        return Xb @ diff.T + self.neg_feature_log_prob_.sum(axis=1) + self.class_log_prior_

    def predict_log_proba(self, X):
        jll = self._joint_log_likelihood(X)
        return jll - logsumexp(jll, axis=1)[:, None]

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]


if __name__ == "__main__":
    import os
    import importlib.util

    # Reuse Day 32's vectorizer (loaded by exact path, since every day's file is called algorithm.py)
    day32_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                              "day32_multinomial_naive_bayes", "algorithm.py")
    spec = importlib.util.spec_from_file_location("day32_algorithm", day32_path)
    day32 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(day32)
    CountVectorizerScratch = day32.CountVectorizerScratch

    docs = [
        "win the game", "great game and a big win", "the team won the game",   # sports
        "bake the cake", "bake bread and cake", "the cake needs sugar",        # cooking
    ]
    labels = np.array([0, 0, 0, 1, 1, 1])
    names = ["sports", "cooking"]

    vec = CountVectorizerScratch().fit(docs)
    X = vec.transform(docs)
    words = vec.get_feature_names()

    print("First document as COUNTS:       ", {w: int(c) for w, c in zip(words, X[0]) if c > 0})
    print("First document as PRESENT/ABSENT:", {w: int(c > 0) for w, c in zip(words, X[0])})

    model = BernoulliNaiveBayesScratch(alpha=1.0).fit(X, labels)

    print("\nLearned theta = P(word appears in a document | class):")
    for w in ["game", "cake", "the"]:
        j = words.index(w)
        print(f"   {w:<5} sports {np.exp(model.feature_log_prob_[0, j]):.2f} | cooking {np.exp(model.feature_log_prob_[1, j]):.2f}")

    print("\n===== Predictions with alpha = 1 =====")
    for doc in ["the team won", "bake the cake", "sugar game", "xyzzy plugh"]:
        p = model.predict_proba(vec.transform([doc]))[0]
        print(f"{doc!r:<18} -> {names[int(np.argmax(p))]:<8} probabilities {np.round(p, 3)}")
    print("On Day 32, 'xyzzy plugh' came out as exactly [0.5 0.5], because absent words were ignored.")
    print("Here the document is 'every word absent', and that pattern is slightly more typical of one class.")