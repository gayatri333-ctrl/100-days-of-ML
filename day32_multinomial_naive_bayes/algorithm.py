import re
import numpy as np

# Same pattern as sklearn's CountVectorizer default: words of 2+ letters/digits
TOKEN_PATTERN = re.compile(r"\b\w\w+\b")


def tokenize(text, lowercase=True):
    if lowercase:
        text = text.lower()
    return TOKEN_PATTERN.findall(text)


def logsumexp(a, axis=1):
    """log(sum(exp(a))) computed without overflow or underflow."""
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


class CountVectorizerScratch:
    """
    Turns documents into a bag-of-words count matrix.

        "the cat sat on the mat"  ->  one row, one column per vocabulary word,
                                      each cell = how many times that word appears

    The vocabulary is learned from the training documents only. Words that show up
    later but were never seen in training are simply ignored. This is the minimal
    version: Day 39 builds the fuller text pipeline (stop words, TF-IDF, and more).
    """

    def __init__(self, lowercase=True, min_df=1):
        self.lowercase = lowercase
        self.min_df = min_df          # ignore words that appear in fewer than this many documents
        self.vocabulary_ = None

    def fit(self, docs):
        doc_freq = {}
        for doc in docs:
            for token in set(tokenize(doc, self.lowercase)):
                doc_freq[token] = doc_freq.get(token, 0) + 1
        words = sorted(w for w, df in doc_freq.items() if df >= self.min_df)
        self.vocabulary_ = {w: i for i, w in enumerate(words)}
        return self

    def get_feature_names(self):
        return sorted(self.vocabulary_, key=self.vocabulary_.get)

    def transform(self, docs):
        X = np.zeros((len(docs), len(self.vocabulary_)))
        for i, doc in enumerate(docs):
            for token in tokenize(doc, self.lowercase):
                j = self.vocabulary_.get(token)
                if j is not None:
                    X[i, j] += 1
        return X

    def fit_transform(self, docs):
        return self.fit(docs).transform(docs)


class MultinomialNaiveBayesScratch:
    """
    Multinomial Naive Bayes for count data (word counts).

    Training = counting:
        class_log_prior_[k]     = log(fraction of training documents in class k)
        feature_log_prob_[k, w] = log P(word w | class k)
                                = log( (count of w in class k + alpha)
                                       / (total words in class k + alpha * vocabulary_size) )

    alpha is the smoothing pseudo-count added to EVERY word in EVERY class.
        alpha = 1   -> Laplace smoothing (the usual default)
        alpha = 0   -> no smoothing: a word never seen in a class makes P = 0, log P = -infinity,
                       and that single word rules the class out for any document containing it

    Prediction scores every class with
        score_k = class_log_prior_[k] + sum_w count_w * feature_log_prob_[k, w]
    which is just a matrix product, and picks the largest score. Words with count 0
    contribute nothing, so words absent from a document are ignored (unlike Bernoulli
    Naive Bayes on Day 33, which also uses the absence of a word as evidence).

    X can also hold TF-IDF weights instead of raw counts; the formulas still apply.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes_ = None
        self.class_count_ = None
        self.feature_count_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if np.any(X < 0):
            raise ValueError("MultinomialNaiveBayesScratch needs non-negative counts")

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_classes, n_features = len(self.classes_), X.shape[1]

        self.class_count_ = np.bincount(y_idx, minlength=n_classes).astype(float)
        self.feature_count_ = np.zeros((n_classes, n_features))
        for k in range(n_classes):
            self.feature_count_[k] = X[y_idx == k].sum(axis=0)

        self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())

        smoothed = self.feature_count_ + self.alpha
        totals = smoothed.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore"):   # log(0) = -inf is expected when alpha = 0
            self.feature_log_prob_ = np.log(smoothed) - np.log(totals)
        return self

    def _joint_log_likelihood(self, X):
        X = np.asarray(X, dtype=float)
        neg_inf = np.isneginf(self.feature_log_prob_)          # (classes, words)
        safe = np.where(neg_inf, 0.0, self.feature_log_prob_)  # avoid 0 * -inf = nan in the matrix product
        jll = X @ safe.T + self.class_log_prior_
        # A class is impossible if the document contains any word that class never saw (only when alpha = 0)
        impossible = ((X > 0).astype(float) @ neg_inf.T.astype(float)) > 0
        jll[impossible] = -np.inf
        return jll

    def predict_log_proba(self, X):
        jll = self._joint_log_likelihood(X)
        with np.errstate(invalid="ignore"):   # a document that rules out EVERY class gives nan
            return jll - logsumexp(jll, axis=1)[:, None]

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]


if __name__ == "__main__":
    docs = [
        "win the game", "great game and a big win", "the team won the game",   # sports
        "bake the cake", "bake bread and cake", "the cake needs sugar",        # cooking
    ]
    labels = np.array([0, 0, 0, 1, 1, 1])
    names = ["sports", "cooking"]

    vec = CountVectorizerScratch().fit(docs)
    X = vec.transform(docs)
    print("Vocabulary:", vec.get_feature_names())
    print("Count matrix shape:", X.shape)
    print("First document as counts:", {w: int(c) for w, c in zip(vec.get_feature_names(), X[0]) if c > 0})

    model = MultinomialNaiveBayesScratch(alpha=1.0).fit(X, labels)
    print("\n===== Predictions with alpha = 1 =====")
    for doc in ["the team won", "bake the cake", "sugar game", "xyzzy plugh"]:
        p = model.predict_proba(vec.transform([doc]))[0]
        print(f"{doc!r:<18} -> {names[int(np.argmax(p))]:<8} probabilities {np.round(p, 3)}")
    print("('xyzzy plugh' has no known words, so the model falls back to the class priors.)")

    print("\n===== Without smoothing (alpha = 0) =====")
    raw = MultinomialNaiveBayesScratch(alpha=0.0).fit(X, labels)
    scores = raw._joint_log_likelihood(vec.transform(["win the cake"]))[0]
    print("Scores for 'win the cake' (sports, cooking):", scores)
    print("'win' was only seen in sports and 'cake' only in cooking, so with alpha=0 BOTH classes are ruled out.")