import numpy as np


class OrdinalEncoder:
    """
    Maps each category to an integer: "blue" -> 0, "green" -> 1, "red" -> 2.

    Use it when the categories have a REAL order (small < medium < large) and
    pass that order in via `categories`. For unordered categories (cities,
    colors) the integers invent an order that does not exist, and a linear
    model will treat category 7 as "between" categories 6 and 8.

    Categories not seen during fit are encoded as `unknown_value` (-1).
    """

    def __init__(self, categories=None, unknown_value=-1):
        self.categories = categories
        self.unknown_value = unknown_value
        self.categories_ = None
        self.mapping_ = None

    def fit(self, x):
        x = np.asarray(x).ravel()
        if self.categories is not None:
            self.categories_ = list(self.categories)
        else:
            self.categories_ = np.unique(x).tolist()  # sorted order
        self.mapping_ = {c: i for i, c in enumerate(self.categories_)}
        return self

    def transform(self, x):
        x = np.asarray(x).ravel()
        return np.array([self.mapping_.get(v, self.unknown_value) for v in x.tolist()])

    def fit_transform(self, x):
        return self.fit(x).transform(x)

    def inverse_transform(self, codes):
        return np.array([self.categories_[int(c)] if c >= 0 else None for c in codes])


class OneHotEncoder:
    """
    Gives every category its own 0/1 column. No fake ordering, but a feature
    with hundreds of categories becomes hundreds of columns.

    drop_first=True drops one category's column. With an intercept in the model,
    the full set of one-hot columns always sums to 1 and is perfectly collinear
    with the bias term (the "dummy variable trap"). Dropping one column removes
    that redundancy. The dropped category is then the baseline: it is
    represented by all zeros.

    A category not seen during fit also becomes a row of all zeros.
    """

    def __init__(self, drop_first=False):
        self.drop_first = drop_first
        self.categories_ = None
        self.kept_ = None

    def fit(self, x):
        x = np.asarray(x).ravel()
        self.categories_ = np.unique(x).tolist()
        self.kept_ = self.categories_[1:] if self.drop_first else self.categories_
        return self

    def transform(self, x):
        x = np.asarray(x).ravel()
        out = np.zeros((len(x), len(self.kept_)))
        for j, c in enumerate(self.kept_):
            out[:, j] = (x == c)
        return out

    def fit_transform(self, x):
        return self.fit(x).transform(x)

    def get_feature_names(self, prefix="x"):
        return [f"{prefix}={c}" for c in self.kept_]


class TargetEncoder:
    """
    Replaces each category with the (smoothed) average target value for that
    category. Always ONE column, however many categories there are, which is why
    it is popular for high-cardinality features like zip codes.

    Smoothing pulls rare categories toward the overall mean:

        encoded = (n * category_mean + smoothing * global_mean) / (n + smoothing)

    where n is how many training rows had that category. A category seen twice
    cannot be trusted much, so it stays close to the global mean; a category seen
    500 times keeps its own mean.

    THE LEAKAGE TRAP: if you encode the training rows using statistics that
    include their OWN targets, the feature contains the answer. The model looks
    great on training data and fails on new data. So:

        - fit_transform(x, y)  -> use on TRAINING data. Each row is encoded with
                                  statistics from the OTHER folds only
                                  (out-of-fold), then the encoder is refit on all
                                  the data for later use.
        - transform(x)         -> use on TEST data (and any new data).
        - fit(x, y) followed by transform(x) on the SAME training data is the
          leaky version. The demo uses it on purpose to show the damage.

    Categories not seen during fit are encoded as the global mean.
    """

    def __init__(self, smoothing=10.0, n_splits=5, random_state=None):
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state
        self.global_mean_ = None
        self.stats_ = None

    @staticmethod
    def _compute_stats(x, y):
        stats = {}
        for cat in np.unique(x).tolist():
            mask = (x == cat)
            stats[cat] = (int(mask.sum()), float(y[mask].mean()))
        return float(y.mean()), stats

    def _encode(self, x, global_mean, stats):
        out = np.empty(len(x))
        for i, v in enumerate(x.tolist()):
            if v in stats:
                n, cat_mean = stats[v]
                out[i] = (n * cat_mean + self.smoothing * global_mean) / (n + self.smoothing)
            else:
                out[i] = global_mean
        return out

    def fit(self, x, y):
        x = np.asarray(x).ravel()
        y = np.asarray(y, dtype=float).ravel()
        self.global_mean_, self.stats_ = self._compute_stats(x, y)
        return self

    def transform(self, x):
        x = np.asarray(x).ravel()
        return self._encode(x, self.global_mean_, self.stats_)

    def fit_transform(self, x, y):
        x = np.asarray(x).ravel()
        y = np.asarray(y, dtype=float).ravel()
        n = len(x)

        rng = np.random.default_rng(self.random_state)
        folds = np.array_split(rng.permutation(n), self.n_splits)

        encoded = np.empty(n)
        for held_out in folds:
            train_mask = np.ones(n, dtype=bool)
            train_mask[held_out] = False
            gm, stats = self._compute_stats(x[train_mask], y[train_mask])
            encoded[held_out] = self._encode(x[held_out], gm, stats)

        self.fit(x, y)  # final statistics from ALL the data, for transforming test data
        return encoded


if __name__ == "__main__":
    colors = ["red", "blue", "red", "green", "blue", "red"]
    y = [1, 0, 1, 0, 0, 1]

    print("===== OrdinalEncoder =====")
    ord_enc = OrdinalEncoder()
    print("categories:", ord_enc.fit(colors).categories_)
    print("encoded:   ", ord_enc.transform(colors))
    print("unseen 'purple' ->", ord_enc.transform(["purple"]))

    size_enc = OrdinalEncoder(categories=["small", "medium", "large"])
    print("ordered sizes:", size_enc.fit_transform(["large", "small", "medium"]), "(small=0, medium=1, large=2)")

    print("\n===== OneHotEncoder =====")
    oh = OneHotEncoder()
    oh.fit(colors)
    print("columns:", oh.get_feature_names("color"))
    print(oh.transform(colors))
    oh_drop = OneHotEncoder(drop_first=True).fit(colors)
    print("drop_first columns:", oh_drop.get_feature_names("color"))
    print(oh_drop.transform(colors))

    print("\n===== TargetEncoder (smoothing=1) =====")
    te = TargetEncoder(smoothing=1.0, n_splits=3, random_state=0)
    print("out-of-fold (for training rows):", np.round(te.fit_transform(colors, y), 3))
    print("plain transform (for test rows):", np.round(te.transform(colors), 3))
    print("unseen 'purple' -> global mean: ", np.round(te.transform(["purple"]), 3))