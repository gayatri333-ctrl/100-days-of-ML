import re
import numpy as np

TOKEN_PATTERN = re.compile(r"\b\w\w+\b")   # words of 2+ letters or digits (the same rule as Days 32 and 33)

STOP_WORDS = frozenset("""
a about above after again all also am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers him his how
i if in into is it its just me more most my no nor not now of off on once only or other our out over own same she
should so some such than that the their them then there these they this those through to too under until up very
was we were what when where which while who why will with would you your
""".split())


def simple_stem(word):
    """
    A deliberately crude suffix stripper: "baking" and "baked" both become "bak", "players" becomes "player".
    It makes mistakes ("bake" stays "bake"); real stemmers such as Porter's follow many more rules.
    """
    for suffix, replacement, min_len in [("sses", "ss", 6), ("ies", "y", 5), ("ing", "", 6), ("ed", "", 5), ("s", "", 4)]:
        if word.endswith(suffix) and len(word) >= min_len and not (suffix == "s" and word.endswith("ss")):
            return word[:-len(suffix)] + replacement
    return word


class TextPreprocessor:
    """text -> list of terms: lowercase, split into words, drop stop words, stem, optionally join into n-grams."""

    def __init__(self, lowercase=True, stop_words=None, stemmer=None, ngram_range=(1, 1)):
        self.lowercase = lowercase
        self.stop_words = stop_words
        self.stemmer = stemmer
        self.ngram_range = ngram_range

    def __call__(self, text):
        tokens = TOKEN_PATTERN.findall(text.lower() if self.lowercase else text)
        if self.stop_words:
            tokens = [t for t in tokens if t not in self.stop_words]
        if self.stemmer:
            tokens = [self.stemmer(t) for t in tokens]
        lo, hi = self.ngram_range
        terms = []
        for n in range(lo, hi + 1):
            terms += [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
        return terms


class TfidfVectorizerScratch:
    """
    Turns documents into TF-IDF vectors.

        tf-idf(term, doc) = tf(term, doc) * idf(term)

        tf  = how many times the term appears in the document (sublinear_tf=True uses 1 + ln(count),
              so 10 mentions are not worth 10 times one mention)
        idf = ln((1 + N) / (1 + df)) + 1      N = number of documents, df = documents containing the term
              ("smoothed" so a term in every document still gets weight 1, and nothing divides by zero)

    A word in every document gets the minimum idf (1); a word in a single document gets the maximum. Each
    row is then scaled to length 1 (norm="l2"), so long and short documents are comparable and the dot
    product of two rows IS their cosine similarity. These are sklearn's defaults, so results can be compared.

    min_df: drop terms appearing in fewer than this many documents. max_df: drop terms appearing in more than
    this FRACTION of documents (a data-driven way to remove stop words). The vocabulary comes from the
    training documents only; unseen words are ignored at transform time.
    """

    def __init__(self, preprocessor=None, min_df=1, max_df=1.0, use_idf=True, smooth_idf=True,
                 sublinear_tf=False, norm="l2"):
        self.preprocessor = preprocessor or TextPreprocessor()
        self.min_df = min_df
        self.max_df = max_df
        self.use_idf = use_idf
        self.smooth_idf = smooth_idf
        self.sublinear_tf = sublinear_tf
        self.norm = norm
        self.vocabulary_ = None
        self.idf_ = None

    def fit(self, docs):
        n = len(docs)
        doc_freq = {}
        for doc in docs:
            for term in set(self.preprocessor(doc)):
                doc_freq[term] = doc_freq.get(term, 0) + 1
        kept = sorted(t for t, c in doc_freq.items() if c >= self.min_df and c <= self.max_df * n)
        self.vocabulary_ = {t: i for i, t in enumerate(kept)}
        df = np.array([doc_freq[t] for t in kept], dtype=float)
        if not self.use_idf:
            self.idf_ = np.ones(len(kept))
        elif self.smooth_idf:
            self.idf_ = np.log((1 + n) / (1 + df)) + 1
        else:
            self.idf_ = np.log(n / df) + 1
        return self

    def get_feature_names(self):
        return sorted(self.vocabulary_, key=self.vocabulary_.get)

    def count_matrix(self, docs):
        """Raw term counts (no weighting), using this vectorizer's vocabulary."""
        X = np.zeros((len(docs), len(self.vocabulary_)))
        for i, doc in enumerate(docs):
            for term in self.preprocessor(doc):
                j = self.vocabulary_.get(term)
                if j is not None:
                    X[i, j] += 1
        return X

    def transform(self, docs):
        X = self.count_matrix(docs)
        if self.sublinear_tf:
            X = np.where(X > 0, 1 + np.log(np.where(X > 0, X, 1)), 0.0)
        X = X * self.idf_
        if self.norm == "l2":
            lengths = np.sqrt((X ** 2).sum(axis=1, keepdims=True))
            X = X / np.where(lengths == 0, 1.0, lengths)
        return X

    def fit_transform(self, docs):
        return self.fit(docs).transform(docs)


def cosine_similarity(A, B=None):
    """Cosine of the angle between every row of A and every row of B (1 = same direction, 0 = nothing in common)."""
    A = np.asarray(A, dtype=float)
    B = A if B is None else np.asarray(B, dtype=float)
    An = A / np.where(np.linalg.norm(A, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(A, axis=1, keepdims=True))
    Bn = B / np.where(np.linalg.norm(B, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(B, axis=1, keepdims=True))
    return An @ Bn.T


if __name__ == "__main__":
    docs = ["The cat sat on the mat", "The dog sat on the log", "Cats and dogs are pets", "The stock market fell today"]
    pre = TextPreprocessor(stop_words=STOP_WORDS, stemmer=simple_stem)
    print("Terms after lowercasing, stop-word removal and stemming:")
    for d in docs:
        print(f"    {d!r:<32} -> {pre(d)}")

    vec = TfidfVectorizerScratch(preprocessor=pre)
    X = vec.fit_transform(docs)
    print("\nVocabulary:", vec.get_feature_names())
    print("idf of each term:", {t: round(float(v), 3) for t, v in zip(vec.get_feature_names(), vec.idf_)})
    print("Row lengths (should all be 1):", np.round(np.linalg.norm(X, axis=1), 3))
    print("\nCosine similarity between the 4 documents:")
    print(np.round(cosine_similarity(X), 2))
    print("(documents 0, 1 and 2 each share one word with each other: sat, cat, dog. Document 3 shares nothing.)")