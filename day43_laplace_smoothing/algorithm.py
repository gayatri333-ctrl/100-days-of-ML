import os
import importlib.util
import numpy as np


def _load_day42():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "day42_ngram_language_model", "algorithm.py")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise SystemExit("day42_ngram_language_model\\algorithm.py is missing or empty. Finish Day 42 first: Day 43 builds on it.")
    spec = importlib.util.spec_from_file_location("day42_algorithm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_day42 = _load_day42()
NGramLanguageModel, tokenize, START, END, UNK = (_day42.NGramLanguageModel, _day42.tokenize, _day42.START, _day42.END, _day42.UNK)


class SmoothedNGramModel:
    """
    An n-gram language model that never assigns probability 0.

    method="mle"           Day 42's raw counts (zero for anything unseen), for comparison
    method="add_k"         P(w | c) = (count(c, w) + k) / (count(c) + k * V)
                           k = 1 is Laplace smoothing. V is the vocabulary size, so the unseen words together
                           receive about k * (number of unseen words) / (count(c) + k * V) of the probability.
    method="interpolated"  P(w | c) = l0 * 1/V  +  l1 * P_unigram(w)  +  l2 * P_bigram(w | ...)  +  ...  +  ln * P_n-gram(w | c)
                           The weights l sum to 1. fit_interpolation_weights() learns them from held-out text with EM:
                           the weights are mixing proportions of a mixture model (Days 37 and 38), and each component is
                           one n-gram order. Where a context was never seen, that component is taken to be uniform (1/V),
                           so every component, and therefore the blend, is a proper probability distribution.

    Fit on training sentences (lists of tokens). The vocabulary, <unk> handling and padding are Day 42's.
    """

    def __init__(self, n=3, min_count=2, method="add_k", k=1.0, lambdas=None):
        if method not in ("mle", "add_k", "interpolated"):
            raise ValueError("method must be 'mle', 'add_k' or 'interpolated'")
        self.n = n
        self.min_count = min_count
        self.method = method
        self.k = k
        self.lambdas = None if lambdas is None else np.asarray(lambdas, dtype=float)
        self.em_history_ = None

    def fit(self, sentences):
        self.models = {j: NGramLanguageModel(n=j, min_count=self.min_count).fit(sentences) for j in range(1, self.n + 1)}
        self.vocab_list = sorted(self.models[1].vocab)
        self.V = len(self.vocab_list)
        self.index = {w: i for i, w in enumerate(self.vocab_list)}
        if self.lambdas is None:
            self.lambdas = np.full(self.n + 1, 1.0 / (self.n + 1))
        return self

    def _map_pad(self, tokens):
        return [START] * (self.n - 1) + self.models[1]._map(tokens) + [END]

    def _components(self, word, context):
        """[uniform, order-1 estimate, ..., order-n estimate] for one (context, word)."""
        comps = [1.0 / self.V]
        for j in range(1, self.n + 1):
            m = self.models[j]
            ctx = tuple(context)[-(j - 1):] if j > 1 else ()
            total = m.context_totals.get(ctx, 0)
            comps.append(m.counts[ctx].get(word, 0) / total if total else 1.0 / self.V)
        return np.array(comps)

    def prob(self, word, context):
        if self.method == "mle":
            return self.models[self.n].prob(word, context)
        if self.method == "add_k":
            m = self.models[self.n]
            ctx = tuple(context)[-(self.n - 1):] if self.n > 1 else ()
            total = m.context_totals.get(ctx, 0)
            count = m.counts[ctx].get(word, 0) if total else 0
            return (count + self.k) / (total + self.k * self.V)
        return float(self.lambdas @ self._components(word, context))

    def distribution(self, context):
        """P(every word in the vocabulary | context), as a vector in vocab_list order. Sums to 1."""
        context = tuple(self.models[1]._map(list(context)))
        if self.method == "interpolated":
            out = self.lambdas[0] * np.full(self.V, 1.0 / self.V)
            orders = range(1, self.n + 1)
        else:
            out, orders = None, [self.n]
        for j in orders:
            m = self.models[j]
            ctx = context[-(j - 1):] if j > 1 else ()
            total = m.context_totals.get(ctx, 0)
            vec = np.zeros(self.V)
            for w, c in m.counts.get(ctx, {}).items():
                vec[self.index[w]] = c
            if self.method == "interpolated":
                out = out + self.lambdas[j] * (vec / total if total else np.full(self.V, 1.0 / self.V))
            elif self.method == "add_k":
                return (vec + self.k) / (total + self.k * self.V)
            else:
                return vec / total if total else np.zeros(self.V)
        return out

    def token_probs(self, sentences):
        probs = []
        for s in sentences:
            padded = self._map_pad(s)
            for i in range(self.n - 1, len(padded)):
                probs.append(self.prob(padded[i], padded[i - self.n + 1:i]))
        return np.array(probs)

    def perplexity(self, sentences):
        p = self.token_probs(sentences)
        return float("inf") if np.any(p == 0) else float(2 ** (-np.mean(np.log2(p))))

    def component_matrix(self, sentences):
        rows = []
        for s in sentences:
            padded = self._map_pad(s)
            for i in range(self.n - 1, len(padded)):
                rows.append(self._components(padded[i], padded[i - self.n + 1:i]))
        return np.array(rows)

    def fit_interpolation_weights(self, dev_sentences, n_iterations=60):
        """
        EM for the mixing weights, on held-out (development) sentences. Weights tuned on the training text itself would
        simply favour the highest order, which memorizes the training data.
            E-step: how responsible is each order for each held-out token?   r = l_j * P_j / sum_j(l_j * P_j)
            M-step: each weight becomes its average responsibility.
        """
        P = self.component_matrix(dev_sentences)
        lam = np.full(self.n + 1, 1.0 / (self.n + 1))
        ll_history, lam_history = [], [lam.copy()]
        for _ in range(n_iterations):
            mix = P @ lam
            ll_history.append(float(np.mean(np.log2(mix))))
            lam = (P * lam / mix[:, None]).mean(axis=0)
            lam_history.append(lam.copy())
        ll_history.append(float(np.mean(np.log2(P @ lam))))
        self.lambdas = lam
        self.em_history_ = (np.array(ll_history), np.array(lam_history))
        return self

    def generate(self, random_state=None, max_len=30):
        rng = np.random.default_rng(random_state)
        context = [START] * (self.n - 1)
        out = []
        for _ in range(max_len):
            p = self.distribution(context)
            word = self.vocab_list[rng.choice(self.V, p=p / p.sum())]
            if word == END:
                break
            out.append(word)
            context.append(word)
        return out


if __name__ == "__main__":
    corpus = ["the cat sat on the mat", "the dog sat on the log", "the cat saw the dog"]
    train = [tokenize(s) for s in corpus]
    new = [tokenize("the dog saw the cat")]            # the pair 'dog saw' never occurs in training

    print("===== Tiny corpus: the zero-probability problem and its fixes =====")
    for label, kwargs in [("MLE (Day 42)", dict(method="mle")), ("add-1 (Laplace)", dict(method="add_k", k=1.0)),
                          ("add-0.1", dict(method="add_k", k=0.1))]:
        m = SmoothedNGramModel(n=2, min_count=1, **kwargs).fit(train)
        print(f"{label:<18} P(log | cat) = {m.prob('log', ['cat']):.4f}   perplexity of 'the dog saw the cat': {m.perplexity(new)}")

    interp = SmoothedNGramModel(n=2, min_count=1, method="interpolated").fit(train)
    interp.fit_interpolation_weights([tokenize("the dog saw the mat"), tokenize("the cat sat on the log")])   # held-out text containing an unseen pair
    print(f"{'interpolated':<18} P(log | cat) = {interp.prob('log', ['cat']):.4f}   perplexity of 'the dog saw the cat': {interp.perplexity(new):.2f}")
    print("EM-learned weights [uniform, unigram, bigram]:", np.round(interp.lambdas, 3))

    print("\nA valid model: probabilities over the whole vocabulary must sum to 1:")
    for label, m in [("add-1", SmoothedNGramModel(n=2, min_count=1, method="add_k", k=1.0).fit(train)), ("interpolated", interp)]:
        print(f"    {label:<14} sum over the vocabulary for context ['the'] = {m.distribution(['the']).sum():.6f}")
    print("\nTwo generated sentences:", [" ".join(interp.generate(random_state=s)) for s in range(2)])