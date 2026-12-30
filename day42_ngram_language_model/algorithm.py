import re
from collections import Counter
import numpy as np

START, END, UNK = "<s>", "</s>", "<unk>"
WORD_PATTERN = re.compile(r"[a-z0-9']+|[.,!?]")     # words (keeping apostrophes) and basic punctuation


def tokenize(text):
    return WORD_PATTERN.findall(text.lower())


class NGramLanguageModel:
    """
    An n-gram language model estimated by maximum likelihood counting (Day 34):

        P(word | previous n-1 words) = count(previous n-1 words, then word) / count(previous n-1 words)

        n = 1  unigram: ignores context entirely (just word frequencies)
        n = 2  bigram:  looks at the previous word
        n = 3  trigram: looks at the previous two words

    Every sentence is padded with <s> markers at the start and ends with </s>, so the model also learns how
    sentences begin and end. Words seen fewer than min_count times in training are replaced by <unk>, so the model
    has a way to talk about words it has never really seen (at test time, unknown words map to <unk> as well).

    THE CATCH: a word sequence that never occurred in training has count 0, so its probability is exactly 0. One
    such sequence makes a whole sentence impossible and its perplexity infinite. The longer the n-gram, the more
    often this happens. Smoothing (Day 43) is the fix; today is about seeing the problem.
    """

    def __init__(self, n=2, min_count=1):
        self.n = n
        self.min_count = min_count
        self.vocab = None
        self.counts = {}            # context tuple -> Counter of next words
        self.context_totals = {}    # context tuple -> total count

    def _map(self, tokens):
        return [w if w in self.vocab else UNK for w in tokens]

    def _pad(self, tokens):
        return [START] * (self.n - 1) + list(tokens) + [END]

    def fit(self, sentences):
        word_counts = Counter(w for s in sentences for w in s)
        self.vocab = {w for w, c in word_counts.items() if c >= self.min_count} | {END, UNK}
        self.counts, self.context_totals = {}, {}
        for s in sentences:
            padded = self._pad(self._map(s))
            for i in range(self.n - 1, len(padded)):
                context = tuple(padded[i - self.n + 1:i])
                self.counts.setdefault(context, Counter())[padded[i]] += 1
        self.context_totals = {c: sum(cnt.values()) for c, cnt in self.counts.items()}
        return self

    def prob(self, word, context):
        """Maximum likelihood estimate of P(word | context); 0.0 if that sequence was never seen."""
        context = tuple(context)[-(self.n - 1):] if self.n > 1 else ()
        total = self.context_totals.get(context, 0)
        return self.counts[context].get(word, 0) / total if total else 0.0

    def token_probs(self, sentences):
        """The probability the model gave to every predicted token (including each </s>) of every sentence."""
        probs = []
        for s in sentences:
            padded = self._pad(self._map(s))
            for i in range(self.n - 1, len(padded)):
                probs.append(self.prob(padded[i], padded[i - self.n + 1:i]))
        return np.array(probs)

    def perplexity(self, sentences):
        """
        2 ** (average negative log2 probability per token). It is the model's effective number of equally likely
        choices at each step: a perplexity of 100 means "as unsure as picking among 100 words". Lower is better.
        Infinite if any token had probability 0.
        """
        p = self.token_probs(sentences)
        if np.any(p == 0):
            return float("inf")
        return float(2 ** (-np.mean(np.log2(p))))

    def zero_probability_share(self, sentences):
        """Share of tokens whose n-gram never appeared in training."""
        return float(np.mean(self.token_probs(sentences) == 0))

    def next_word_distribution(self, context, top=5):
        context = tuple(self._map(list(context)))[-(self.n - 1):] if self.n > 1 else ()
        total = self.context_totals.get(context, 0)
        if not total:
            return []
        return [(w, c / total) for w, c in self.counts[context].most_common(top)]

    def generate(self, random_state=None, max_len=40):
        """Sample a sentence one word at a time from the model's own probabilities."""
        rng = np.random.default_rng(random_state)
        context = [START] * (self.n - 1)
        out = []
        for _ in range(max_len):
            key = tuple(context[-(self.n - 1):]) if self.n > 1 else ()
            counter = self.counts[key]
            words = list(counter.keys())
            p = np.array([counter[w] for w in words], dtype=float)
            word = words[rng.choice(len(words), p=p / p.sum())]
            if word == END:
                break
            out.append(word)
            context.append(word)
        return out


if __name__ == "__main__":
    corpus = ["the cat sat on the mat", "the dog sat on the log", "the cat saw the dog"]
    sentences = [tokenize(s) for s in corpus]

    bigram = NGramLanguageModel(n=2).fit(sentences)
    print("===== A tiny corpus:", corpus, "=====")
    print(f"P(cat | the)  = {bigram.prob('cat', ['the']):.3f}   ('the' is followed by cat twice, dog twice, mat once, log once)")
    print(f"P(sat | cat)  = {bigram.prob('sat', ['cat']):.3f}")
    print(f"P(log | cat)  = {bigram.prob('log', ['cat']):.3f}   ('cat log' never occurred)")
    print("Most likely words after 'the':", [(w, round(p, 2)) for w, p in bigram.next_word_distribution(['the'])])

    seen = [tokenize("the cat sat on the log")]            # every word pair here occurs in the corpus
    new = [tokenize("the dog saw the cat")]                # 'dog saw' never occurs
    print(f"\nPerplexity of 'the cat sat on the log': {bigram.perplexity(seen):.2f}")
    print(f"Perplexity of 'the dog saw the cat':    {bigram.perplexity(new)}   (zero-probability share: {bigram.zero_probability_share(new):.0%})")

    print("\nThree sentences generated by the bigram model:")
    for seed in range(3):
        print("   ", " ".join(bigram.generate(random_state=seed)))