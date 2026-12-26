import ast
import os
import warnings
import importlib.util
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer as SklearnTfidf

from algorithm import (STOP_WORDS, simple_stem, TextPreprocessor, TfidfVectorizerScratch, cosine_similarity)

HERE = os.path.dirname(os.path.abspath(__file__))


def load_attr(folder, name):
    spec = importlib.util.spec_from_file_location(folder, os.path.join(HERE, "..", folder, "algorithm.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def load_corpus():
    """Reads the 72-sentence CORPUS dictionary out of Day 33's (or Day 32's) demo.py without running it."""
    for folder in ["day33_bernoulli_naive_bayes", "day32_multinomial_naive_bayes"]:
        path = os.path.join(HERE, "..", folder, "demo.py")
        if os.path.exists(path):
            tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "CORPUS" for t in node.targets):
                    return ast.literal_eval(node.value)
    raise SystemExit("Could not find the CORPUS in day33_bernoulli_naive_bayes\\demo.py or day32_multinomial_naive_bayes\\demo.py. "
                     "Those demo files must be saved (not empty) for this demo to read the sentences from them.")


MultinomialNaiveBayesScratch = load_attr("day32_multinomial_naive_bayes", "MultinomialNaiveBayesScratch")

CORPUS = load_corpus()
topics = ["sports", "tech", "cooking"]
docs, labels = [], []
for t, name in enumerate(topics):
    for sentence in CORPUS[name]:
        docs.append(sentence)
        labels.append(t)
labels = np.array(labels)

plain = TextPreprocessor()
cleaned = TextPreprocessor(stop_words=STOP_WORDS, stemmer=simple_stem)

# =====================================================================
# PART 1: The pipeline, stage by stage
# =====================================================================
example = "The goalkeeper saved two penalties and the crowd cheered loudly"
print("===== Part 1: Preprocessing one sentence =====")
print("raw text:               ", example)
print("tokens (lowercased):    ", plain(example))
print("after stop-word removal:", TextPreprocessor(stop_words=STOP_WORDS)(example))
print("after stemming:         ", cleaned(example))
print("2-grams of the stemmed words:", TextPreprocessor(stop_words=STOP_WORDS, stemmer=simple_stem, ngram_range=(2, 2))(example))

# =====================================================================
# PART 2: Does my TF-IDF match sklearn's?
# =====================================================================
print("\n===== Part 2: Check against sklearn's TfidfVectorizer =====")
configs = [
    ("defaults", dict(), dict()),
    ("stop words removed", dict(preprocessor=TextPreprocessor(stop_words=STOP_WORDS)), dict(stop_words=sorted(STOP_WORDS))),
    ("sublinear tf, min_df=2", dict(sublinear_tf=True, min_df=2), dict(sublinear_tf=True, min_df=2)),
]
for name, mine_kwargs, sk_kwargs in configs:
    mine = TfidfVectorizerScratch(**mine_kwargs)
    Xm = mine.fit_transform(docs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk = SklearnTfidf(**sk_kwargs).fit(docs)
    Xs = sk.transform(docs).toarray()
    same_vocab = mine.get_feature_names() == list(sk.get_feature_names_out())
    print(f"{name:<26} vocabulary {len(mine.get_feature_names()):<4} same vocabulary: {same_vocab} | "
          f"same idf: {np.allclose(mine.idf_, sk.idf_)} | same matrix: {np.allclose(Xm, Xs)}")

# =====================================================================
# PART 3: Counts vs TF-IDF
# =====================================================================
vec_all = TfidfVectorizerScratch().fit(docs)
terms = np.array(vec_all.get_feature_names())
counts_all = vec_all.count_matrix(docs)
tfidf_all = vec_all.transform(docs)

print("\n===== Part 3: Which words stand out in a document? (no stop-word removal) =====")
show = [0, 2 * 24]
for i in show:
    top_c = np.argsort(-counts_all[i], kind="stable")[:5]
    top_t = np.argsort(-tfidf_all[i])[:5]
    print(f"{docs[i]!r}")
    print(f"    by raw count: {[(str(terms[j]), int(counts_all[i, j])) for j in top_c]}")
    print(f"    by tf-idf:    {[(str(terms[j]), round(float(tfidf_all[i, j]), 2)) for j in top_t]}")
print("Raw counts put filler like 'the' on top. IDF discounts words that appear in many documents, so the topic words rise.")

# =====================================================================
# PART 4: Searching with cosine similarity
# =====================================================================
queries = [
    ("goalkeeper saved the penalty in the final", 0),
    ("update the software and restart the server", 1),
    ("simmer the sauce with garlic and olive oil", 2),
    ("the team won the championship game", 0),
    ("the app crashed after the security update", 1),
    ("bake the bread dough in the oven", 2),
]


def precision_at_5(vectorizer, use_tfidf):
    scores = []
    for q, topic in queries:
        if use_tfidf:
            D, Q = vectorizer.transform(docs), vectorizer.transform([q])
        else:
            D, Q = vectorizer.count_matrix(docs), vectorizer.count_matrix([q])
        top5 = np.argsort(-cosine_similarity(Q, D)[0])[:5]
        scores.append(np.mean(labels[top5] == topic))
    return np.mean(scores)


vec_clean = TfidfVectorizerScratch(preprocessor=cleaned).fit(docs)
p_counts = precision_at_5(vec_all, use_tfidf=False)
p_tfidf = precision_at_5(vec_all, use_tfidf=True)
p_clean = precision_at_5(vec_clean, use_tfidf=True)

counts_clean = vec_clean.count_matrix(docs)
tfidf_clean = vec_clean.transform(docs)


def within_vs_between(M):
    S = cosine_similarity(M)
    same = labels[:, None] == labels[None, :]
    off = ~np.eye(len(docs), dtype=bool)
    return S[same & off].mean(), S[~same].mean()


print("\n===== Part 4: Searching the 72 sentences (6 queries; share of the top 5 results on the right topic) =====")
print(f"raw counts, cosine similarity:           {p_counts:.2f}")
print(f"tf-idf:                                  {p_tfidf:.2f}")
print(f"tf-idf + stop words removed + stemming:  {p_clean:.2f}")
q = "goalkeeper saved the penalty in the final"
top3 = np.argsort(-cosine_similarity(vec_clean.transform([q]), tfidf_clean)[0])[:3]
print(f"\nTop 3 results for {q!r} (cleaned tf-idf):")
for j in top3:
    print(f"    [{topics[labels[j]]}] {docs[j]}")
print("\nAverage similarity between two documents of the SAME topic vs DIFFERENT topics:")
for name, M in [("raw counts", counts_all), ("tf-idf, cleaned", tfidf_clean)]:
    same, diff = within_vs_between(M)
    print(f"    {name:<18} same topic {same:.3f} | different topics {diff:.3f} | ratio {same / diff:.1f}")

# =====================================================================
# PART 5: Does the representation change Naive Bayes? (30 random splits)
# =====================================================================
setups = {
    "counts, raw words": (TextPreprocessor(), False),
    "counts, cleaned": (cleaned, False),
    "tf-idf, raw words": (TextPreprocessor(), True),
    "tf-idf, cleaned": (cleaned, True),
}
accs = {k: [] for k in setups}
for seed in range(30):
    order = np.random.default_rng(seed).permutation(len(docs))
    cut = int(0.7 * len(docs))
    tr, te = order[:cut], order[cut:]
    tr_docs, te_docs = [docs[i] for i in tr], [docs[i] for i in te]
    for name, (pre, weighted) in setups.items():
        v = TfidfVectorizerScratch(preprocessor=pre).fit(tr_docs)
        Xtr = v.transform(tr_docs) if weighted else v.count_matrix(tr_docs)
        Xte = v.transform(te_docs) if weighted else v.count_matrix(te_docs)
        nb = MultinomialNaiveBayesScratch(alpha=1.0).fit(Xtr, labels[tr])
        accs[name].append(np.mean(nb.predict(Xte) == labels[te]))

print("\n===== Part 5: Day 32's Multinomial Naive Bayes on each representation (accuracy over 30 random splits) =====")
for name, a in accs.items():
    print(f"{name:<20} {np.mean(a):.3f} +/- {np.std(a):.3f}")
def paired(a, b):
    d = np.array(accs[a]) - np.array(accs[b])
    return f"{d.mean():+.3f} +/- {d.std() / np.sqrt(len(d)):.3f}"


print("\nPaired differences over the same 30 splits (mean +/- standard error; the splits overlap, so treat these as rough):")
print(f"    cleaning (counts, cleaned minus raw):         {paired('counts, cleaned', 'counts, raw words')}")
print(f"    tf-idf weighting (tf-idf minus counts, cleaned): {paired('tf-idf, cleaned', 'counts, cleaned')}")
print("Cleaning clearly helps. TF-IDF weighting does NOT help this model here (if anything it is a little worse):")
print("a plausible reason is that Naive Bayes already gives filler words equal probability in every class, so they cancel out.")
print("TF-IDF earns its keep in search/similarity (Part 4) and for models that use feature magnitudes directly (linear models, KNN, SVMs).")

# =====================================================================
# PLOTS
# =====================================================================
i = 0
top_c = np.argsort(-counts_all[i], kind="stable")[:6]
top_t = np.argsort(-tfidf_all[i])[:6]
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].barh(terms[top_c][::-1], counts_all[i, top_c][::-1], color="steelblue")
axes[0].set_title("Top words by raw count")
axes[1].barh(terms[top_t][::-1], tfidf_all[i, top_t][::-1], color="seagreen")
axes[1].set_title("Top words by tf-idf")
names = list(accs)
axes[2].bar(range(4), [np.mean(accs[k]) for k in names], yerr=[np.std(accs[k]) for k in names], capsize=5,
            color=["lightsteelblue", "steelblue", "lightgreen", "seagreen"])
axes[2].set_xticks(range(4))
axes[2].set_xticklabels([n.replace(", ", "\n") for n in names])
axes[2].set_ylim(0.5, 1.02)
axes[2].set_ylabel("test accuracy (mean +/- std, 30 splits)")
axes[2].set_title("Naive Bayes accuracy by representation")
plt.suptitle(f"Day 39: {docs[i]!r}", fontsize=10)
plt.tight_layout()
plt.savefig("day39_counts_vs_tfidf.png")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, M, title in [(axes[0], counts_all, "Raw counts"), (axes[1], tfidf_clean, "tf-idf, stop words removed, stemmed")]:
    im = ax.imshow(cosine_similarity(M), cmap="viridis", vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_xticks([12, 36, 60])
    ax.set_xticklabels(topics)
    ax.set_yticks([12, 36, 60])
    ax.set_yticklabels(topics)
    for edge in (24, 48):
        ax.axhline(edge - 0.5, color="white", linewidth=0.8)
        ax.axvline(edge - 0.5, color="white", linewidth=0.8)
fig.colorbar(im, ax=axes, shrink=0.8, label="cosine similarity")
plt.suptitle("Day 39: Similarity Between All 72 Sentences (sorted by topic): Cleaner Blocks Mean Better Features")
plt.savefig("day39_similarity_blocks.png")
plt.show()