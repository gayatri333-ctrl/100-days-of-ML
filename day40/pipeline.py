import os
import re
import sys
import time
import importlib.util
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer as SklearnTfidf
from sklearn.naive_bayes import MultinomialNB as SklearnMultinomialNB

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, ".."))
from utils.metrics import precision, recall, f1_score, confusion_matrix     # Days 1 and 10
from utils.preprocessing import k_fold_split                                # Day 11


def load_attr(folder, name):
    path = os.path.join(HERE, "..", folder, "algorithm.py")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise SystemExit(f"{folder}\\algorithm.py is missing or empty. Finish that day first: Day 40 builds on it.")
    spec = importlib.util.spec_from_file_location(folder, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


MultinomialNaiveBayesScratch = load_attr("day32_multinomial_naive_bayes", "MultinomialNaiveBayesScratch")   # Day 32
BernoulliNaiveBayesScratch = load_attr("day33_bernoulli_naive_bayes", "BernoulliNaiveBayesScratch")         # Day 33
TfidfVectorizerScratch = load_attr("day39_text_preprocessing_tfidf", "TfidfVectorizerScratch")                   # Day 39
TextPreprocessor = load_attr("day39_text_preprocessing_tfidf", "TextPreprocessor")
STOP_WORDS = load_attr("day39_text_preprocessing_tfidf", "STOP_WORDS")
simple_stem = load_attr("day39_text_preprocessing_tfidf", "simple_stem")

# =====================================================================
# 1. Load and look at the data
# =====================================================================
csv_path = os.path.join(HERE, "sms.tsv")
if not os.path.exists(csv_path):
    raise SystemExit("sms.tsv not found in this folder: run get_data.py first")
raw = pd.read_csv(csv_path, sep="\t", header=None, names=["label", "message"])

print("===== The data =====")
print(f"{len(raw)} messages: {int((raw.label == 'spam').sum())} spam ({(raw.label == 'spam').mean():.1%}), {int((raw.label == 'ham').sum())} ham")
print("Average length (characters): ham %.0f | spam %.0f" % (raw[raw.label == 'ham'].message.str.len().mean(), raw[raw.label == 'spam'].message.str.len().mean()))
has_phone = raw.message.str.contains(r"\d{5,}")
print("Share containing a run of 5+ digits (phone numbers, short codes): ham %.1f%% | spam %.1f%%" % (
    100 * has_phone[raw.label == 'ham'].mean(), 100 * has_phone[raw.label == 'spam'].mean()))
print(f"A model that always says 'ham' would score {(raw.label == 'ham').mean():.1%} accuracy and catch 0 spam: accuracy alone is a poor yardstick here.")

# =====================================================================
# 2. Duplicates: a quiet source of leakage
# =====================================================================
n_dup = int(raw.duplicated("message").sum())
naive_perm = np.random.default_rng(0).permutation(len(raw))
naive_cut = int(0.8 * len(raw))
naive_train, naive_test = raw.message.iloc[naive_perm[:naive_cut]], raw.message.iloc[naive_perm[naive_cut:]]
leaked = int(naive_test.isin(set(naive_train)).sum())
conflicts = int((raw.groupby("message").label.nunique() > 1).sum())

print(f"\n===== Duplicates =====")
print(f"{n_dup} messages are exact copies of an earlier message. With a plain random split, {leaked} of {len(naive_test)} test messages")
print(f"({leaked / len(naive_test):.1%}) also appear word for word in the training set: the model would be graded on messages it has memorized.")
print(f"Messages that appear with BOTH labels: {conflicts}")
df = raw.drop_duplicates("message").reset_index(drop=True)
messages = df.message.to_numpy()
y = (df.label == "spam").to_numpy().astype(int)
print(f"After removing duplicates: {len(df)} messages ({y.sum()} spam, {y.mean():.1%}).")

# =====================================================================
# 3. Stratified split (keep the spam share the same in train and test)
# =====================================================================
rng = np.random.default_rng(42)
train_idx, test_idx = [], []
for c in (0, 1):
    idx = rng.permutation(np.where(y == c)[0])
    n_test = int(round(0.2 * len(idx)))
    test_idx += list(idx[:n_test])
    train_idx += list(idx[n_test:])
train_idx, test_idx = np.array(sorted(train_idx)), np.array(sorted(test_idx))
X_train_msgs, X_test_msgs = list(messages[train_idx]), list(messages[test_idx])
y_train, y_test = y[train_idx], y[test_idx]
print(f"\nTrain: {len(y_train)} messages ({y_train.sum()} spam) | Test: {len(y_test)} messages ({y_test.sum()} spam)")


# =====================================================================
# 4. Helpers
# =====================================================================
def auc_score(labels, scores):
    """Area under the ROC curve from ranks: the chance a random spam scores higher than a random ham."""
    scores = np.asarray(scores, dtype=float)
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    return (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def pr_curve(labels, scores):
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(labels[order])
    k = np.arange(1, len(labels) + 1)
    return tp / labels.sum(), tp / k, scores[order]          # recall, precision, threshold


CLEAN = TextPreprocessor(stop_words=STOP_WORDS, stemmer=simple_stem)
MIN_DF = 3
CONFIGS = {                      # name -> (preprocessor, use tf-idf weights?)
    "counts, raw": (TextPreprocessor(), False),
    "counts, cleaned": (CLEAN, False),
    "tf-idf, raw": (TextPreprocessor(), True),
    "tf-idf, cleaned": (CLEAN, True),
}
CANDIDATES = {                   # name -> (config, model class)
    "Multinomial NB, counts, raw": ("counts, raw", MultinomialNaiveBayesScratch),
    "Multinomial NB, counts, cleaned": ("counts, cleaned", MultinomialNaiveBayesScratch),
    "Multinomial NB, tf-idf, raw": ("tf-idf, raw", MultinomialNaiveBayesScratch),
    "Multinomial NB, tf-idf, cleaned": ("tf-idf, cleaned", MultinomialNaiveBayesScratch),
    "Bernoulli NB, word present/absent, cleaned": ("counts, cleaned", BernoulliNaiveBayesScratch),
}
ALPHAS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def featurize(train_msgs, other_msgs, config):
    pre, weighted = CONFIGS[config]
    v = TfidfVectorizerScratch(preprocessor=pre, min_df=MIN_DF).fit(train_msgs)
    f = v.transform if weighted else v.count_matrix
    return v, f(train_msgs), f(other_msgs)


# =====================================================================
# 5. Cross-validation on the TRAINING set to choose the smoothing alpha (vocabulary re-learned inside every fold)
# =====================================================================
print("\n===== Choosing alpha by 5-fold cross-validation (metric: F1 on the spam class; takes about a minute) =====")
t0 = time.time()
cv_f1 = {name: {a: [] for a in ALPHAS} for name in CANDIDATES}
fold_idx = np.arange(len(y_train))
folds = [(tr, va) for tr, va, _, _ in k_fold_split(fold_idx, y_train, n_splits=5, random_state=0)]
for tr_i, va_i in folds:
    tr_msgs, va_msgs = [X_train_msgs[i] for i in tr_i], [X_train_msgs[i] for i in va_i]
    for config in CONFIGS:
        _, Xa, Xv = featurize(tr_msgs, va_msgs, config)
        for name, (cfg, model_class) in CANDIDATES.items():
            if cfg != config:
                continue
            for a in ALPHAS:
                pred = model_class(alpha=a).fit(Xa, y_train[tr_i]).predict(Xv)
                cv_f1[name][a].append(f1_score(y_train[va_i], pred))
print(f"(done in {time.time() - t0:.0f}s)")
best_alpha = {name: max(ALPHAS, key=lambda a: np.mean(cv_f1[name][a])) for name in CANDIDATES}

# =====================================================================
# 6. Final fit on the full training set, ONE look at the test set
# =====================================================================
results, test_scores, final = {}, {}, {}
for config in CONFIGS:
    v, Xa, Xt = featurize(X_train_msgs, X_test_msgs, config)
    doc_freq = (Xa > 0).sum(axis=0)
    for name, (cfg, model_class) in CANDIDATES.items():
        if cfg != config:
            continue
        model = model_class(alpha=best_alpha[name]).fit(Xa, y_train)
        spam_prob = model.predict_proba(Xt)[:, 1]
        pred = (spam_prob >= 0.5).astype(int)
        test_scores[name] = spam_prob
        final[name] = (model, v, doc_freq)
        results[name] = dict(alpha=best_alpha[name], cv=np.mean(cv_f1[name][best_alpha[name]]),
                             acc=np.mean(pred == y_test), prec=precision(y_test, pred), rec=recall(y_test, pred),
                             f1=f1_score(y_test, pred), auc=auc_score(y_test, spam_prob))

print("\n===== Test-set results at the default 50% threshold =====")
print(f"{'model':<46}{'alpha':<7}{'CV F1':<8}{'accuracy':<10}{'precision':<11}{'recall':<9}{'F1':<8}{'AUC':<7}")
print(f"{'always say ham (baseline)':<46}{'-':<7}{'-':<8}{np.mean(y_test == 0):<10.3f}{'-':<11}{0.0:<9.3f}{0.0:<8.3f}{0.5:<7.3f}")
for name, r in results.items():
    print(f"{name:<46}{r['alpha']:<7g}{r['cv']:<8.3f}{r['acc']:<10.3f}{r['prec']:<11.3f}{r['rec']:<9.3f}{r['f1']:<8.3f}{r['auc']:<7.3f}")
best_name = max(results, key=lambda n: results[n]["cv"])
print(f"\nBest by cross-validation (never by the test set): {best_name}")

# ---- sanity check against sklearn on the same features ----
if best_name.startswith("Multinomial"):
    cfg = CANDIDATES[best_name][0]
    pre, weighted = CONFIGS[cfg]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk_vec = SklearnTfidf(analyzer=pre, min_df=MIN_DF, use_idf=weighted, norm="l2" if weighted else None).fit(X_train_msgs)
        sk_model = SklearnMultinomialNB(alpha=results[best_name]["alpha"]).fit(sk_vec.transform(X_train_msgs), y_train)
        sk_prob = sk_model.predict_proba(sk_vec.transform(X_test_msgs))[:, 1]
    print(f"Same pipeline in sklearn: identical predictions {np.array_equal(sk_prob >= 0.5, test_scores[best_name] >= 0.5)}, "
          f"largest probability difference {np.max(np.abs(sk_prob - test_scores[best_name])):.1e}")

# =====================================================================
# 7. Choosing an operating point: blocking a real message is worse than missing some spam
# =====================================================================
cfg_best, class_best = CANDIDATES[best_name]
oof = np.zeros(len(y_train))
for tr_i, va_i in folds:
    tr_msgs, va_msgs = [X_train_msgs[i] for i in tr_i], [X_train_msgs[i] for i in va_i]
    _, Xa, Xv = featurize(tr_msgs, va_msgs, cfg_best)
    oof[va_i] = class_best(alpha=best_alpha[best_name]).fit(Xa, y_train[tr_i]).predict_proba(Xv)[:, 1]

TARGET_PRECISION = 0.99
rec_o, prec_o, thr_o = pr_curve(y_train, oof)
ok = np.where(prec_o >= TARGET_PRECISION)[0]
threshold = float(thr_o[ok.max()]) if len(ok) else 0.5     # the most spam we can catch while staying at least 99% precise
pred_default = (test_scores[best_name] >= 0.5).astype(int)
pred_tuned = (test_scores[best_name] >= threshold).astype(int)

print(f"\n===== Operating point (chosen on out-of-fold training predictions: lowest threshold with precision >= {TARGET_PRECISION:.0%}) =====")
print(f"{'':<26}{'threshold':<11}{'precision':<11}{'recall':<9}{'real messages blocked':<24}{'spam let through':<18}")
for label, pred, thr in [("default", pred_default, 0.5), ("tuned", pred_tuned, threshold)]:
    cm = confusion_matrix(y_test, pred)
    print(f"{label:<26}{thr:<11.4f}{precision(y_test, pred):<11.3f}{recall(y_test, pred):<9.3f}{int(cm[0, 1]):<24}{int(cm[1, 0]):<18}")

# =====================================================================
# 8. What does the model look at?
# =====================================================================
model, vec, doc_freq = final[best_name]
terms = np.array(vec.get_feature_names())
log_odds = model.feature_log_prob_[1] - model.feature_log_prob_[0]
frequent = doc_freq >= 5
spam_idx = np.argsort(-np.where(frequent, log_odds, -np.inf))[:12]
ham_idx = np.argsort(np.where(frequent, log_odds, np.inf))[:12]
print("\n===== Strongest signals (terms in at least 5 training messages; cleaned terms are stems) =====")
print("spam:", ", ".join(str(t) for t in terms[spam_idx]))
print("ham: ", ", ".join(str(t) for t in terms[ham_idx]))

fp = np.where((pred_tuned == 1) & (y_test == 0))[0]
fn = np.where((pred_tuned == 0) & (y_test == 1))[0]
print(f"\n===== Mistakes at the tuned threshold: {len(fp)} real messages flagged, {len(fn)} spam missed =====")
for title, idxs in [("Real messages flagged as spam:", fp[:4]), ("Spam that slipped through:", fn[:4])]:
    print(title)
    for i in idxs:
        print(f"    [{test_scores[best_name][i]:.2f}] {X_test_msgs[i][:110]!r}")

# =====================================================================
# PLOTS
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
lengths = df.message.str.len().to_numpy()
bins = np.linspace(0, 400, 41)
axes[0].hist(lengths[y == 0], bins=bins, alpha=0.6, density=True, color="steelblue", label="ham")
axes[0].hist(lengths[y == 1], bins=bins, alpha=0.6, density=True, color="crimson", label="spam")
axes[0].set_xlabel("message length (characters)")
axes[0].set_ylabel("share of messages")
axes[0].set_title("Spam messages are longer")
axes[0].legend()

words = list(terms[ham_idx]) + list(terms[spam_idx])
vals = list(log_odds[ham_idx]) + list(log_odds[spam_idx])
order = np.argsort(vals)
axes[1].barh([str(words[i]) for i in order], [vals[i] for i in order], color=["steelblue" if vals[i] < 0 else "crimson" for i in order])
axes[1].set_xlabel("log-odds: spam vs ham")
axes[1].set_title("Strongest word signals")

for name, scores in test_scores.items():
    rc, pr, _ = pr_curve(y_test, scores)
    axes[2].plot(rc, pr, label=name.replace("Multinomial NB, ", "MNB ").replace("Bernoulli NB, word present/absent, cleaned", "Bernoulli NB"),
                 linewidth=2.5 if name == best_name else 1, alpha=1 if name == best_name else 0.6)
cm_t = confusion_matrix(y_test, pred_tuned)
axes[2].scatter([recall(y_test, pred_tuned)], [precision(y_test, pred_tuned)], color="black", zorder=5, s=70, label="tuned threshold")
axes[2].set_xlabel("recall (share of spam caught)")
axes[2].set_ylabel("precision (share of flagged that is spam)")
axes[2].set_ylim(0.7, 1.01)
axes[2].set_title("Precision-recall on the test set")
axes[2].legend(fontsize=7, loc="lower left")
plt.suptitle("Day 40: SMS Spam Classification with Naive Bayes and TF-IDF")
plt.tight_layout()
plt.savefig("day40_overview.png")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name in CANDIDATES:
    axes[0].semilogx(ALPHAS, [np.mean(cv_f1[name][a]) for a in ALPHAS], marker="o",
                     label=name.replace("Multinomial NB, ", "MNB ").replace("Bernoulli NB, word present/absent, cleaned", "Bernoulli NB"))
axes[0].set_xlabel("alpha (smoothing)")
axes[0].set_ylabel("cross-validated F1 (spam)")
axes[0].set_title("Choosing alpha")
axes[0].legend(fontsize=7)

axes[1].imshow(cm_t, cmap="Blues")
axes[1].set_xticks([0, 1])
axes[1].set_yticks([0, 1])
axes[1].set_xticklabels(["ham", "spam"])
axes[1].set_yticklabels(["ham", "spam"])
axes[1].set_xlabel("predicted")
axes[1].set_ylabel("true")
axes[1].set_title(f"Test confusion matrix at the tuned threshold ({best_name.split(',')[0]})", fontsize=9)
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, int(cm_t[i, j]), ha="center", va="center", fontsize=16, color="white" if cm_t[i, j] > cm_t.max() / 2 else "black")
plt.tight_layout()
plt.savefig("day40_alpha_and_confusion.png")
plt.show()