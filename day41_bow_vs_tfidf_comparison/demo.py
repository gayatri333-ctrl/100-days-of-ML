
import os
import time
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from algorithm import (
    build_representations,
    CosineCentroidClassifier,
    CosineKNNClassifier,
    LogisticRegressionL2Scratch,
    auc_score,
    f1_positive
)

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(HERE)


def load_attr(folder, name):
    path = os.path.join(BASE_DIR, folder, "algorithm.py")

    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise SystemExit(
            f"{folder}\\algorithm.py is missing or empty. "
            "Finish that day first."
        )

    spec = importlib.util.spec_from_file_location(
        folder + "_" + name,
        path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return getattr(module, name)


MultinomialNaiveBayesScratch = load_attr(
    "day32_multinomial_naive_bayes",
    "MultinomialNaiveBayesScratch"
)

TextPreprocessor = load_attr(
    "day39_text_preprocessing_tfidf",
    "TextPreprocessor"
)

STOP_WORDS = load_attr(
    "day39_text_preprocessing_tfidf",
    "STOP_WORDS"
)

simple_stem = load_attr(
    "day39_text_preprocessing_tfidf",
    "simple_stem"
)


# Day 40 dataset - updated directory name

def find_sms_dataset():

    csv_path = os.path.join(
        BASE_DIR,
        "day40_spam_classifier_naive_bayes_tfidf",
        "sms.tsv"
    )

    if os.path.exists(csv_path):
        return csv_path

    raise SystemExit(
        f"Could not find SMS dataset at: {csv_path}\n"
        "Check your Day 40 folder and sms.tsv file."
    )


csv_path = find_sms_dataset()

df = pd.read_csv(
    csv_path,
    sep="\t",
    header=None,
    names=["label", "message"]
).drop_duplicates("message").reset_index(drop=True)

messages = df.message.to_numpy()
y = (df.label == "spam").to_numpy().astype(int)

REPS = ["counts", "binary", "log counts", "tf-idf"]

MODELS = [
    "Multinomial NB",
    "Cosine centroid",
    "Cosine KNN (k=5)",
    "Logistic regression"
]

ALPHAS = [0.01, 0.1, 1.0]
N_SPLITS = 4

CLEAN = TextPreprocessor(
    stop_words=STOP_WORDS,
    stemmer=simple_stem
)


def stratified_split(seed):

    rng = np.random.default_rng(seed)

    train, test = [], []

    for c in (0, 1):

        idx = rng.permutation(np.where(y == c)[0])
        cut = int(round(0.2 * len(idx)))

        test += list(idx[:cut])
        train += list(idx[cut:])

    return np.array(sorted(train)), np.array(sorted(test))


def best_nb_alpha(Xtr, ytr):

    rng = np.random.default_rng(0)

    order = rng.permutation(len(ytr))
    cut = int(0.8 * len(ytr))

    fit_i = order[:cut]
    val_i = order[cut:]

    scores = {
        a: f1_positive(
            ytr[val_i],
            MultinomialNaiveBayesScratch(alpha=a)
            .fit(Xtr[fit_i], ytr[fit_i])
            .predict(Xtr[val_i])
        )
        for a in ALPHAS
    }

    return max(scores, key=scores.get)


print(
    f"{len(y)} unique messages ({y.mean():.1%} spam). "
    f"{N_SPLITS} random stratified 80/20 splits."
)

print(
    "Running 4 representations x 4 models x 4 splits "
    "(about a minute) ..."
)

results = {
    (m, r): {"f1": [], "auc": []}
    for m in MODELS
    for r in REPS
}

chosen_alpha = {
    r: [] for r in REPS
}

t0 = time.time()

for split in range(N_SPLITS):

    tr, te = stratified_split(split)

    tr_msgs = list(messages[tr])
    te_msgs = list(messages[te])

    reps = build_representations(
        tr_msgs,
        te_msgs,
        CLEAN
    )

    for rep in REPS:

        Xtr, Xte = reps[rep]

        alpha = best_nb_alpha(Xtr, y[tr])
        chosen_alpha[rep].append(alpha)

        models = {
            "Multinomial NB": (
                MultinomialNaiveBayesScratch(alpha=alpha)
                .fit(Xtr, y[tr]),
                lambda m, X: m.predict_proba(X)[:, 1]
            ),

            "Cosine centroid": (
                CosineCentroidClassifier().fit(Xtr, y[tr]),
                lambda m, X: m.decision_function(X)
            ),

            "Cosine KNN (k=5)": (
                CosineKNNClassifier(k=5).fit(Xtr, y[tr]),
                lambda m, X: m.decision_function(X)
            ),

            "Logistic regression": (
                LogisticRegressionL2Scratch(
                    l2=1e-3,
                    n_iterations=300
                ).fit(Xtr, y[tr]),
                lambda m, X: m.decision_function(X)
            )
        }

        for name, (model, scorer) in models.items():

            results[(name, rep)]["f1"].append(
                f1_positive(y[te], model.predict(Xte))
            )

            results[(name, rep)]["auc"].append(
                auc_score(y[te], scorer(model, Xte))
            )

    print(
        f"    split {split + 1}/{N_SPLITS} done "
        f"({time.time() - t0:.0f}s)"
    )


def table(metric, title):

    print(
        f"\n===== {title} "
        f"(mean over {N_SPLITS} splits; "
        "best representation per model marked *) ====="
    )

    print(
        f"{'model':<22}"
        + "".join(f"{r:<16}" for r in REPS)
    )

    for m in MODELS:

        means = [
            np.mean(results[(m, r)][metric])
            for r in REPS
        ]

        best = int(np.argmax(means))

        print(
            f"{m:<22}"
            + "".join(
                f"{v:.3f}{'*' if i == best else ' '}         "
                for i, v in enumerate(means)
            )
        )


table("f1", "F1 on the spam class")
table("auc", "AUC (how well spam is ranked above ham)")


print(
    "\n===== tf-idf minus raw counts, "
    "paired over the same splits (mean +/- standard error) ====="
)

print(
    f"{'model':<22}"
    f"{'F1 difference':<22}"
    f"{'AUC difference':<22}"
)

paired = {}

for m in MODELS:

    d_f1 = (
        np.array(results[(m, "tf-idf")]["f1"])
        - np.array(results[(m, "counts")]["f1"])
    )

    d_auc = (
        np.array(results[(m, "tf-idf")]["auc"])
        - np.array(results[(m, "counts")]["auc"])
    )

    paired[m] = (d_f1, d_auc)

    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))

    print(
        f"{m:<22}"
        f"{d_f1.mean():+.3f} +/- {se(d_f1):.3f}      "
        f"{d_auc.mean():+.3f} +/- {se(d_auc):.3f}"
    )


print(
    f"(only {N_SPLITS} splits, "
    "so treat anything inside about 2 standard errors as a tie)"
)

print(
    "Naive Bayes smoothing chosen per representation "
    "(it must be re-tuned: tf-idf values are tiny compared with counts):"
)

for r in REPS:
    print(f"    {r:<11} {chosen_alpha[r]}")


# PLOTS

fig, axes = plt.subplots(1, 3, figsize=(19, 5))

for ax, metric, title in [
    (axes[0], "f1", "F1 (spam)"),
    (axes[1], "auc", "AUC")
]:

    grid = np.array([
        [
            np.mean(results[(m, r)][metric])
            for r in REPS
        ]
        for m in MODELS
    ])

    im = ax.imshow(
        grid,
        cmap="viridis",
        vmin=max(0.0, grid.min() - 0.03),
        vmax=min(1.0, grid.max() + 0.01)
    )

    ax.set_xticks(range(4))
    ax.set_xticklabels(REPS)

    ax.set_yticks(range(4))
    ax.set_yticklabels(MODELS)

    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                f"{grid[i, j]:.3f}",
                ha="center",
                va="center",
                color="white",
                fontsize=10
            )

    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)


x = np.arange(len(MODELS))

axes[2].bar(
    x - 0.2,
    [paired[m][0].mean() for m in MODELS],
    0.4,
    yerr=[
        paired[m][0].std(ddof=1) / np.sqrt(N_SPLITS)
        for m in MODELS
    ],
    capsize=4,
    color="steelblue",
    label="F1"
)

axes[2].bar(
    x + 0.2,
    [paired[m][1].mean() for m in MODELS],
    0.4,
    yerr=[
        paired[m][1].std(ddof=1) / np.sqrt(N_SPLITS)
        for m in MODELS
    ],
    capsize=4,
    color="seagreen",
    label="AUC"
)

axes[2].axhline(0, color="black", linewidth=0.8)

axes[2].set_xticks(x)

axes[2].set_xticklabels(
    [m.replace(" (k=5)", "") for m in MODELS],
    rotation=15
)

axes[2].set_ylabel("tf-idf minus raw counts")

axes[2].set_title(
    "What tf-idf adds, per model "
    "(error bars: standard error)"
)

axes[2].legend()

plt.suptitle(
    "Day 41: Bag-of-Words vs TF-IDF on SMS Spam"
)

plt.tight_layout()

output_path = os.path.join(
    HERE,
    "day41_bow_vs_tfidf.png"
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

print(f"\nPlot saved successfully: {output_path}")

plt.show()
