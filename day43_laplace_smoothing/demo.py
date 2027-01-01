
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from algorithm import SmoothedNGramModel, tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(HERE)

csv_path = os.path.join(
    BASE_DIR,
    "day40_spam_classifier_naive_bayes_tfidf",
    "sms.tsv"
)

if not os.path.exists(csv_path):
    raise SystemExit(
        f"Dataset not found: {csv_path}\n"
        "Check that Day 40 folder contains sms.tsv."
    )

df = pd.read_csv(
    csv_path,
    sep="\t",
    header=None,
    names=["label", "message"]
).drop_duplicates("message")

ham = [
    s for s in (tokenize(m) for m in df[df.label == "ham"].message)
    if len(s) >= 3
]

order = np.random.default_rng(0).permutation(len(ham))

a = int(0.7 * len(ham))
b = int(0.8 * len(ham))

train = [ham[i] for i in order[:a]]
dev = [ham[i] for i in order[a:b]]
test = [ham[i] for i in order[b:]]

MIN_COUNT = 2

print(
    f"Text messages: {len(train)} train, "
    f"{len(dev)} development, {len(test)} test"
)

# Part 1: Add-k smoothing

K_GRID = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]

addk = {
    n: SmoothedNGramModel(
        n=n,
        min_count=MIN_COUNT,
        method="add_k"
    ).fit(train)
    for n in (2, 3)
}

dev_ppl = {n: [] for n in addk}

for n, m in addk.items():
    for k in K_GRID:
        m.k = k
        dev_ppl[n].append(m.perplexity(dev))

best_k = {
    n: K_GRID[int(np.argmin(dev_ppl[n]))]
    for n in addk
}

print("\n===== Part 1: Add-k smoothing =====")
print(f"{'k':<9}{'bigram':<14}{'trigram':<14}")

for i, k in enumerate(K_GRID):
    print(
        f"{k:<9g}{dev_ppl[2][i]:<14.1f}"
        f"{dev_ppl[3][i]:<14.1f}"
        + ("   <- Laplace smoothing" if k == 1.0 else "")
    )

print(
    f"Best k: bigram {best_k[2]}, "
    f"trigram {best_k[3]}"
)

V = addk[3].V

print(f"\nVocabulary size: {V}")

print(
    f"\n{'context':<16}"
    f"{'times seen':<12}"
    f"{'distinct followers':<20}"
    f"{'unseen mass k=1':<20}"
    f"{'best k mass':<12}"
)

tri = addk[3].models[3]

for ctx in [
    ("see", "you"),
    ("i", "will"),
    ("thank", "you"),
    ("how", "are")
]:
    total = tri.context_totals.get(ctx, 0)

    if total:
        d = len(tri.counts[ctx])

        mass = lambda k: k * (V - d) / (total + k * V)

        print(
            f"{' '.join(ctx):<16}"
            f"{total:<12}"
            f"{d:<20}"
            f"{mass(1.0):<20.1%}"
            f"{mass(best_k[3]):<12.1%}"
        )

# Part 2: Interpolation using EM

interp = {}

for n in (2, 3, 4):
    m = SmoothedNGramModel(
        n=n,
        min_count=MIN_COUNT,
        method="interpolated"
    ).fit(train)

    before = m.perplexity(dev)
    m.fit_interpolation_weights(dev)

    interp[n] = (m, before)

print("\n===== Part 2: Interpolated models =====")

print(
    f"{'model':<22}"
    f"{'weights':<52}"
    f"{'dev perplexity: before -> after'}"
)

for n, (m, before) in interp.items():
    print(
        f"{'up to ' + str(n) + '-grams':<22}"
        f"{str(np.round(m.lambdas, 3)):<52}"
        f"{before:.1f} -> {m.perplexity(dev):.1f}"
    )

ll, lam_hist = interp[3][0].em_history_

print(
    f"\nEM log-likelihood per token: "
    f"{ll[0]:.4f} -> {ll[-1]:.4f}"
)

print(
    "Likelihood never decreased:",
    bool(np.all(np.diff(ll) >= -1e-12))
)

# Part 3: Test evaluation

rows = []

rows.append((
    "unigram, raw counts",
    SmoothedNGramModel(
        n=1,
        min_count=MIN_COUNT,
        method="mle"
    ).fit(train)
))

for n in (2, 3):
    rows.append((
        f"{n}-gram, raw counts (Day 42)",
        SmoothedNGramModel(
            n=n,
            min_count=MIN_COUNT,
            method="mle"
        ).fit(train)
    ))

for n in (2, 3):
    m1 = SmoothedNGramModel(
        n=n,
        min_count=MIN_COUNT,
        method="add_k",
        k=1.0
    ).fit(train)

    rows.append((f"{n}-gram, Laplace (k=1)", m1))

    mb = SmoothedNGramModel(
        n=n,
        min_count=MIN_COUNT,
        method="add_k",
        k=best_k[n]
    ).fit(train)

    rows.append((f"{n}-gram, add-{best_k[n]}", mb))

for n in (2, 3, 4):
    rows.append((
        f"interpolated, up to {n}-grams",
        interp[n][0]
    ))

test_ppl = {
    name: m.perplexity(test)
    for name, m in rows
}

print("\n===== Part 3: Test perplexity =====")

for name, p in test_ppl.items():
    print(
        f"{name:<34}"
        f"{'infinite' if np.isinf(p) else f'{p:.1f}'}"
    )

finite = {
    k: v for k, v in test_ppl.items()
    if np.isfinite(v)
}

if finite:
    best_model = min(finite, key=finite.get)
    print(f"\nBest: {best_model} ({finite[best_model]:.1f})")

# Part 4: Sanity check and text generation

worst = 0.0

for m in [addk[3], interp[3][0]]:
    for ctx in [
        ["see", "you"],
        ["i", "will"],
        ["zzzz", "qqqq"],
        []
    ]:
        context = ctx[-2:] if ctx else ["<s>", "<s>"]

        worst = max(
            worst,
            abs(m.distribution(context).sum() - 1.0)
        )

print(
    f"\nSanity check: maximum probability sum error = {worst:.1e}"
)

lap = SmoothedNGramModel(
    n=3,
    min_count=MIN_COUNT,
    method="add_k",
    k=1.0
).fit(train)

print("\n===== Part 4: Generated messages =====")

print("Trigram with Laplace smoothing:")

for s in range(3):
    print("   ", " ".join(lap.generate(random_state=s)))

print("\nInterpolated model:")

for s in range(3):
    print("   ", " ".join(interp[3][0].generate(random_state=s)))

# Part 5: Plots

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for n, color in [(2, "steelblue"), (3, "crimson")]:
    axes[0].semilogx(
        K_GRID,
        dev_ppl[n],
        marker="o",
        color=color,
        label=f"{n}-gram"
    )

    axes[0].scatter(
        [best_k[n]],
        [min(dev_ppl[n])],
        color=color,
        s=160,
        marker="*",
        zorder=5
    )

axes[0].axvline(1.0, color="gray", linestyle="--")
axes[0].set_xlabel("k (added count)")
axes[0].set_ylabel("Development perplexity")
axes[0].set_title("Choosing k")
axes[0].legend()

names = ["uniform", "unigram", "bigram", "trigram"]

for j in range(4):
    axes[1].plot(lam_hist[:, j], label=names[j])

axes[1].set_xlabel("EM round")
axes[1].set_ylabel("Weight")
axes[1].set_title("EM learned weights")
axes[1].legend()

plot_items = [
    (k, v) for k, v in test_ppl.items()
    if np.isfinite(v)
]

axes[2].barh(
    [k for k, v in plot_items][::-1],
    [v for k, v in plot_items][::-1]
)

axes[2].set_xlabel("Test perplexity")
axes[2].set_title("Test model comparison")

plt.suptitle("Day 43: Smoothing N-gram Language Models")
plt.tight_layout()

plot_path = os.path.join(HERE, "day43_smoothing.png")
plt.savefig(plot_path)

print(f"\nPlot saved successfully: {plot_path}")

plt.show()
