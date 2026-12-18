import sys
import os
import importlib.util
import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import BernoulliNB

from algorithm import BernoulliNaiveBayesScratch

# allow importing utils/ from parent folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import accuracy
from utils.preprocessing import train_test_split


def load_attr(folder, name):
    """Loads a class from another day's algorithm.py by exact path (every day's file has the same name)."""
    path = os.path.join(os.path.dirname(__file__), "..", folder, "algorithm.py")
    spec = importlib.util.spec_from_file_location(folder, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


CountVectorizerScratch = load_attr("day32_multinomial_naive_bayes", "CountVectorizerScratch")
MultinomialNaiveBayesScratch = load_attr("day32_multinomial_naive_bayes", "MultinomialNaiveBayesScratch")

# =====================================================================
# The same 72-sentence corpus as Day 32
# =====================================================================
CORPUS = {
    "sports": [
        "The home team won the championship game after a late goal in extra time",
        "She trained for months and finally ran the marathon in under three hours",
        "The coach praised the defense after the team won its third game in a row",
        "He scored twice in the final and the crowd cheered as the match ended",
        "The tennis player served brilliantly and won the first set in a tiebreak",
        "Fans filled the stadium to watch the striker score in the cup final",
        "The pitcher threw a perfect game and the team celebrated on the field",
        "Our basketball team practices every evening to improve passing and shooting",
        "The cyclist led the race for most of the stage before the final sprint",
        "The referee blew the whistle and the players left the field for halftime",
        "She broke the swimming record at the national championship last night",
        "The quarterback threw two touchdown passes and the team won the season opener",
        "A strong defense and a fast offense helped the club reach the playoffs",
        "The goalkeeper saved a penalty and the team advanced to the next round",
        "He runs five miles every morning to prepare for the upcoming race",
        "The league announced the schedule for the new season and ticket prices",
        "The rookie hit a home run in the ninth inning to win the game",
        "Athletes from many countries gather every four years for the olympic games",
        "The boxer trained hard and won the title fight by a unanimous decision",
        "Their captain lifted the trophy as the crowd cheered in the stadium",
        "The team signed a new striker before the transfer window closed",
        "She won a gold medal in the sprint and set a new personal record",
        "The golf tournament ended with a playoff after both players tied the score",
        "Supporters sang loudly as the club played its first match of the season",
    ],
    "tech": [
        "The new phone has a faster processor and a better camera than last year",
        "Developers released an update that fixes a security bug in the software",
        "She wrote a program in python to analyze the data from the server",
        "The company launched a cloud service that stores files and backs up data",
        "Researchers trained a neural network to recognize images with high accuracy",
        "The laptop battery lasts all day and the screen is bright and sharp",
        "Hackers exploited a vulnerability and stole passwords from the database",
        "The startup built an app that uses machine learning to recommend music",
        "Update your browser to get the latest security patches and new features",
        "The video game runs smoothly on the new graphics card at high resolution",
        "Engineers deployed the code to the server and monitored the network traffic",
        "The operating system now supports faster wifi and better battery management",
        "A new chip design promises more computing power with lower energy use",
        "He installed the software and configured the router to improve the network",
        "The team released an open source library for processing large datasets",
        "Our website crashed because the server ran out of memory during the launch",
        "The tablet comes with a stylus and runs thousands of apps from the store",
        "Artificial intelligence is changing how engineers write and test software",
        "She backed up her files to the cloud before upgrading the computer",
        "The robot uses sensors and a camera to navigate around obstacles",
        "A faulty update caused the app to crash and users lost their data",
        "The company announced a new smartwatch with a heart rate sensor and gps",
        "Programmers debug the code by running tests and reading the error logs",
        "The new game console supports streaming and online multiplayer over the internet",
    ],
    "cooking": [
        "Preheat the oven and bake the cake until the top is golden brown",
        "Chop the onions and garlic then simmer them in olive oil with tomatoes",
        "The recipe calls for two cups of flour, sugar, butter and a pinch of salt",
        "Stir the soup slowly and season it with pepper and fresh herbs",
        "She marinated the chicken overnight and grilled it with lemon and spices",
        "Whisk the eggs and milk then pour the batter into the hot pan",
        "Boil the pasta until tender and toss it with garlic and parmesan cheese",
        "The bread dough needs to rise for an hour before you bake it",
        "Roast the vegetables with olive oil and serve them with warm rice",
        "Add a spoonful of honey to the sauce and let it simmer gently",
        "Fresh basil and mozzarella make this tomato salad taste wonderful",
        "He fried the fish in butter and served it with potatoes and lemon",
        "Mix the chocolate and cream then chill the dessert for several hours",
        "Slice the apples and sprinkle cinnamon before baking the pie in the oven",
        "The curry simmers with coconut milk, ginger and plenty of spices",
        "Knead the dough, let it rest, then roll it out for the pizza",
        "Taste the sauce and add more salt or sugar until it is balanced",
        "Grill the steak for four minutes on each side and let it rest",
        "This easy recipe makes a creamy soup with potatoes, leeks and cream",
        "Beat the butter and sugar together until the mixture is light and fluffy",
        "She sauteed mushrooms in a hot pan and added them to the omelette",
        "Stew the beef slowly with carrots, onions and red wine for hours",
        "Cook the rice with a little salt and fluff it with a fork",
        "Our favorite dessert is a warm chocolate cake served with vanilla ice cream",
    ],
}
label_names = ["sports", "tech", "cooking"]

texts, labels = [], []
for label, name in enumerate(label_names):
    for sentence in CORPUS[name]:
        texts.append(sentence)
        labels.append(label)
y = np.array(labels)

# Same split as Day 32, so the vocabulary and test sentences are identical
train_texts, test_texts, y_train, y_test = train_test_split(np.array(texts), y, test_size=0.3, random_state=42)
train_texts, test_texts = train_texts.tolist(), test_texts.tolist()

vec = CountVectorizerScratch().fit(train_texts)
X_train, X_test = vec.transform(train_texts), vec.transform(test_texts)
words = np.array(vec.get_feature_names())

bnb = BernoulliNaiveBayesScratch(alpha=1.0).fit(X_train, y_train)
mnb = MultinomialNaiveBayesScratch(alpha=1.0).fit(X_train, y_train)

# =====================================================================
# PART 1: Check against sklearn's BernoulliNB
# =====================================================================
sk = BernoulliNB(alpha=1.0).fit(X_train, y_train)   # sklearn binarizes at 0.0 by default, like mine

print(f"Vocabulary: {len(words)} words, train sentences: {len(train_texts)}, test sentences: {len(test_texts)}")
print("\n===== Part 1: Check against sklearn's BernoulliNB =====")
print(f"class_log_prior_ match:  {np.allclose(bnb.class_log_prior_, sk.class_log_prior_)}")
print(f"feature_log_prob_ match: {np.allclose(bnb.feature_log_prob_, sk.feature_log_prob_)}")
print(f"Largest difference in predicted probabilities: {np.max(np.abs(bnb.predict_proba(X_test) - sk.predict_proba(X_test))):.2e}")

# =====================================================================
# PART 2: Bernoulli vs Multinomial on the same sentences
# =====================================================================
print("\n===== Part 2: Bernoulli vs Multinomial (test accuracy) =====")
print(f"Multinomial (Day 32): {accuracy(y_test, mnb.predict(X_test)):.4f}")
print(f"Bernoulli   (today):  {accuracy(y_test, bnb.predict(X_test)):.4f}   (sklearn: {accuracy(y_test, sk.predict(X_test)):.4f})")
print(f"(only {len(y_test)} test sentences, so one mistake moves accuracy by about {100 / len(y_test):.1f} points)")

new_docs = [
    "The goalkeeper saved the penalty in the final match",
    "My laptop crashed after the software update",
    "Bake the bread and serve it with butter",
    "The game was great but the app crashed",
    "Run the code on the server before the race",
    "xyzzy plugh",
]
Xn = vec.transform(new_docs)
p_m, p_b = mnb.predict_proba(Xn), bnb.predict_proba(Xn)

print("\nNew sentences (probabilities in the order sports / tech / cooking):")
for doc, pm, pb in zip(new_docs, p_m, p_b):
    print(f"{doc!r}")
    print(f"    Multinomial -> {label_names[int(np.argmax(pm))]:<8} {np.round(pm, 2)}")
    print(f"    Bernoulli   -> {label_names[int(np.argmax(pb))]:<8} {np.round(pb, 2)}")
print("With no known words, Multinomial returns the priors; Bernoulli still has an opinion, because it scores every absent word.")

# =====================================================================
# PART 3: Where does a Bernoulli score come from?
# =====================================================================
print("\n===== Part 3: Anatomy of one Bernoulli score =====")
doc = "The goalkeeper saved the penalty in the final match"
x = vec.transform([doc])[0]
xb = (x > 0).astype(float)

prior = bnb.class_log_prior_
present = bnb.feature_log_prob_ @ xb                 # words that ARE in the document
absent = bnb.neg_feature_log_prob_ @ (1.0 - xb)      # words that are NOT in the document
total = prior + present + absent
matches = np.allclose(total, bnb._joint_log_likelihood(x[None, :])[0])

print(f"{doc!r}: {int(xb.sum())} of {len(words)} vocabulary words are present, {len(words) - int(xb.sum())} are absent")
print(f"Decomposition reproduces the model's scores: {matches}")
print(f"{'class':<10}{'log prior':<12}{'present words':<16}{'absent words':<15}{'total':<10}")
for k, name in enumerate(label_names):
    print(f"{name:<10}{prior[k]:<12.2f}{present[k]:<16.2f}{absent[k]:<15.2f}{total[k]:<10.2f}")

order = np.argsort(-total)
win, second = order[0], order[1]
delta_absent = (1.0 - xb) * (bnb.neg_feature_log_prob_[win] - bnb.neg_feature_log_prob_[second])
top_absent = np.argsort(-np.abs(delta_absent))[:5]
print(f"\nAbsent words that mattered most, {label_names[win]} vs {label_names[second]} (positive favors {label_names[win]}):")
for j in top_absent:
    print(f"    '{words[j]}' is missing   effect {delta_absent[j]:+.2f}")

# =====================================================================
# PART 4: Does document length change which model is better?
# =====================================================================
print("\n===== Part 4: Document length (15 random splits per row) =====")
print("Each document is L random sentences from ONE class. Sentences are split into train and test pools first,")
print("so no test sentence ever appears in training. Accuracy is averaged over 15 different splits.")

LENGTHS = [1, 2, 3, 5]
N_SPLITS = 15
TRAIN_POOL = 17     # of 24 sentences per class; the other 7 are the test pool


def make_docs(pools, n_docs, length, rng):
    docs, doc_labels = [], []
    for c, pool in enumerate(pools):
        for _ in range(n_docs):
            picks = rng.choice(len(pool), size=length, replace=False)
            docs.append(" ".join(pool[i] for i in picks))
            doc_labels.append(c)
    return docs, np.array(doc_labels)


results = {L: {"mnb": [], "bnb": []} for L in LENGTHS}
for seed in range(N_SPLITS):
    rng = np.random.default_rng(seed)
    train_pools, test_pools = [], []
    for name in label_names:
        sentences = CORPUS[name]
        order = rng.permutation(len(sentences))
        train_pools.append([sentences[i] for i in order[:TRAIN_POOL]])
        test_pools.append([sentences[i] for i in order[TRAIN_POOL:]])

    for L in LENGTHS:
        tr_docs, tr_y = make_docs(train_pools, 80, L, rng)
        te_docs, te_y = make_docs(test_pools, 40, L, rng)
        v = CountVectorizerScratch().fit(tr_docs)
        Xa, Xv = v.transform(tr_docs), v.transform(te_docs)
        m = MultinomialNaiveBayesScratch(alpha=1.0).fit(Xa, tr_y)
        b = BernoulliNaiveBayesScratch(alpha=1.0).fit(Xa, tr_y)
        results[L]["mnb"].append(accuracy(te_y, m.predict(Xv)))
        results[L]["bnb"].append(accuracy(te_y, b.predict(Xv)))

print(f"{'sentences per doc':<20}{'Multinomial':<20}{'Bernoulli':<20}{'Bernoulli minus Multinomial':<28}")
mnb_means, mnb_stds, bnb_means, bnb_stds = [], [], [], []
for L in LENGTHS:
    m_acc, b_acc = np.array(results[L]["mnb"]), np.array(results[L]["bnb"])
    mnb_means.append(m_acc.mean()); mnb_stds.append(m_acc.std())
    bnb_means.append(b_acc.mean()); bnb_stds.append(b_acc.std())
    print(f"{L:<20}{m_acc.mean():.3f} +/- {m_acc.std():.3f}   {b_acc.mean():.3f} +/- {b_acc.std():.3f}   {(b_acc - m_acc).mean():+.3f}")
print("Read the last column as a measurement, not a rule: it depends on this corpus, which is tiny and hand-written.")

# =====================================================================
# PART 5: Smoothing
# =====================================================================
print("\n===== Part 5: Effect of alpha on Bernoulli Naive Bayes =====")
alphas = [0.001, 0.01, 0.1, 1.0, 10.0]
accs, confs = [], []
print(f"{'alpha':<9}{'accuracy':<11}{'avg confidence':<15}")
for a in alphas:
    m = BernoulliNaiveBayesScratch(alpha=a).fit(X_train, y_train)
    acc = accuracy(y_test, m.predict(X_test))
    conf = float(np.mean(np.max(m.predict_proba(X_test), axis=1)))
    accs.append(acc)
    confs.append(conf)
    print(f"{a:<9}{acc:<11.4f}{conf:<15.3f}")
print("Tiny alpha trusts a handful of training sentences completely; large alpha pulls every theta toward 0.5.")

# =====================================================================
# PLOTS
# =====================================================================
# ---- Figure 1: accuracy vs document length ----
plt.figure(figsize=(8, 5))
plt.errorbar(LENGTHS, mnb_means, yerr=mnb_stds, marker="o", capsize=4, color="seagreen", label="Multinomial NB (Day 32)")
plt.errorbar(LENGTHS, bnb_means, yerr=bnb_stds, marker="s", capsize=4, color="crimson", label="Bernoulli NB (today)")
plt.xlabel("Sentences per document")
plt.xticks(LENGTHS)
plt.ylabel("Test accuracy (mean +/- std over 15 splits)")
plt.title("Day 33: Bernoulli vs Multinomial as Documents Get Longer")
plt.legend()
plt.tight_layout()
plt.savefig("day33_document_length.png")
plt.show()

# ---- Figure 2: anatomy of a Bernoulli score, and the alpha sweep ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
x_pos = np.arange(3)
width = 0.26
axes[0].bar(x_pos - width, prior, width, label="log prior", color="gray")
axes[0].bar(x_pos, present, width, label="present words", color="steelblue")
axes[0].bar(x_pos + width, absent, width, label="absent words", color="darkorange")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(label_names)
axes[0].set_ylabel("Contribution to the log score")
axes[0].set_title(f"Where the score comes from:\n'{doc}'", fontsize=10)
axes[0].legend()

a_pos = np.arange(len(alphas))
axes[1].plot(a_pos, accs, marker="o", color="seagreen", label="Test accuracy")
axes[1].plot(a_pos, confs, marker="s", color="crimson", label="Average confidence")
axes[1].set_xticks(a_pos)
axes[1].set_xticklabels([str(a) for a in alphas])
axes[1].set_xlabel("alpha (smoothing)")
axes[1].set_ylim(0, 1.05)
axes[1].set_title("Smoothing: accuracy and confidence")
axes[1].legend()

plt.suptitle("Day 33: Inside Bernoulli Naive Bayes")
plt.tight_layout()
plt.savefig("day33_anatomy_and_alpha.png")
plt.show()