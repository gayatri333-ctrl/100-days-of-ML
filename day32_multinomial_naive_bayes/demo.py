import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer as SklearnCountVectorizer
from sklearn.naive_bayes import MultinomialNB

from algorithm import CountVectorizerScratch, MultinomialNaiveBayesScratch

# allow importing utils/ from parent folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.metrics import accuracy, confusion_matrix_multiclass, precision_recall_f1_multiclass
from utils.preprocessing import train_test_split


# =====================================================================
# A small hand-written corpus: 24 sentences per topic. Some words are ambiguous on
# purpose ("game", "run", "update"), so the classifier has real work to do.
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
train_texts, test_texts, y_train, y_test = train_test_split(np.array(texts), y, test_size=0.3, random_state=42)
train_texts, test_texts = train_texts.tolist(), test_texts.tolist()
print(f"Documents: {len(texts)} (train {len(train_texts)}, test {len(test_texts)}), classes: {label_names}")

# =====================================================================
# PART 0: What a count matrix looks like
# =====================================================================
demo_docs = ["the cat sat on the mat", "the dog sat"]
demo_vec = CountVectorizerScratch().fit(demo_docs)
print("\n===== Part 0: Bag of words =====")
print("Vocabulary:", demo_vec.get_feature_names())
print(demo_vec.transform(demo_docs).astype(int))
print("(each row is a document, each column a word, each cell a count; word order is thrown away)")

# =====================================================================
# PART 1: Does my vectorizer match sklearn's?
# =====================================================================
vec = CountVectorizerScratch().fit(train_texts)
X_train = vec.transform(train_texts)
X_test = vec.transform(test_texts)
words = np.array(vec.get_feature_names())

sk_vec = SklearnCountVectorizer().fit(train_texts)
same_vocab = list(sk_vec.get_feature_names_out()) == vec.get_feature_names()
same_counts = np.array_equal(sk_vec.transform(test_texts).toarray(), X_test)

print("\n===== Part 1: Vectorizer check against sklearn's CountVectorizer =====")
print(f"Vocabulary size: {len(words)}")
print(f"Same vocabulary: {same_vocab}")
print(f"Same count matrix on the test documents: {same_counts}")

# =====================================================================
# PART 2: Does my classifier match sklearn's MultinomialNB?
# =====================================================================
mine = MultinomialNaiveBayesScratch(alpha=1.0).fit(X_train, y_train)
sk = MultinomialNB(alpha=1.0).fit(X_train, y_train)

print("\n===== Part 2: Classifier check against sklearn's MultinomialNB =====")
print(f"class_log_prior_ match:   {np.allclose(mine.class_log_prior_, sk.class_log_prior_)}")
print(f"feature_log_prob_ match:  {np.allclose(mine.feature_log_prob_, sk.feature_log_prob_)}")
print(f"Largest difference in predicted probabilities: {np.max(np.abs(mine.predict_proba(X_test) - sk.predict_proba(X_test))):.2e}")

# =====================================================================
# PART 3: Held-out performance
# =====================================================================
preds = mine.predict(X_test)
cm = confusion_matrix_multiclass(y_test, preds, n_classes=3)
p, r, f1 = precision_recall_f1_multiclass(y_test, preds, average="macro")

print("\n===== Part 3: Performance on unseen sentences =====")
print(f"Test accuracy: {accuracy(y_test, preds):.4f}   (sklearn: {accuracy(y_test, sk.predict(X_test)):.4f})")
print(f"Macro precision {p:.3f} | recall {r:.3f} | F1 {f1:.3f}")
print("\nConfusion matrix (rows = true class, columns = predicted class):")
print(f"{'':<10}" + "".join(f"{n:<9}" for n in label_names))
for i, name in enumerate(label_names):
    print(f"{name:<10}" + "".join(f"{cm[i, j]:<9}" for j in range(3)))
print(f"(only {len(y_test)} test sentences, so one mistake moves accuracy by about {100 / len(y_test):.1f} points)")

# =====================================================================
# PART 4: What did it learn? Most probable vs most distinctive words
# =====================================================================
flp = mine.feature_log_prob_
print("\n===== Part 4: Words per class =====")
print("Most PROBABLE words (mostly filler like 'the' and 'and', which is why stop words get removed in Day 39):")
for c, name in enumerate(label_names):
    top = np.argsort(-flp[c])[:8]
    print(f"  {name:<9}{', '.join(words[top])}")

print("\nMost DISTINCTIVE words (log probability in this class minus the average of the other classes):")
distinct = {}
for c, name in enumerate(label_names):
    others = [k for k in range(3) if k != c]
    score = flp[c] - flp[others].mean(axis=0)
    top = np.argsort(-score)[:8]
    distinct[c] = (top, score[top])
    print(f"  {name:<9}{', '.join(words[top])}")

# =====================================================================
# PART 5: Predictions on brand-new sentences
# =====================================================================
new_docs = [
    "The goalkeeper saved the penalty in the final match",
    "My laptop crashed after the software update",
    "Bake the bread and serve it with butter",
    "The game was great but the app crashed",
    "Run the code on the server before the race",
    "xyzzy plugh",
]
Xn = vec.transform(new_docs)
proba = mine.predict_proba(Xn)

print("\n===== Part 5: New sentences =====")
for doc, p_row, counts in zip(new_docs, proba, Xn):
    best = int(np.argmax(p_row))
    shown = ", ".join(f"{label_names[k]} {p_row[k]:.2f}" for k in range(3))
    print(f"{doc!r}")
    print(f"    known words: {int(counts.sum())} -> {label_names[best]}   ({shown})")
print("('xyzzy plugh' has no known words, so the probabilities are just the class priors.)")

# =====================================================================
# PART 6: Why? The evidence word by word
# =====================================================================
def explain(doc):
    x = vec.transform([doc])[0]
    jll = mine._joint_log_likelihood(x[None, :])[0]
    order = np.argsort(-jll)
    win, second = order[0], order[1]
    print(f"\nWhy {doc!r}?")
    for k in order:
        print(f"    {label_names[k]:<9} log score = {jll[k]:.2f}")
    delta = x * (flp[win] - flp[second])
    present = np.where(x > 0)[0]
    present = present[np.argsort(-np.abs(delta[present]))][:6]
    print(f"    Evidence, {label_names[win]} vs {label_names[second]} (positive favors {label_names[win]}):")
    for j in present:
        print(f"        {words[j]:<12} count {int(x[j])}   effect {delta[j]:+.2f}")


print("\n===== Part 6: Explaining predictions =====")
explain("The game was great but the app crashed")
explain("Run the code on the server before the race")

# =====================================================================
# PART 7: What smoothing (alpha) does
# =====================================================================
print("\n===== Part 7: Effect of alpha (smoothing) =====")
alphas = [0, 0.01, 0.1, 1.0, 10.0, 100.0]
accs, confs, ruled_out = [], [], []
print(f"{'alpha':<9}{'accuracy':<11}{'docs where EVERY class was ruled out':<40}{'avg confidence':<15}")
for a in alphas:
    m = MultinomialNaiveBayesScratch(alpha=a).fit(X_train, y_train)
    jll = m._joint_log_likelihood(X_test)
    acc = accuracy(y_test, m.predict(X_test))
    n_out = int(np.sum(np.all(np.isneginf(jll), axis=1)))
    conf = float(np.mean(np.max(m.predict_proba(X_test), axis=1))) if a > 0 else np.nan
    accs.append(acc)
    confs.append(conf)
    ruled_out.append(n_out)
    conf_text = f"{conf:.3f}" if a > 0 else "n/a"
    print(f"{a:<9}{acc:<11.4f}{n_out:<40}{conf_text:<15}")
print("alpha=0: any word that a class never saw rules that class out completely; when every class is ruled out,")
print("         there is nothing left to compare and the prediction is meaningless.")
print("Large alpha: every class starts to look the same, so the model gets less and less confident.")

# =====================================================================
# PLOTS
# =====================================================================
# ---- Figure 1: the most distinctive words per class ----
colors = ["seagreen", "steelblue", "darkorange"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for c, ax in enumerate(axes):
    top_idx, top_scores = distinct[c]
    ax.barh(words[top_idx][::-1], top_scores[::-1], color=colors[c])
    ax.set_title(f"Most distinctive words: {label_names[c]}")
    ax.set_xlabel("log P(word | class) minus the average of the other classes")
plt.suptitle("Day 32: What Multinomial Naive Bayes Learned")
plt.tight_layout()
plt.savefig("day32_distinctive_words.png")
plt.show()

# ---- Figure 2: alpha sweep and confusion matrix ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
x_pos = np.arange(len(alphas))
axes[0].plot(x_pos, accs, marker="o", color="seagreen", label="Test accuracy")
axes[0].plot(x_pos, confs, marker="s", color="crimson", label="Average confidence")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels([str(a) for a in alphas])
axes[0].set_xlabel("alpha (smoothing)")
axes[0].set_ylim(0, 1.05)
axes[0].set_title("Smoothing: accuracy and confidence")
axes[0].legend()

axes[1].imshow(cm, cmap="Blues")
axes[1].set_xticks(range(3))
axes[1].set_yticks(range(3))
axes[1].set_xticklabels(label_names)
axes[1].set_yticklabels(label_names)
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("True")
axes[1].set_title("Confusion matrix (test sentences, alpha=1)")
for i in range(3):
    for j in range(3):
        axes[1].text(j, i, int(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)

plt.suptitle("Day 32: Multinomial Naive Bayes on a Small Text Corpus")
plt.tight_layout()
plt.savefig("day32_alpha_and_confusion.png")
plt.show()