import sys
import os
import importlib.util
import numpy as np
import matplotlib.pyplot as plt

# allow importing utils/ from parent folder
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.encoding import OrdinalEncoder, OneHotEncoder, TargetEncoder
from utils.metrics import mse
from utils.preprocessing import train_test_split


def load_class(folder, class_name):
    """Loads a class from another day's algorithm.py by exact path (avoids name collisions)."""
    path = os.path.join(os.path.dirname(__file__), "..", folder, "algorithm.py")
    spec = importlib.util.spec_from_file_location(folder, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)


LinearRegressionScratch = load_class("day01_linear_regression", "LinearRegressionScratch")
DecisionTreeRegressorScratch = load_class("day21_decision_tree_regression", "DecisionTreeRegressorScratch")


# =====================================================================
# 1. Data with a known structure
# =====================================================================
rng = np.random.default_rng(42)
n = 1200

size_effect = {"small": 0.0, "medium": 2.0, "large": 4.0}   # real order, linear effect
city_names = [f"city_{i:02d}" for i in range(12)]
city_effect = rng.normal(0, 3, size=12)                      # unordered: random effect per city
user_names = [f"user_{i:03d}" for i in range(300)]           # pure noise: NO effect on y

sizes = rng.choice(["small", "medium", "large"], n)
city_idx = rng.integers(0, 12, n)
cities = np.array(city_names)[city_idx]
users = rng.choice(user_names, n)

y = 10 + np.array([size_effect[s] for s in sizes]) + city_effect[city_idx] + rng.normal(0, 1.0, n)

cats = np.column_stack([sizes, cities, users])   # columns: size, city, user_id (all strings)
train_cat, test_cat, y_train, y_test = train_test_split(cats, y, test_size=0.3, random_state=42)
y_train = y_train.astype(float)
y_test = y_test.astype(float)

noise_floor = 1.0  # the noise we added has standard deviation 1, so no model can beat MSE of about 1
print(f"Train: {len(y_train)}, Test: {len(y_test)}")
print(f"Noise floor (best achievable test MSE): about {noise_floor:.2f}")
print(f"Baseline of always predicting the training mean: test MSE = {np.mean((y_test - y_train.mean()) ** 2):.2f}")

# size is encoded the same way everywhere: ordinal, with its true order
size_enc = OrdinalEncoder(categories=["small", "medium", "large"]).fit(train_cat[:, 0])
size_tr = size_enc.transform(train_cat[:, 0])[:, None].astype(float)
size_te = size_enc.transform(test_cat[:, 0])[:, None].astype(float)


def encode_city(mode):
    c_tr, c_te = train_cat[:, 1], test_cat[:, 1]
    if mode == "ordinal":
        enc = OrdinalEncoder().fit(c_tr)
        return enc.transform(c_tr)[:, None].astype(float), enc.transform(c_te)[:, None].astype(float)
    if mode == "onehot":
        enc = OneHotEncoder(drop_first=True).fit(c_tr)
        return enc.transform(c_tr), enc.transform(c_te)
    if mode == "target":
        enc = TargetEncoder(smoothing=5.0, n_splits=5, random_state=0)
        tr = enc.fit_transform(c_tr, y_train)[:, None]   # out-of-fold for training rows
        return tr, enc.transform(c_te)[:, None]


def encode_user(mode):
    u_tr, u_te = train_cat[:, 2], test_cat[:, 2]
    if mode == "none":
        return np.empty((len(u_tr), 0)), np.empty((len(u_te), 0))
    if mode in ("leaky_0", "leaky_10"):
        smoothing = 0.0 if mode == "leaky_0" else 10.0
        enc = TargetEncoder(smoothing=smoothing).fit(u_tr, y_train)
        # LEAKY on purpose: the training rows are encoded with statistics that include their own targets
        return enc.transform(u_tr)[:, None], enc.transform(u_te)[:, None]
    if mode == "oof_10":
        enc = TargetEncoder(smoothing=10.0, n_splits=5, random_state=0)
        tr = enc.fit_transform(u_tr, y_train)[:, None]
        return tr, enc.transform(u_te)[:, None]
    if mode == "onehot":
        enc = OneHotEncoder().fit(u_tr)
        return enc.transform(u_tr), enc.transform(u_te)


def fit_eval(model, X_tr, X_te):
    model.fit(X_tr, y_train)
    return mse(y_train, model.predict(X_tr)), mse(y_test, model.predict(X_te))


# =====================================================================
# 2. PART A: encoding the unordered `city` feature
# =====================================================================
print("\n===== Part A: Encoding `city` (12 unordered categories) =====")
print(f"{'encoding':<12}{'columns':<9}{'Linear Reg test MSE':<22}{'Tree test MSE':<15}")

city_modes = ["ordinal", "onehot", "target"]
linear_mses, tree_mses = [], []
for mode in city_modes:
    c_tr, c_te = encode_city(mode)
    X_tr = np.hstack([size_tr, c_tr])
    X_te = np.hstack([size_te, c_te])

    _, lin_test = fit_eval(LinearRegressionScratch(), X_tr, X_te)
    _, tree_test = fit_eval(DecisionTreeRegressorScratch(max_depth=6), X_tr, X_te)
    linear_mses.append(lin_test)
    tree_mses.append(tree_test)
    print(f"{mode:<12}{c_tr.shape[1]:<9}{lin_test:<22.3f}{tree_test:<15.3f}")

print("Ordinal codes invent an order for the cities, which a linear model cannot undo.")
print("One-hot and target encoding both reach roughly the noise floor with the linear model.")

full_onehot = OneHotEncoder().fit_transform(train_cat[:, 1])
print(f"\nFull one-hot rows always sum to 1 (collinear with the bias term): {np.allclose(full_onehot.sum(axis=1), 1.0)}")
print("That is why drop_first=True is used for linear models.")

# =====================================================================
# 3. PART B: the useless `user_id` feature and target leakage
# =====================================================================
print("\n===== Part B: Encoding `user_id` (300 categories, ZERO real signal) =====")
print(f"Features always include size (ordinal) and city (target-encoded). The honest test MSE floor is about {noise_floor:.2f}.")
print(f"{'user_id strategy':<34}{'columns':<9}{'train MSE':<11}{'test MSE':<10}")

c_tr_best, c_te_best = encode_city("target")
user_modes = [
    ("none", "no user_id feature (honest)"),
    ("leaky_0", "leaky target enc, smoothing=0"),
    ("leaky_10", "leaky target enc, smoothing=10"),
    ("oof_10", "out-of-fold target enc, smoothing=10"),
    ("onehot", "one-hot (one column per user)"),
]

train_mses, test_mses, labels = [], [], []
for mode, label in user_modes:
    u_tr, u_te = encode_user(mode)
    X_tr = np.hstack([size_tr, c_tr_best, u_tr])
    X_te = np.hstack([size_te, c_te_best, u_te])
    tr_mse, te_mse = fit_eval(LinearRegressionScratch(), X_tr, X_te)
    train_mses.append(tr_mse)
    test_mses.append(te_mse)
    labels.append(label)
    print(f"{label:<34}{u_tr.shape[1]:<9}{tr_mse:<11.3f}{te_mse:<10.3f}")

print("\nA gap between train MSE and test MSE means the model learned something that does not generalize.")
print("The leaky encodings (and the 300-column one-hot) look better on training data and worse on new data.")
print("Out-of-fold encoding keeps train and test honest, so the useless feature cannot fool the model.")

# =====================================================================
# PLOTS
# =====================================================================
# ---- Plot 1: city encodings ----
x_pos = np.arange(len(city_modes))
width = 0.38
plt.figure(figsize=(8, 5))
plt.bar(x_pos - width / 2, linear_mses, width, label="Linear Regression (Day 1)", color="steelblue")
plt.bar(x_pos + width / 2, tree_mses, width, label="Regression Tree (Day 21)", color="darkorange")
plt.axhline(noise_floor, color="green", linestyle="--", label="Noise floor")
plt.xticks(x_pos, ["ordinal", "one-hot", "target"])
plt.ylabel("Test MSE (lower is better)")
plt.title("Day 29: Encoding an Unordered Category (city)")
plt.legend()
plt.tight_layout()
plt.savefig("day29_city_encodings.png")
plt.show()

# ---- Plot 2: leakage experiment ----
x_pos = np.arange(len(labels))
short_labels = ["no user_id", "leaky\n(smooth=0)", "leaky\n(smooth=10)", "out-of-fold\n(smooth=10)", "one-hot\n(300 cols)"]
plt.figure(figsize=(10, 5))
plt.bar(x_pos - width / 2, train_mses, width, label="Train MSE", color="salmon")
plt.bar(x_pos + width / 2, test_mses, width, label="Test MSE", color="seagreen")
plt.axhline(noise_floor, color="black", linestyle="--", label="Noise floor")
plt.xticks(x_pos, short_labels)
plt.ylabel("MSE (lower is better)")
plt.title("Day 29: A Useless Feature (user_id) - Leakage vs Honest Encoding")
plt.legend()
plt.tight_layout()
plt.savefig("day29_leakage_experiment.png")
plt.show()