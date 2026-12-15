import sys
import os
import time
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier as SklearnRF
from sklearn.ensemble import GradientBoostingClassifier as SklearnGB

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, ".."))
from utils.encoding import OneHotEncoder                                        # Day 29
from utils.metrics import accuracy, precision, recall, f1_score                  # Days 1 and 10
from utils.preprocessing import train_test_split, k_fold_split, StandardScaler   # Days 11 and 12


def load_attr(folder, name):
    """Loads a class or function from another day's algorithm.py by exact path."""
    path = os.path.join(HERE, "..", folder, "algorithm.py")
    spec = importlib.util.spec_from_file_location(folder, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


LogisticRegressionScratch = load_attr("day08_logistic_regression", "LogisticRegressionScratch")
KNNClassifierScratch = load_attr("day16_knn_classification", "KNNClassifierScratch")
AdaBoostScratch = load_attr("day24_adaboost", "AdaBoostScratch")
GradientBoostingClassifierScratch = load_attr("day26_gradient_boosting_classification", "GradientBoostingClassifierScratch")
XGBoostScratch = load_attr("day27_xgboost_style_tree", "XGBoostScratch")
GiniTreeWithImportance = load_attr("day28_feature_importance", "GiniTreeWithImportance")
RandomForestImportanceScratch = load_attr("day28_feature_importance", "RandomForestImportanceScratch")
permutation_importance = load_attr("day28_feature_importance", "permutation_importance")


# =====================================================================
# 1. Load the data and take a first look
# =====================================================================
csv_path = os.path.join(HERE, "titanic.csv")
if not os.path.exists(csv_path):
    raise SystemExit("titanic.csv not found in this folder - run get_data.py first")

df = pd.read_csv(csv_path)
required = {"Survived", "Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"}
missing_cols = required - set(df.columns)
if missing_cols:
    raise SystemExit(f"titanic.csv is missing expected columns: {sorted(missing_cols)}")

print("===== Quick look =====")
print(f"Passengers: {len(df)}, overall survival rate: {df['Survived'].mean():.3f}")
print("\nSurvival rate by Sex:")
print(df.groupby("Sex")["Survived"].mean().round(3).to_string())
print("\nSurvival rate by Pclass:")
print(df.groupby("Pclass")["Survived"].mean().round(3).to_string())


# =====================================================================
# 2. Feature engineering (stateless) and preprocessing (learned from TRAIN only)
# =====================================================================
TITLE_MAP = {"Mr": "Mr", "Mrs": "Mrs", "Mme": "Mrs", "Miss": "Miss", "Mlle": "Miss", "Ms": "Miss", "Master": "Master"}
NUMERIC_COLS = ["Pclass", "Sex", "Age", "AgeMissing", "SibSp", "Parch", "FamilySize", "IsAlone", "Fare_log", "HasCabin"]


def basic_columns(d):
    """Columns that need no fitting: they are computed row by row."""
    out = pd.DataFrame(index=d.index)
    out["Pclass"] = d["Pclass"].astype(float)
    out["Sex"] = (d["Sex"] == "female").astype(float)
    out["Age"] = d["Age"].astype(float)
    out["AgeMissing"] = d["Age"].isna().astype(float)
    out["SibSp"] = d["SibSp"].astype(float)
    out["Parch"] = d["Parch"].astype(float)
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1.0
    out["IsAlone"] = (out["FamilySize"] == 1.0).astype(float)
    out["Fare"] = d["Fare"].astype(float)
    out["HasCabin"] = d["Cabin"].notna().astype(float)
    # "Braund, Mr. Owen Harris" -> "Mr"; titles hint at sex, age (Master = boy) and marital status
    title = d["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    out["Title"] = title.map(TITLE_MAP).fillna("Rare")
    out["Embarked"] = d["Embarked"]
    return out


def build_features(train_df, other_df):
    """
    Turns raw passenger rows into a numeric matrix. Everything that is LEARNED
    (median ages, most common port, which categories exist) comes from train_df
    only, then is applied to other_df. This function is called once per CV fold,
    so a validation fold never influences the preprocessing of its own training data.
    """
    tr = basic_columns(train_df)
    ot = basic_columns(other_df)

    age_by_group = tr.groupby(["Pclass", "Sex"])["Age"].median().to_dict()
    overall_age = float(tr["Age"].median())
    fare_median = float(tr["Fare"].median())
    embarked_mode = tr["Embarked"].mode().iloc[0]

    def age_guess(p, s):
        v = age_by_group.get((p, s), overall_age)
        return overall_age if pd.isna(v) else v

    def fill(d):
        d = d.copy()
        guesses = pd.Series([age_guess(p, s) for p, s in zip(d["Pclass"], d["Sex"])], index=d.index)
        d["Age"] = d["Age"].fillna(guesses)
        d["Fare"] = d["Fare"].fillna(fare_median)
        d["Embarked"] = d["Embarked"].fillna(embarked_mode)
        d["Fare_log"] = np.log1p(d["Fare"])   # fares are very skewed; log1p helps scaled models
        return d

    tr, ot = fill(tr), fill(ot)

    emb_enc = OneHotEncoder().fit(tr["Embarked"].to_numpy())
    title_enc = OneHotEncoder().fit(tr["Title"].to_numpy())

    def assemble(d):
        return np.hstack([
            d[NUMERIC_COLS].to_numpy(dtype=float),
            emb_enc.transform(d["Embarked"].to_numpy()),
            title_enc.transform(d["Title"].to_numpy()),
        ])

    names = NUMERIC_COLS + emb_enc.get_feature_names("Embarked") + title_enc.get_feature_names("Title")
    return assemble(tr), assemble(ot), names


# =====================================================================
# 3. Split, and prepare cross-validation folds on the TRAINING part only
# =====================================================================
idx = np.arange(len(df))
train_idx, test_idx, _, _ = train_test_split(idx, idx, test_size=0.2, random_state=42)
train_df = df.iloc[train_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)
y_train = train_df["Survived"].to_numpy(dtype=int)
y_test = test_df["Survived"].to_numpy(dtype=int)

X_train, X_test, feature_names = build_features(train_df, test_df)
print(f"\nTrain: {len(y_train)} passengers, Test: {len(y_test)} passengers, Features: {len(feature_names)}")
print("Features:", feature_names)

N_SPLITS = 5
fold_idx = np.arange(len(train_df))
folds = []
for tr_i, va_i, _, _ in k_fold_split(fold_idx, fold_idx, n_splits=N_SPLITS, random_state=42):
    f_train, f_val = train_df.iloc[tr_i], train_df.iloc[va_i]
    Xf_tr, Xf_va, _ = build_features(f_train, f_val)   # preprocessing re-learned inside each fold
    folds.append((Xf_tr, f_train["Survived"].to_numpy(dtype=int), Xf_va, f_val["Survived"].to_numpy(dtype=int)))


# =====================================================================
# 4. Single decision tree: choose max_depth by cross-validation
# =====================================================================
print("\n===== Single decision tree: choosing max_depth by 5-fold CV =====")
depths = list(range(1, 9))
depth_cv, depth_train = [], []
for depth in depths:
    scores = []
    for Xa, ya, Xv, yv in folds:
        t = GiniTreeWithImportance(max_depth=depth, random_state=0)
        t.fit(Xa, ya)
        scores.append(accuracy(yv, t.predict(Xv)))
    full = GiniTreeWithImportance(max_depth=depth, random_state=0)
    full.fit(X_train, y_train)
    depth_cv.append(float(np.mean(scores)))
    depth_train.append(float(accuracy(y_train, full.predict(X_train))))
    print(f"max_depth={depth}   CV accuracy={depth_cv[-1]:.4f}   train accuracy={depth_train[-1]:.4f}")

best_depth = depths[int(np.argmax(depth_cv))]
print(f"Best depth by CV: {best_depth} (deeper trees keep improving on training data but stop helping on unseen data)")


# =====================================================================
# 5. Compare every model: 5-fold CV, then one look at the test set
# =====================================================================
class MajorityClass:
    """Baseline: always predict the most common class in the training data."""
    def fit(self, X, y):
        self.label = int(np.mean(y) > 0.5)
        return self

    def predict(self, X):
        return np.full(len(X), self.label)


class Scaled:
    """Wraps a model so features are standardized (Day 12), with statistics learned from training data only."""
    def __init__(self, model):
        self.model = model
        self.scaler = StandardScaler()

    def fit(self, X, y):
        self.model.fit(self.scaler.fit_transform(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))


RF_NAME = "Random Forest, 100 trees (Day 23/28)"
models = [
    ("Majority class (baseline)", lambda: MajorityClass()),
    ("Logistic Regression (Day 8)", lambda: Scaled(LogisticRegressionScratch(learning_rate=0.1, n_iterations=2000))),
    ("KNN, k=7 (Day 16)", lambda: Scaled(KNNClassifierScratch(k=7))),
    (f"Decision Tree, depth={best_depth} (Day 19)", lambda: GiniTreeWithImportance(max_depth=best_depth, random_state=0)),
    (RF_NAME, lambda: RandomForestImportanceScratch(n_trees=100, max_depth=6, max_features="sqrt", random_state=42)),
    ("AdaBoost, 50 stumps (Day 24)", lambda: AdaBoostScratch(n_estimators=50)),
    ("Gradient Boosting (Day 26)", lambda: GradientBoostingClassifierScratch(n_estimators=60, learning_rate=0.2, max_depth=2)),
    ("XGBoost-style (Day 27)", lambda: XGBoostScratch(n_estimators=100, learning_rate=0.1, max_depth=3,
                                                    reg_lambda=1.0, objective="binary:logistic")),
    ("[sklearn] Random Forest", lambda: SklearnRF(n_estimators=100, max_depth=6, random_state=42)),
    ("[sklearn] Gradient Boosting", lambda: SklearnGB(n_estimators=60, learning_rate=0.2, max_depth=2, random_state=42)),
]

print("\n===== Model comparison (this part takes a few minutes: ten models, each fit six times) =====")
rows = []
fitted = {}
for name, make in models:
    t0 = time.time()

    cv_scores = []
    for Xa, ya, Xv, yv in folds:
        m = make()
        m.fit(Xa, ya)
        cv_scores.append(accuracy(yv, m.predict(Xv)))
    cv_scores = np.array(cv_scores)

    final = make()
    final.fit(X_train, y_train)
    preds = final.predict(X_test)
    fitted[name] = final

    row = {
        "name": name,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "test_acc": float(accuracy(y_test, preds)),
        "prec": float(precision(y_test, preds)),
        "rec": float(recall(y_test, preds)),
        "f1": float(f1_score(y_test, preds)),
    }
    rows.append(row)
    print(f"{name:<42} CV {row['cv_mean']:.4f} (+/- {row['cv_std']:.4f}) | test accuracy {row['test_acc']:.4f} | {time.time() - t0:.0f}s")

print("\n===== Summary (sorted by CV accuracy: pick models by CV, never by the test set) =====")
print(f"{'Model':<42}{'CV accuracy':<18}{'Test acc':<10}{'Precision':<11}{'Recall':<9}{'F1':<8}")
for r in sorted(rows, key=lambda r: -r["cv_mean"]):
    print(f"{r['name']:<42}{r['cv_mean']:.3f} +/- {r['cv_std']:.3f}   {r['test_acc']:<10.3f}{r['prec']:<11.3f}{r['rec']:<9.3f}{r['f1']:<8.3f}")

one_passenger = 100.0 / len(y_test)
print(f"\nThe test set has only {len(y_test)} passengers, so one passenger is worth {one_passenger:.2f} accuracy points.")
print("Differences of a point or two between the top models are within noise; the gap to the baseline is not.")


# =====================================================================
# 6. Which features does the random forest actually use? (Day 28)
# =====================================================================
forest = fitted[RF_NAME]
mdi = forest.feature_importances_
perm_mean, perm_std = permutation_importance(forest, X_test, y_test, accuracy, n_repeats=3)
order = np.argsort(-perm_mean)

print("\n===== Random forest feature importance (top 10 by permutation importance on the test set) =====")
print(f"{'feature':<16}{'MDI (train)':<14}{'Permutation (test)':<20}")
for i in order[:10]:
    print(f"{feature_names[i]:<16}{mdi[i]:<14.3f}{perm_mean[i]:<20.3f}")
print("Sex, Title_Mr, Title_Mrs and Title_Miss all carry information about sex, so they share the credit (Day 28's correlated-features lesson).")


# =====================================================================
# PLOTS
# =====================================================================
# ---- Figure 1: depth sweep and model comparison ----
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].plot(depths, depth_train, marker="o", color="salmon", label="Train accuracy")
axes[0].plot(depths, depth_cv, marker="o", color="seagreen", label="5-fold CV accuracy")
axes[0].axvline(best_depth, color="black", linestyle="--", alpha=0.5, label=f"Best depth ({best_depth})")
axes[0].set_xlabel("max_depth")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Single decision tree: overfitting as depth grows")
axes[0].legend()

by_cv = sorted(rows, key=lambda r: r["cv_mean"])
y_pos = np.arange(len(by_cv))
axes[1].barh(y_pos - 0.2, [r["cv_mean"] for r in by_cv], height=0.38, xerr=[r["cv_std"] for r in by_cv],
             label="5-fold CV accuracy", color="steelblue", capsize=3)
axes[1].barh(y_pos + 0.2, [r["test_acc"] for r in by_cv], height=0.38, label="Test accuracy", color="darkorange")
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels([r["name"] for r in by_cv], fontsize=8)
all_vals = [r["cv_mean"] for r in rows] + [r["test_acc"] for r in rows]
axes[1].set_xlim(max(0.0, min(all_vals) - 0.05), min(1.0, max(all_vals) + 0.03))
axes[1].set_xlabel("Accuracy")
axes[1].set_title("Model comparison")
axes[1].legend(loc="lower right")

plt.suptitle("Day 30: Titanic Survival Prediction")
plt.tight_layout()
plt.savefig("day30_depth_and_models.png")
plt.show()

# ---- Figure 2: feature importance ----
top = order[:10]
top_names = [feature_names[i] for i in top]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].barh(top_names, mdi[top], color="steelblue")
axes[0].set_title("Impurity-based (MDI, from training data)")
axes[1].barh(top_names, perm_mean[top], xerr=perm_std[top], color="seagreen", capsize=3)
axes[1].set_title("Permutation importance (accuracy lost on test data)")
for ax in axes:
    ax.invert_yaxis()

plt.suptitle("Day 30: What the Random Forest Relies On")
plt.tight_layout()
plt.savefig("day30_feature_importance.png")
plt.show()