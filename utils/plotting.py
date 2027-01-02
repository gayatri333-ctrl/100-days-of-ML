import numpy as np
import matplotlib.pyplot as plt


def confusion_matrix_counts(y_true, y_pred, n_classes=None):
    """cm[i, j] = number of samples whose true class is i and predicted class is j (works for any number of classes)."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    if n_classes is None:
        n_classes = int(max(y_true.max(), y_pred.max())) + 1
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def normalize_confusion_matrix(cm, normalize="true"):
    """
    "true": each ROW sums to 1  -> the diagonal is each class's RECALL (of the truly class-i samples, how many were caught)
    "pred": each COLUMN sums to 1 -> the diagonal is each class's PRECISION (of the samples called class j, how many really were)
    "all":  the whole matrix sums to 1
    """
    cm = np.asarray(cm, dtype=float)
    if normalize == "true":
        denom = cm.sum(axis=1, keepdims=True)
    elif normalize == "pred":
        denom = cm.sum(axis=0, keepdims=True)
    elif normalize == "all":
        denom = cm.sum()
    else:
        raise ValueError("normalize must be 'true', 'pred', 'all' or None")
    return cm / np.where(denom == 0, 1.0, denom)


def plot_confusion_matrix(y_true=None, y_pred=None, cm=None, class_names=None, normalize=None, cmap="Blues",
                          ax=None, title=None, colorbar=True, highlight_worst=True):
    """
    Draw a confusion matrix: rows are the TRUE class, columns the PREDICTED class, so the diagonal is correct
    and everything off it is a mistake. Pass either (y_true, y_pred) or a ready-made matrix cm.

    normalize=None   cells show counts, coloured by count
    normalize="true" cells show "count (share of the true class)": read across a row to see where a class ends up
    normalize="pred" cells show "count (share of the predicted class)": read down a column to see what a prediction is made of

    Colouring by the normalized value keeps rare classes visible: with raw counts a big class hides a small one.
    highlight_worst outlines the most common mistake in red.
    """
    if cm is None:
        cm = confusion_matrix_counts(y_true, y_pred)
    cm = np.asarray(cm)
    k = cm.shape[0]
    names = list(class_names) if class_names is not None else [str(i) for i in range(k)]
    shown = cm if normalize is None else normalize_confusion_matrix(cm, normalize)

    if ax is None:
        _, ax = plt.subplots(figsize=(1.3 * k + 3, 1.1 * k + 2.5))
    im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=None if normalize is None else 1)
    if colorbar:
        ax.figure.colorbar(im, ax=ax, shrink=0.8, label="count" if normalize is None else f"share (normalized by {normalize})")

    for i in range(k):
        for j in range(k):
            text = f"{cm[i, j]}" if normalize is None else f"{cm[i, j]}\n({shown[i, j]:.0%})"
            dark = shown[i, j] > (shown.max() / 2 if normalize is None else 0.5)
            ax.text(j, i, text, ha="center", va="center", color="white" if dark else "black", fontsize=10)

    if highlight_worst and k > 1:
        off = cm.astype(float).copy()
        np.fill_diagonal(off, -1)
        if off.max() > 0:
            i, j = np.unravel_index(np.argmax(off), off.shape)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2.5))

    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(names, rotation=30 if k > 5 else 0)
    ax.set_yticklabels(names)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title or ("Confusion matrix" if normalize is None else f"Confusion matrix (normalized by {normalize})"))
    return ax


def per_class_scores(cm):
    """(precision, recall, f1, support) for every class, straight from the confusion matrix."""
    cm = np.asarray(cm)
    k = cm.shape[0]
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(k), where=(precision + recall) > 0)
    return precision, recall, f1, support


def classification_report(y_true, y_pred, class_names=None, digits=3):
    """A text table of precision, recall, F1 and support per class, plus overall accuracy and macro / weighted averages."""
    cm = confusion_matrix_counts(y_true, y_pred)
    k = cm.shape[0]
    names = list(class_names) if class_names is not None else [str(i) for i in range(k)]
    precision, recall, f1, support = per_class_scores(cm)
    tp = np.diag(cm).astype(float)

    width = max(12, max(len(n) for n in names) + 2)
    lines = [f"{'':<{width}}{'precision':>10}{'recall':>10}{'f1-score':>10}{'support':>10}"]
    for i in range(k):
        lines.append(f"{names[i]:<{width}}{precision[i]:>10.{digits}f}{recall[i]:>10.{digits}f}{f1[i]:>10.{digits}f}{int(support[i]):>10}")
    total = support.sum()
    lines.append("")
    lines.append(f"{'accuracy':<{width}}{'':>10}{'':>10}{tp.sum() / total:>10.{digits}f}{int(total):>10}")
    lines.append(f"{'macro avg':<{width}}{precision.mean():>10.{digits}f}{recall.mean():>10.{digits}f}{f1.mean():>10.{digits}f}{int(total):>10}")
    lines.append(f"{'weighted avg':<{width}}{(precision * support).sum() / total:>10.{digits}f}{(recall * support).sum() / total:>10.{digits}f}"
                 f"{(f1 * support).sum() / total:>10.{digits}f}{int(total):>10}")
    return "\n".join(lines)


def top_confusions(cm, class_names=None, k=3):
    """The k most common mistakes as (true class, predicted class, count, share of that true class)."""
    cm = np.asarray(cm)
    names = list(class_names) if class_names is not None else [str(i) for i in range(cm.shape[0])]
    errors = [(names[i], names[j], int(cm[i, j]), cm[i, j] / max(cm[i].sum(), 1))
              for i in range(cm.shape[0]) for j in range(cm.shape[1]) if i != j and cm[i, j] > 0]
    return sorted(errors, key=lambda e: -e[2])[:k]


def plot_decision_boundary(model, X, y, ax=None, resolution=200, cmap="tab10", title=None, mark_errors=False):
    """Colour the plane by what model.predict says, and scatter the points on top (two features only)."""
    X, y = np.asarray(X), np.asarray(y).astype(int)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    pad = 0.05 * (X.max(axis=0) - X.min(axis=0))
    xs = np.linspace(X[:, 0].min() - pad[0], X[:, 0].max() + pad[0], resolution)
    ys = np.linspace(X[:, 1].min() - pad[1], X[:, 1].max() + pad[1], resolution)
    xx, yy = np.meshgrid(xs, ys)
    zz = np.asarray(model.predict(np.c_[xx.ravel(), yy.ravel()])).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.25, cmap=cmap, levels=np.arange(-0.5, max(10, int(zz.max()) + 1), 1), vmin=0, vmax=9)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, vmin=0, vmax=9, s=16, edgecolor="k", linewidth=0.3)
    if mark_errors:
        wrong = np.asarray(model.predict(X)).astype(int) != y
        ax.scatter(X[wrong, 0], X[wrong, 1], marker="x", color="black", s=50, label="misclassified")
        ax.legend()
    ax.set_title(title or "Decision regions")
    return ax


def plot_loss_curve(history, ax=None, label=None, xlabel="iteration", ylabel="loss", title="Training loss"):
    """Plot a list of loss values against iteration number."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if label:
        ax.legend()
    return ax


if __name__ == "__main__":
    y_true = np.array([0] * 50 + [1] * 30 + [2] * 20)
    y_pred = y_true.copy()
    y_pred[[0, 1, 2, 3, 4]] = 1           # 5 of class 0 mistaken for class 1
    y_pred[[50, 51]] = 0                  # 2 of class 1 mistaken for class 0
    y_pred[[80, 81, 82, 83, 84, 85]] = 1  # 6 of class 2 (a small class) mistaken for class 1
    names = ["cat", "dog", "bird"]

    cm = confusion_matrix_counts(y_true, y_pred)
    print("Confusion matrix (rows = true class, columns = predicted):\n", cm, "\n")
    print(classification_report(y_true, y_pred, names))
    print("\nMost common mistakes:")
    for t, p, c, share in top_confusions(cm, names):
        print(f"    true {t} predicted as {p}: {c} times ({share:.0%} of all {t}s)")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    plot_confusion_matrix(cm=cm, class_names=names, ax=axes[0], title="Counts")
    plot_confusion_matrix(cm=cm, class_names=names, normalize="true", ax=axes[1], title="Normalized by true class (recall)")
    plot_confusion_matrix(cm=cm, class_names=names, normalize="pred", ax=axes[2], title="Normalized by predicted class (precision)")
    plt.tight_layout()
    plt.show()