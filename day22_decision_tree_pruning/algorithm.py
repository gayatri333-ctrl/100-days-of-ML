import sys
import os
import importlib.util
import numpy as np

# Load Day 19's Decision Tree (Gini) by exact file path
day19_path = os.path.join(os.path.dirname(__file__), "..", "day19_decision_tree_gini", "algorithm.py")
spec = importlib.util.spec_from_file_location("day19_algorithm", day19_path)
day19_algorithm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(day19_algorithm)

DecisionTreeClassifierScratch = day19_algorithm.DecisionTreeClassifierScratch
TreeNode = day19_algorithm.TreeNode


def _accuracy(y_true, y_pred):
    return np.mean(np.array(y_true) == np.array(y_pred))


def _predict_subtree(node, X):
    """Predicts using a given subtree (or the whole tree if node is root)."""
    def predict_single(x, node):
        if node.is_leaf():
            return node.value
        if x[node.feature_index] <= node.threshold:
            return predict_single(x, node.left)
        else:
            return predict_single(x, node.right)
    return np.array([predict_single(x, node) for x in X])


def _most_common_label(y):
    values, counts = np.unique(y, return_counts=True)
    return values[np.argmax(counts)]


def prune_tree(node, X_val, y_val):
    """
    REDUCED-ERROR PRUNING: a simple, intuitive post-pruning strategy.

    The idea: grow the tree fully first (likely overfit), then walk it
    BOTTOM-UP (post-order traversal — prune children before considering
    the parent). At each internal node, ask:

        "If I replaced this entire subtree with a single leaf (predicting
         the majority class of the training data that reached this node),
         would validation accuracy get WORSE, STAY THE SAME, or IMPROVE?"

    If pruning doesn't hurt (or even helps) validation accuracy, we prune
    — replace the subtree with a leaf. This directly fights overfitting,
    because an overfit subtree exists mainly to memorize training noise,
    which by definition doesn't help (and often hurts) on validation data.

    Returns the (possibly modified) node. Modifies the tree in place too.
    """
    if node.is_leaf():
        return node

    # Recursively prune children FIRST (bottom-up / post-order)
    if node.left is not None:
        node.left = prune_tree(node.left, X_val, y_val)
    if node.right is not None:
        node.right = prune_tree(node.right, X_val, y_val)

    # If both children are now leaves, consider pruning THIS node too
    if node.left.is_leaf() and node.right.is_leaf():
        if len(X_val) == 0:
            return node  # no validation data reached here, can't safely decide

        # Accuracy WITH the current split (using both child leaves)
        preds_with_split = _predict_subtree(node, X_val)
        acc_with_split = _accuracy(y_val, preds_with_split)

        # Accuracy if we collapsed this into a SINGLE leaf instead.
        # We don't have direct access to this node's training y here, so we
        # approximate the leaf's class as the majority vote of whichever
        # validation points reach this node (a common simplification).
        collapsed_value = _most_common_label(preds_with_split) if len(preds_with_split) > 0 else node.left.value
        preds_collapsed = np.full(len(X_val), collapsed_value)
        acc_collapsed = _accuracy(y_val, preds_collapsed)

        # Prune if collapsing doesn't hurt (ties go to the SIMPLER tree —
        # this is a deliberate bias toward simplicity, matching Occam's razor)
        if acc_collapsed >= acc_with_split:
            return TreeNode(value=collapsed_value)

    return node


def count_nodes(node):
    """Counts total nodes in a tree — used to show how much pruning shrank it."""
    if node is None:
        return 0
    if node.is_leaf():
        return 1
    return 1 + count_nodes(node.left) + count_nodes(node.right)


def count_leaves(node):
    """Counts leaf nodes specifically."""
    if node is None:
        return 0
    if node.is_leaf():
        return 1
    return count_leaves(node.left) + count_leaves(node.right)


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split as sk_split

    np.random.seed(42)
    class0 = np.random.randn(100, 2) + np.array([-1, -1])
    class1 = np.random.randn(100, 2) + np.array([1, 1])
    X = np.vstack([class0, class1])
    y = np.array([0] * 100 + [1] * 100)

    X_train, X_temp, y_train, y_temp = sk_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = sk_split(X_temp, y_temp, test_size=0.5, random_state=42)

    # Grow a deep, likely-overfit tree
    tree = DecisionTreeClassifierScratch(max_depth=15, min_samples_split=2)
    tree.fit(X_train, y_train)

    nodes_before = count_nodes(tree.root)
    leaves_before = count_leaves(tree.root)
    test_acc_before = _accuracy(y_test, tree.predict(X_test))

    print(f"BEFORE pruning: {nodes_before} nodes, {leaves_before} leaves, test accuracy: {test_acc_before:.4f}")

    tree.root = prune_tree(tree.root, X_val, y_val)

    nodes_after = count_nodes(tree.root)
    leaves_after = count_leaves(tree.root)
    test_acc_after = _accuracy(y_test, tree.predict(X_test))

    print(f"AFTER pruning:  {nodes_after} nodes, {leaves_after} leaves, test accuracy: {test_acc_after:.4f}")