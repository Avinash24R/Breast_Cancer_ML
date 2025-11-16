from typing import cast
import pandas as pd
import logging
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.utils import Bunch


# -------------------------------------------------------
# LOGGING SETUP
# -------------------------------------------------------
logging.basicConfig(
    filename="model_results.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# -------------------------------------------------------
# LOAD DATA
# -------------------------------------------------------
data = load_breast_cancer(as_frame=True)

data = cast(Bunch, data)

df = data.frame
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------------------------------
# FUNCTION TO TRAIN AND EVALUATE MODEL
# -------------------------------------------------------
def train_and_evaluate(criterion, max_depth, min_samples_split, min_samples_leaf):
    """Train decision tree with given hyperparameters and return accuracy."""
    model = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)

    # Logging results
    logging.info(
        f"criterion={criterion}, max_depth={max_depth}, "
        f"min_samples_split={min_samples_split}, min_samples_leaf={min_samples_leaf} "
        f" => Accuracy={accuracy:.4f}"
    )

    return accuracy


# -------------------------------------------------------
# HYPERPARAMETER SEARCH GRID
# -------------------------------------------------------
criteria = ["gini", "entropy"]
max_depths = [None, 2, 4, 6, 8, 10, 15, 20]
min_samples_splits = [2, 4, 6, 8, 10]
min_samples_leaf_values = [1, 2, 3, 4, 5]

best_acc = 0
best_params = None

worst_acc = 1
worst_params = None

# -------------------------------------------------------
# GRID SEARCH LOOP
# -------------------------------------------------------
for c in criteria:
    for depth in max_depths:
        for split in min_samples_splits:
            for leaf in min_samples_leaf_values:

                acc = train_and_evaluate(c, depth, split, leaf)

                # Track BEST accuracy
                if acc > best_acc:
                    best_acc = acc
                    best_params = (c, depth, split, leaf)

                # Track WORST accuracy
                if acc < worst_acc:
                    worst_acc = acc
                    worst_params = (c, depth, split, leaf)

# -------------------------------------------------------
# DISPLAY RESULTS
# -------------------------------------------------------
print(" Best Accuracy Found:", best_acc)
print(" Best Hyperparameters:")
print("   Criterion:", best_params[0])
print("   Max Depth:", best_params[1])
print("   Min Samples Split:", best_params[2])
print("   Min Samples Leaf:", best_params[3])

print("\n Worst Accuracy Found:", worst_acc)
print("Worst Hyperparameters:")
print("   Criterion:", worst_params[0])
print("   Max Depth:", worst_params[1])
print("   Min Samples Split:", worst_params[2])
print("   Min Samples Leaf:", worst_params[3])

logging.info(
    f"BEST RESULT => Accuracy={best_acc:.4f}, Params={best_params}"
)
logging.info(
    f"WORST RESULT => Accuracy={worst_acc:.4f}, Params={worst_params}"
)
