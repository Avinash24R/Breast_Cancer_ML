<<<<<<< HEAD
import matplotlib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------
# LOAD CLEANED CSV FILE
# ---------------------------------------------------
df = pd.read_csv("model_results_clean.csv")

# Limit accuracy to 0.90–1.00 range for visual clarity
df = df[(df["accuracy"] >= 0.90) & (df["accuracy"] <= 1.00)]

print(df.head())


matplotlib.use("Agg")  
# ---------------------------------------------------
# HISTOGRAM: Distribution of Accuracies
# ---------------------------------------------------
plt.figure(figsize=(8, 5))
plt.hist(df["accuracy"], bins=20)
plt.xlabel("Accuracy")
plt.ylabel("Count")
plt.title("Distribution of All Model Accuracies")
plt.grid(True)
plt.xlim(0.90, 1.00)  # Focus only on 90–100%

# Save image
plt.savefig("histogram_accuracy_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------
# HEATMAP: max_depth vs min_samples_split
# ---------------------------------------------------
pivot = df.pivot_table(
    values="accuracy",
    index="max_depth",
    columns="min_samples_split"
)

plt.figure(figsize=(10, 6))
sns.heatmap(pivot, annot=True, cmap="viridis")
plt.title("Accuracy Heatmap: max_depth vs min_samples_split")

# Save image
plt.savefig("heatmap_maxdepth_minsplit.png", dpi=300, bbox_inches="tight")
plt.close()
# ---------------------------------------------------
# SCATTER PLOT: max_depth vs accuracy
# ---------------------------------------------------
plt.figure(figsize=(8, 5))
plt.scatter(df["max_depth"], df["accuracy"])
plt.xlabel("max_depth")
plt.ylabel("accuracy")
plt.title("Accuracy vs Max Depth")
plt.grid(True)
plt.ylim(0.90, 1.00)

# Save image
plt.savefig("scatter_maxdepth_accuracy.png", dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------
# SCATTER PLOT: min_samples_split & min_samples_leaf vs accuracy
# ---------------------------------------------------
plt.figure(figsize=(8, 5))
plt.scatter(df["min_samples_split"], df["accuracy"], label="min_samples_split")
plt.scatter(df["min_samples_leaf"], df["accuracy"], label="min_samples_leaf")
plt.xlabel("Parameter Value")
plt.ylabel("Accuracy")
plt.title("Accuracy vs min_samples_split & min_samples_leaf")
plt.grid(True)
plt.ylim(0.90, 1.00)
plt.legend()

# Save image
plt.savefig("scatter_split_leaf_accuracy.png", dpi=300, bbox_inches="tight")
plt.close()
=======
print("testing..")
>>>>>>> 6c3582829e6fbf3b68cf84f7c43d210594497dc3
