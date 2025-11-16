import pandas as pd
import re

logfile = "model_results.log"

# Regex pattern to extract values from each log line
pattern = r"criterion=(.*?), max_depth=(.*?), min_samples_split=(.*?), min_samples_leaf=(.*?) => Accuracy=(.*)"

records = []

with open(logfile, "r") as f:
    for line in f:
        match = re.search(pattern, line)
        if match:
            criterion = match.group(1)
            max_depth = match.group(2)
            min_split = int(match.group(3))
            min_leaf = int(match.group(4))
            accuracy = float(match.group(5))

            # Convert “None” string to Python None
            max_depth = None if max_depth == "None" else int(max_depth)

            records.append([criterion, max_depth, min_split, min_leaf, accuracy])

# Convert to DataFrame
df = pd.DataFrame(records, columns=["criterion", "max_depth", "min_samples_split", "min_samples_leaf", "accuracy"])
print(df.head())

# Save cleaned results
df.to_csv("model_results_clean.csv", index=False)
print("CSV created: model_results_clean.csv")