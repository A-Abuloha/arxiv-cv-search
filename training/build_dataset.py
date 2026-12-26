import sys
import json
import pandas as pd
sys.path.append("src")
import features

with open("data/queries.json") as f:
    queries = json.load(f)

labels = pd.read_csv("data/relevance_full.csv", dtype=str)
relevantLabels = labels[labels["relevant"] == "1"]

tables = []
for q in queries:
    relevant = set(relevantLabels[relevantLabels["query_id"] == q["id"]]["arxiv_id"])

    table = features.extractFeatures(q["text"])
    table["query_id"] = q["id"]
    table["label"] = table["arxiv_id"].isin(relevant).astype(int)   # 1 = relevant, 0 = not
    tables.append(table)

    print(f"{q['id']}: {len(table)} candidates, {table['label'].sum()} of {len(relevant)} relevant papers found")

data = pd.concat(tables)
data = data[["query_id", "doc", "arxiv_id"] + features.FEATURES + ["label"]]
data.to_csv("data/ltr_features.csv", index=False)

print(f"\nSaved {len(data)} rows to data/ltr_features.csv")
print("\nAverage feature value (0 = not relevant, 1 = relevant):")
print(data.groupby("label")[features.FEATURES].mean().T.round(3))
