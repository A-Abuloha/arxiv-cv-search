import sys
import json
import numpy as np
import pandas as pd
sys.path.append("src")
import dense

labels = pd.read_csv("data/relevance.csv", dtype=str)

with open("data/queries.json") as f:
    queries = json.load(f)

paperIds = dense.df["arxiv_id"].tolist()

# Every vector becomes a length of 1
# Dot product --> Cosine simillarity
emb = dense.emb / np.linalg.norm(dense.emb, axis=1, keepdims=True)


def isRelevant(rIndex, nrIndex, sim):
    ref = emb[rIndex].mean(axis=0)
    ref = ref / np.linalg.norm(ref)

    refSim = emb @ ref
    closeToRef = refSim >= np.percentile(refSim[nrIndex], 95) 

    closeToNeed = sim >= np.percentile(sim[rIndex], 25) 

    return closeToRef & closeToNeed


rows = []
correct = 0
predicted = 0

for q in queries:
    queryLabels = labels[labels["query_id"] == q["id"]]

    rIndex = [paperIds.index(pid) for pid in queryLabels[queryLabels["relevant"] == "1"]["arxiv_id"]]
    nrIndex = [paperIds.index(pid) for pid in queryLabels[queryLabels["relevant"] == "0"]["arxiv_id"]]

    needEmb = dense.model.encode([q["information_need"]])[0]
    sim = emb @ (needEmb / np.linalg.norm(needEmb))

    for k in range(5):
        hR = rIndex[k::5]
        hNR = nrIndex[k::5]

        trainR = [i for i in rIndex if i not in hR]
        trainNR = [i for i in nrIndex if i not in hNR]

        decision = isRelevant(trainR, trainNR, sim)

        for i in hR + hNR:
            if decision[i]:
                predicted += 1

                if i in hR:
                    correct += 1

    dec = isRelevant(rIndex, nrIndex, sim)

    count = 0

    for i in range(len(paperIds)):
        if i in rIndex:
            label = "1"
            source = "manual"
        elif i in nrIndex:
            label = "0"
            source = "manual"
        elif dec[i]:
            label = "1"
            source = "auto"
            count += 1
        else:
            label = "0"
            source = "auto"

        rows.append({
            "query_id" : q["id"],
            "arxiv_id" : paperIds[i],
            "relevant" : label,
            "source" : source
        })

    print(f"{q['id']}: {count} new relevant added")

result = pd.DataFrame(rows)
result.to_csv("data/relevance_full.csv", index=False)

print(f"{(correct / predicted) * 100 :.2f}% of papers that the rule called relevant were really relevant")
print(f"Saved data/relevance_full.csv: {len(result)} rows, {(result['relevant'] == '1').sum()} relevant")