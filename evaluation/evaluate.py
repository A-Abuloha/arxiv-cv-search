import sys
import json 
import math 
import pandas as pd 
from scipy.stats import wilcoxon
sys.path.append("src")
import bm25, dense, fusion, query, diversity

with open("data/queries.json") as f:
    queries = json.load(f)

labels = pd.read_csv("data/relevance_full.csv", dtype=str)

def rankBM25(text):
    results = bm25.search(text)
    return [bm25.corpusDF.loc[i, "arxiv_id"] for score, i in results if score > 0]

def rankDense(text):
    results = dense.search(text)
    return [bm25.corpusDF.loc[i, "arxiv_id"] for i in results]


def rankFusion(text):
    results = fusion.hybrid_search(text, top_k=len(bm25.corpusDF))
    return [bm25.corpusDF.loc[i, "arxiv_id"] for i, score in results]

# Phase 2: learned ranking made by training/train_ltr.py.
# Each query was scored by a model that never saw that query's topic in training.
learnedRankings = pd.read_csv("reports/ltr_test_rankings.csv")

def rankLearned(queryId):
    queryRows = learnedRankings[learnedRankings["query_id"] == queryId]
    return list(queryRows["arxiv_id"])

# Dict with our systems for easier access
systems = {"BM25": rankBM25, "Dense": rankDense, "Fusion": rankFusion, "Learned": rankLearned}


def precisionAt10(ranked, relevant):
    hits = sum(1 for doc in ranked[:10] if doc in relevant)
    return hits / 10


def recallAt100(ranked, relevant):
    hits = sum(1 for doc in ranked[:100] if doc in relevant)
    return hits / len(relevant)


def ndcgAt10(ranked, relevant):
    dcg = sum(1 / math.log2(rank + 1) for rank, doc in enumerate(ranked[:10], start=1) if doc in relevant)
    idealHits = min(len(relevant), 10)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, idealHits + 1))
    return dcg / idcg

def averagePrecision(ranked, relevant):
    hits = 0
    total = 0
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


rows = []

for q in queries: 
    queryLabels = labels[labels["query_id"] == q["id"]]
    relevant = set(queryLabels[queryLabels["relevant"] == "1"]["arxiv_id"])

    fixedQuery = " ".join(query.processQuery(q["text"]))

    for name, rankSys in systems.items():
        if name == "Learned":
            ranked = rankLearned(q["id"])
        else:
            ranked = rankSys(fixedQuery)
        rows.append({
            "query_id": q["id"],
            "type": q["type"],
            "subtopic": q["subtopic"],
            "system": name,
            "P@10": precisionAt10(ranked, relevant),
            "Recall@100": recallAt100(ranked, relevant),
            "AP": averagePrecision(ranked, relevant),
            "nDCG@10": ndcgAt10(ranked, relevant),
        })

    print(f"{q['id']} done")

result = pd.DataFrame(rows)
result.to_csv("reports/eval_per_query.csv", index=False)

metricsSystems = ["P@10", "Recall@100", "AP", "nDCG@10"]

overall = result.groupby("system")[metricsSystems].mean()
overall = overall.rename(columns={"AP" : "MAP"})

print("Overall:")
print(overall.round(3))

byType = result.groupby(["type", "system"])[metricsSystems].mean()
byType = byType.rename(columns={"AP" : "MAP"})
print("by query type:")
print(byType.round(3))

overall.round(4).to_csv("reports/eval_overall.csv")
byType.round(4).to_csv("reports/eval_by_type.csv")
print("Saved to reports")

bySubtopic = result.groupby(["subtopic", "system"])[metricsSystems].mean()
bySubtopic = bySubtopic.rename(columns={"AP": "MAP"})
print("by sub-topic:")
print(bySubtopic.round(3))
bySubtopic.round(4).to_csv("reports/eval_by_subtopic.csv")


# Paired significance tests
fusionAP = result[result["system"] == "Fusion"]["AP"]
learnedAP = result[result["system"] == "Learned"]["AP"]

stat, p = wilcoxon(learnedAP, fusionAP)
print(f"Wilcoxon test on AP: p = {p:.3f}")

if p < 0.05:
    print("The difference is significant")
else:
    print("The difference is not significant (Could be chance)")

# Helped / hurt AP per query
fusionByQuery = result[result["system"] == "Fusion"].set_index("query_id")["AP"]
learnedByQuery = result[result["system"] == "Learned"].set_index("query_id")["AP"]
diff = (learnedByQuery - fusionByQuery).sort_values()

print("\nAP difference per query, most hurt first then least:")
print(diff.round(2))

paperIndex = {}
for i, pid in enumerate(bm25.corpusDF["arxiv_id"]):
    paperIndex[pid] = i

# ILD@10 (Intra-List Distance): average distance (1 - cosine) between every pair in the top 10
# Higher = the top 10 papers are more different from each other
def ildAt10(ranked):
    indexes = [paperIndex[pid] for pid in ranked[:10]]
    total = 0
    pairs = 0
    for a in range(len(indexes)):
        for b in range(a + 1, len(indexes)):
            total += 1 - diversity.emb[indexes[a]] @ diversity.emb[indexes[b]]
            pairs += 1
    return total / pairs

diversityRows = []

for q in queries:
    queryLabels = labels[labels["query_id"] == q["id"]]
    relevant = set(queryLabels[queryLabels["relevant"] == "1"]["arxiv_id"])

    # The learned ranking as (score, paperIndex), the same format app.py gives to MMR
    queryRows = learnedRankings[learnedRankings["query_id"] == q["id"]]
    resultList = [(score, paperIndex[pid]) for pid, score in zip(queryRows["arxiv_id"], queryRows["score"])]

    for lam in [1.0, 0.9, 0.7, 0.5, 0.3]:
        reranked = diversity.mmr(resultList, lam=lam)
        ranked = [bm25.corpusDF.loc[i, "arxiv_id"] for score, i in reranked]

        diversityRows.append({
            "lambda": lam,
            "P@10": precisionAt10(ranked, relevant),
            "nDCG@10": ndcgAt10(ranked, relevant),
            "ILD@10": ildAt10(ranked),
        })

diversityTable = pd.DataFrame(diversityRows).groupby("lambda")[["P@10", "nDCG@10", "ILD@10"]].mean()
print("\nMMR on the learned ranking (lambda = 1.0 means no diversity):")
print(diversityTable.round(3))
diversityTable.round(4).to_csv("reports/eval_diversity.csv")