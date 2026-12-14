import sys
import json
import pandas as pd
sys.path.append("src")
import bm25, dense, query

with open("data/queries.json") as f:
    queries = json.load(f)

rows = []

for q in queries:
    # Cleaning the query the same way app.py does
    fixedQuery = " ".join(query.processQuery(q["text"]))

    bm25Top = bm25.search(fixedQuery)[:25]
    denseTop = dense.search(fixedQuery, return_scores=True)[:25]
    descriptionTop = dense.search(q["information_need"], return_scores=True)[:25]

    # Remove repeats
    candidates = []
    for score, i in bm25Top + denseTop + descriptionTop:
        if i not in candidates:
            candidates.append(i)

    for i in candidates:
        rows.append({
            "query_id": q["id"],
            "query": q["text"],
            "information_need": q["information_need"],
            "arxiv_id": bm25.corpusDF.loc[i, "arxiv_id"],
            "title": bm25.corpusDF.loc[i, "title"],
            "abstract": bm25.corpusDF.loc[i, "abstract"],
            "relevant": ""
        })

    print(f"{q['id']} -> {len(candidates)} papers to check")

pd.DataFrame(rows).to_csv("data/relevance.csv", index=False, encoding="utf-8-sig")
print(f"Total: {len(rows)}")