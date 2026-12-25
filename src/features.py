import pandas as pd
import bm25, dense, fusion, query
from preprocess import preProcess

# The features the model learns from, one number each per (query, paper) pair.
FEATURES = [
    "bm25",           # BM25 score (title + abstract)
    "bm25Norm",       # BM25 divided by the best BM25 score for this query
    "dense",          # cosine similarity between query and paper embeddings
    "fusion",         # Phase 1 fusion (RRF) score
    "overlap",        # number of query words found in the paper
    "overlapRatio",   # overlap / number of query words
    "titleMatch",     # 1 if any query word is in the title, else 0
    "titleRatio",     # share of query words found in the title
    "abstractMatch",  # 1 if any query word is in the abstract, else 0
    "phraseMatch",    # 1 if the query words appear together, in order
    "docLength",      # number of words in the paper (title + abstract)
    "queryLength",    # number of words in the query
    "lengthRatio",    # queryLength / docLength
]

# Words of each paper's title and abstract, prepared once.
titleWords = []
abstractWords = []
for i in bm25.corpusDF.index:
    titleWords.append(set(preProcess(str(bm25.corpusDF.loc[i, "title"]))))
    abstractWords.append(set(preProcess(str(bm25.corpusDF.loc[i, "abstract"]))))


def extractFeatures(userQuery, depth=100):
    fixedQuery = " ".join(query.processQuery(userQuery))   # same cleaning as app.py
    queryTokens = preProcess(fixedQuery)
    queryWords = set(queryTokens)
    if not queryWords:
        return pd.DataFrame(columns=["doc", "arxiv_id"] + FEATURES)

    # Phase 1 scores for every paper
    bm25Results = bm25.search(fixedQuery)
    denseResults = dense.search(fixedQuery, return_scores=True, minScore=-1)
    fusionResults = fusion.hybrid_search(fixedQuery, top_k=bm25.N)

    bm25Scores = {}
    for score, i in bm25Results:
        bm25Scores[i] = score
    denseScores = {}
    for score, i in denseResults:
        denseScores[i] = score
    fusionScores = {}
    for i, score in fusionResults:
        fusionScores[i] = score

    # Candidates: BM25 top 100 + Dense top 100
    candidates = []
    for score, i in bm25Results[:depth]:
        if score > 0:
            candidates.append(i)
    for score, i in denseResults[:depth]:
        if i not in candidates:
            candidates.append(i)

    bestBm25 = bm25Results[0][0]
    phrase = " " + " ".join(queryTokens) + " "

    rows = []
    for i in candidates:
        overlap = len(queryWords & (titleWords[i] | abstractWords[i]))
        inTitle = len(queryWords & titleWords[i])
        docLength = len(bm25.docs[i])

        rows.append({
            "doc": i,
            "arxiv_id": bm25.corpusDF.loc[i, "arxiv_id"],
            "bm25": bm25Scores[i],
            "bm25Norm": bm25Scores[i] / bestBm25 if bestBm25 > 0 else 0,
            "dense": denseScores[i],
            "fusion": fusionScores.get(i, 0),
            "overlap": overlap,
            "overlapRatio": overlap / len(queryWords),
            "titleMatch": 1 if inTitle > 0 else 0,
            "titleRatio": inTitle / len(queryWords),
            "abstractMatch": 1 if queryWords & abstractWords[i] else 0,
            "phraseMatch": 1 if phrase in " " + " ".join(bm25.docs[i]) + " " else 0,
            "docLength": docLength,
            "queryLength": len(queryTokens),
            "lengthRatio": len(queryTokens) / docLength,
        })

    return pd.DataFrame(rows)
