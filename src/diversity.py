import numpy as np 
import dense

# Length 1, dot product -> Cosine similarity 
emb = dense.emb / np.linalg.norm(dense.emb, axis=1, keepdims=True)

# MMR (Maximal Marginal Relevance) re-ranks the top 30 candidates to balance relevance and diversity.
# Picks k=10 papers one by one, choosing the candidate d_i that maximizes:
#   MMR(d_i) = lam * Rel(d_i, q) - (1 - lam) * max_{d_j in S} Sim(d_i, d_j)
# - Rel(d_i, q): relevance score from resultList, min-max normalized to [0, 1] over the top 30.
# - S: set of papers already selected so far (first pick is always the most relevant paper).
# - max Sim(d_i, d_j): raw cosine similarity to the most similar already-selected paper (redundancy penalty).
# - lam (0 to 1): trade-off knob (1.0 = pure relevance, 0.0 = pure diversity, 0.7 = favors relevance).

def mmr(resultList, lam=0.7, k=10):
    if not resultList:
        return []

    top = resultList[:30]

    # Min Max Scaling 
    scores = [score for score, index in top]
    best = max(scores)
    worst = min(scores)

    relevance = {}
    for score, index in top:
        if best > worst:
            relevance[index] = (score - worst) / (best - worst)
        else:
            relevance[index] = 1

    candidates = [index for score, index in top]
    selected = []

    while len(selected) < k and candidates:
        bestPaper = None
        bestValue = -1000

        for index in candidates:
            sim = 0
            for chosen in selected:
                sim = max(sim, emb[index] @ emb[chosen])
            
            value = lam * relevance[index] - (1 - lam) * sim

            if value > bestValue:
                bestValue = value
                bestPaper = index

        selected.append(bestPaper)
        candidates.remove(bestPaper)

    originalScore = {}
    for score, index in top:
        originalScore[index] = score
        
    return [(originalScore[index], index) for index in selected]
