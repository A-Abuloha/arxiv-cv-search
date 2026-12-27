import pickle
import features

# The model trained by training/train_ltr.py on all 20 queries.
with open("data/ltr_model.pkl", "rb") as f:
    model = pickle.load(f)

scaler = model.named_steps["standardscaler"]
weights = model.named_steps["logisticregression"].coef_[0]

# Plain-English names for the explanation in the app.
descriptions = {
    "bm25": "BM25 keyword score",
    "bm25Norm": "BM25 score compared to the best result",
    "dense": "meaning similarity (dense)",
    "fusion": "Phase 1 fusion score",
    "overlap": "number of query words in the paper",
    "overlapRatio": "share of query words in the paper",
    "titleMatch": "a query word is in the title",
    "titleRatio": "share of query words in the title",
    "abstractMatch": "a query word is in the abstract",
    "phraseMatch": "query words appear together, in order",
    "docLength": "paper length",
    "queryLength": "query length",
    "lengthRatio": "query length / paper length",
}


def learnedSearch(userQuery):
    """Candidates sorted by the learned model's score (best first)."""
    table = features.extractFeatures(userQuery)
    
    table = table[(table["bm25"] > 0) | (table["dense"] >= 0.25)]
    
    if len(table) == 0:
        return table

    table["score"] = model.predict_proba(table[features.FEATURES])[:, 1]
    table["fusionRank"] = table["fusion"].rank(ascending=False, method="first").astype(int)
    return table.sort_values("score", ascending=False)


def explain(row):
    """
    How much each feature pushed this paper up (+) or down (-).
    For logistic regression: contribution = weight x (scaled feature value).
    Returns a list of (contribution, feature name, feature value), biggest first.
    """
    parts = []
    for j in range(len(features.FEATURES)):
        name = features.FEATURES[j]
        scaled = (row[name] - scaler.mean_[j]) / scaler.scale_[j]
        parts.append((weights[j] * scaled, name, row[name]))
    parts.sort(reverse=True)
    return parts
