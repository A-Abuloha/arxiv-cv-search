import sys
import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.append("src")
from features import FEATURES

data = pd.read_csv("data/ltr_features.csv")

# Queries about the same topic share many relevant papers (e.g. Q1 and its typo
# version Q16), so a topic's queries are always tested together. This way the
# model is never tested on a query whose "twin" it saw during training.
topics = {
    "detection": ["Q1", "Q10", "Q14", "Q16"],
    "segmentation": ["Q2", "Q7", "Q13", "Q17"],
    "generation": ["Q3", "Q6", "Q12", "Q15", "Q18"],
    "vision-language": ["Q5", "Q9", "Q19"],
    "other": ["Q4", "Q8", "Q11", "Q20"],
}


def newModel():
    # StandardScaler puts all features on the same scale, then logistic
    # regression learns one weight per feature.
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


# 1) Cross-validation: train on 4 topics, score the queries of the 5th topic.
tested = []
for topic in topics:
    testQueries = topics[topic]
    train = data[~data["query_id"].isin(testQueries)]
    test = data[data["query_id"].isin(testQueries)].copy()

    model = newModel()
    model.fit(train[FEATURES], train["label"])
    test["score"] = model.predict_proba(test[FEATURES])[:, 1]   # chance of being relevant
    tested.append(test)

    print(f"Tested on {topic}: {testQueries} (trained on {train['query_id'].nunique()} queries)")

rankings = pd.concat(tested)
rankings = rankings.sort_values(["query_id", "score"], ascending=[True, False])
rankings[["query_id", "arxiv_id", "score", "label"]].to_csv("reports/ltr_test_rankings.csv", index=False)
print("\nSaved test rankings to reports/ltr_test_rankings.csv")

# 2) Final model for the app, trained on all 20 queries.
finalModel = newModel()
finalModel.fit(data[FEATURES], data["label"])
with open("data/ltr_model.pkl", "wb") as f:
    pickle.dump(finalModel, f)
print("Saved final model to data/ltr_model.pkl")

print("\nLearned weight of each feature (positive = helps a paper rank higher):")
weights = finalModel.named_steps["logisticregression"].coef_[0]
for name, weight in zip(FEATURES, weights):
    print(f"  {name:<14}{weight:+.3f}")
