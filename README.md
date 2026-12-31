# arXiv Computer vision Search Engine

A search engine for 430 computer vision papers from arxiv, Built as part of a course's main project, It supports BM25, dense retrival and fusion of both, with spelling correction, abbreviations expansion, case-insensitive search and phrase matching.

## Team 5

## Corpus

- Category: cs.CV (Computer Vision)

- 430 papers across 4 sup-topics: object detection, image segementation, image generation, medical image analysis

- Length tier: short (<= 6), medium (7-9), long (>= 10)

- Collection details: 'data/collection_log.md'

- statistics report: 'reports/corpus_statistics.pdf'

## Run with Docker (one command)

```
docker compose up --build
```

Then open http://localhost:8501

## Setup (without Docker)

```
pip install -r requirements.txt
```

## Run (without Docker)

```
streamlit run app.py
```

## File Structure:<br><br>

### Main folder

- **README.md** --> Explains what it is, who made it, how to install it and how to run it.

- **requirements.txt** --> The list of pyhton libraries the project needs so anyone can install them all in one go.

- **app.py** --> The website the user sees, it has a search box, chooses between BM25, dense or fusion. In Phase 2 it has a toggle between "Phase 1 fusion ranking" and "Learned ranking", and explains why the learned model ranked each paper where it is. It also has the "Diversify results (MMR)" checkbox (bonus).

- **Dockerfile / docker-compose.yml** --> Builds and runs the whole project with one command. (Phase 2)

### src/

- **collect.py** --> connects to arXiv, Downloads the papers for each sub-topic and saves them in one table (.CSV file)

- **add_pages.py** --> Downloads papers, Counts pages, adds two columns "page_count" and "length_tier"

- **preprocess.py** --> Cleans text, splits it into words, lowercases and removes stopwords.

- **stats.py** --> Calculates numbers about the corpus for the report.

- **bm25.py** --> Scores papers by how well their words match the query.

- **dense.py** --> Turns papers into vectors and finds the closest one.

- **fusion.py** --> Merges the two ranked lists dense & BM25 into one ranking.

- **query.py** --> Fixes the query before searching: corrects spelling, expands abbrevations

- **abbreviations.py** --> Finds "Long Form (ABBR)" pairs in the papers and saves them to data/abbreviations.json

- **features.py** --> Builds 13 features for each (query, paper) pair, like BM25 score, dense similarity, fusion score and word overlap. (Phase 2)

- **ltr.py** --> Loads the trained model, ranks papers with it and explains each ranking. (Phase 2)

- **diversity.py** --> Bonus: MMR diversity re-ranking. Re-orders the top 30 results so the top 10 are relevant but not too similar to each other. In app.py it's the "Diversify results (MMR)" checkbox. (Phase 2)

### data/

- **corpus.csv** --> The collection of papers, one row per paper.

- **collection_log.md** --> Queries and date range, so anyone can rebuild it.

- **abbreviations.json** --> The abbreviations found by abbreviations.py, used by query.py

- **queries.json** --> The 20 evaluation queries (5 keyword, 5 natural-language, 5 ambiguous, 5 noisy), each with its information need, sub-topic and why it is hard. (Phase 2)

- **relevance.csv** --> Our manual relevance judgments for the pooled papers (1 = relevant, 0 = not). (Phase 2)

- **relevance_full.csv** --> Our manual judgments plus the automatic ones from auto_relevance.py, for all papers and all queries. (Phase 2)

- **ltr_features.csv** --> The training table made by build_dataset.py, one row per (query, paper) pair. (Phase 2)

- **ltr_model.pkl** --> The trained learning-to-rank model. (Phase 2)

### evaluation/ (Phase 2)

- **pool.py** --> Builds the pool of papers to judge for each query (top 25 BM25 + top 25 dense + top 25 dense on the information need).

- **auto_relevance.py** --> Uses our manual judgments as references and labels the rest of the papers automatically, A paper is relevant only if it's close to our known relevant papers and to the information need. Saves data/relevance_full.csv

- **evaluate.py** --> Compares BM25, Dense, Fusion and Learned on P@10, Recall@100, MAP and nDCG@10 (overall, per query type and per sub-topic), runs a Wilcoxon significance test and lists where the learned ranking helped or hurt. It also tests the MMR bonus with different lambda values (P@10, nDCG@10, ILD@10). Results are saved in reports/

### training/ (Phase 2)

- **build_dataset.py** --> Builds the training table data/ltr_features.csv from the features and the relevance labels.

- **train_ltr.py** --> Trains a logistic regression ranker with cross-validation by topic, saves the final model to data/ltr_model.pkl

### reports/

- **corpus_statistics.pdf** --> The corpus statistics report. (Phase 1)

- **ltr_test_rankings.csv** --> The learned ranking for each query, made by a model that never saw that query's topic in training. (Phase 2)

- **eval_overall.csv, eval_by_type.csv, eval_by_subtopic.csv, eval_per_query.csv** --> Evaluation results from evaluate.py. (Phase 2)

- **eval_diversity.csv** --> MMR results for each lambda value. (Phase 2)

### demo/ (Phase 2)

- **demo_video_link.md** --> The link to our Phase 2 demo video (5 min) on Google Drive. It shows the ranking toggle, a strong result (Q20), a failure case (Q7) with the "Why this rank?" explanation, and the MMR bonus.

### ai-logs/

- **phase1/index.md** --> Ai chats, Which tool and what it helped with.

- **phase2/index.md** --> Ai chats for Phase 2, Which tool and what it helped with.