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

### README.md
 --> Explains what it is, who made it, how to install it and how to run it. <br>

### requirements.txt
--> The list of pyhton libraries the project needs so anyone can install them all in one go.<br>

### app.py
--> The website the user sees, it has a search box, chooses between BM25, dense or fusion. In Phase 2 it has a toggle between "Phase 1 fusion ranking" and "Learned ranking", and explains why the learned model ranked each paper where it is.

### src/collect.py
--> connects to arXiv, Downloads the papers for each sub-topic and saves them in one table (.CSV file)

### src/preprocess.py
--> Cleans text, splits it into words, lowercases, removes stopwords and stems.

### src/bm25.py
--> Scores papers by how well their words match the query.

### src/dense.py
--> Turns papers into vectors and finds the closest one.

### src/fusion.py
--> Merges the two ranked lists dense & BM25 into one ranking.

### src/query.py
--> Fixes the query before searching: corrects spelling, expands abbrevations 

### src/stats.py
--> Calculates numbers about the corpus for the report.

### src/add_pages.py
-->  Downloads papers, Counts pages, adds two columns "page_count" and "length_tier"

### data/corpus.csv
--> The collection of papers, one row per paper.

### data/collection_log.md
--> Queries and date range, so anyone can rebuild it. 

### ai-logs/phase1/index.md
--> Ai chats, Which tool and what it helped with.

## Phase 2

### data/queries.json
--> The 20 evaluation queries (5 keyword, 5 natural-language, 5 ambiguous, 5 noisy), each with its information need, sub-topic and why it is hard.

### evaluation/pool.py
--> Builds the pool of papers to judge for each query (top 25 BM25 + top 25 dense + top 25 dense on the information need).

### data/relevance.csv
--> Our manual relevance judgments for the pooled papers (1 = relevant, 0 = not).

### evaluation/auto_relevance.py
--> Uses our manual judgments as references and labels the rest of the papers automatically, A paper is relevant only if it's close to our known relevant papers and to the information need. Saves data/relevance_full.csv

### src/features.py
--> Builds 13 features for each (query, paper) pair, like BM25 score, dense similarity, fusion score and word overlap.

### training/build_dataset.py
--> Builds the training table data/ltr_features.csv from the features and the relevance labels.

### training/train_ltr.py
--> Trains a logistic regression ranker with cross-validation by topic, saves the final model to data/ltr_model.pkl

### src/ltr.py
--> Loads the trained model, ranks papers with it and explains each ranking.

### evaluation/evaluate.py
--> Compares BM25, Dense, Fusion and Learned on P@10, Recall@100, MAP and nDCG@10 (overall, per query type and per sub-topic), runs a Wilcoxon significance test and lists where the learned ranking helped or hurt. Results are saved in reports/

### Dockerfile / docker-compose.yml
--> Builds and runs the whole project with one command.

### ai-logs/phase2/index.md
--> Ai chats for Phase 2, Which tool and what it helped with.