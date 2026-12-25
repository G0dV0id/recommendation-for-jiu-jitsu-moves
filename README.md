# BJJ Recommendation Explorer

A small recommendation-system project built around Brazilian Jiu-Jitsu techniques. It explores how different recommendation strategies rank techniques for a user, and provides an interactive Streamlit dashboard for comparing their outputs.

## Why I built it

I wanted to understand recommendation systems from the mechanics up: how user preferences become vectors, how similarity is measured, how collaborative filtering predicts unknown ratings, and how item metadata can help when rating history is sparse.

The project uses a small hand-curated dataset so the algorithms and their intermediate results are inspectable. It is a learning and experimentation project, not a production recommender.

## Project status

The exploratory prototype is implemented: the dashboard exposes user-based and item-based collaborative filtering, content-based ranking, and a hybrid approach. Evaluation is currently limited to user-based rating prediction on this small dataset, so the results should not be treated as evidence of general recommendation quality.

## Explore the dashboard

Start the application with:

```bash
streamlit run app.py
```

The dashboard includes:

- **Recommendation Explorer:** select a user, recommendation method, similarity metric, and number of results.
- **Algorithm Comparison:** compare user-based CF, item-based CF, content-based ranking, and the hybrid approach for the same user.
- **Offline Evaluation:** inspect MAE, RMSE, and prediction coverage for user-based collaborative filtering using leave-one-out evaluation across several neighbourhood sizes.
- **Similarity Explorer:** compare two users' rating vectors using cosine similarity and Pearson correlation.
- **Item Explorer:** inspect a technique and compare it with other techniques using item-based collaborative filtering.

## Recommendation methods

| Method | How it works | Main limitation |
|---|---|---|
| User-based collaborative filtering | Finds users with similar rating patterns and predicts a candidate rating from their neighbours | Sparse overlap makes new or lightly rated users difficult to model |
| Item-based collaborative filtering | Represents each technique by the users who rated it, then recommends items similar to techniques the user liked | Similarity estimates are weak when few users have rated an item |
| Content-based filtering | Uses Jaccard similarity over technique tags and the user's ratings of existing techniques | Depends on the quality and coverage of item metadata |
| Hybrid | Normalises user-CF and content-based scores independently, then combines them with configurable weights | Min-max normalisation is sensitive to the candidate set and does not guarantee calibrated scores |

The hybrid implementation currently blends user-based collaborative filtering and content-based ranking. Item-based CF is implemented and exposed separately in the comparison and item-explorer views.

## Project structure

```text
.
├── app.py                         # Streamlit entry point
├── data/
│   ├── items.json                 # Technique metadata
│   └── ratings.json               # User ratings
├── dashboard/
│   ├── helpers.py
│   └── recommendation_view.py     # Dashboard-to-algorithm adapter
├── pages/
│   ├── 1_Recommendations.py
│   ├── 2_Compare_Algorithms.py
│   ├── 3_Evaluation.py
│   ├── 4_Similarity.py
│   └── 5_Item_explorer.py
├── src/
│   ├── builder.py                 # Loads the JSON dataset
│   ├── similarity.py              # Cosine and Pearson similarity
│   ├── user_cf.py                 # User-based collaborative filtering
│   ├── item_cf.py                 # Item-based collaborative filtering
│   ├── content_based.py           # Tag/Jaccard recommendations
│   ├── hybrid.py                  # Weighted hybrid ranking
│   └── eval.py                    # Offline user-CF evaluation
└── tests/
    └── test_similarity.py
```

## Run locally

Requires Python 3.10 or newer.

```bash
git clone https://github.com/G0dV0id/recommendation-for-jiu-jitsu-moves.git
cd recommendation-for-jiu-jitsu-moves

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

Install dependencies and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the current unit tests:

```bash
pytest -q
```

## Evaluation and dataset caveats

The evaluation page reports:

- **MAE:** mean absolute prediction error.
- **RMSE:** root mean squared prediction error, which penalises larger errors more strongly.
- **Coverage:** the fraction of held-out ratings for which the user-CF predictor could produce a prediction.

The evaluation routine currently evaluates user-based rating prediction; it does not establish that the hybrid or item-based recommender is better. The dataset is small and sparse, so metrics are useful for repeatable experiments, not for claiming general recommendation quality.

Other current limitations:

- No real user traffic, online feedback loop, or model retraining pipeline.
- No implicit-feedback modelling or matrix factorisation.
- Cold-start behaviour is only partially addressed by content-based recommendations.
- The item similarity matrix is computed in memory and is suitable for this small dataset, not a large catalogue.

## Further work

- Add reproducible offline evaluation for item-based, content-based, and hybrid ranking.
- Compare ranking metrics such as Precision@K, Recall@K, and NDCG@K in addition to rating-prediction error.
- Add tests for recommendation outputs, cold-start cases, and hybrid score normalisation.
- Expand the dataset and document its source and annotation process.
- Cache the item-similarity matrix instead of rebuilding it during dashboard interactions.

The emphasis is on understanding the assumptions behind each method and being able to explain why two algorithms recommend different techniques—not on presenting a small dataset as a production system.
