# BJJ Recommender — Build Roadmap

Goal: build a from-scratch recommendation engine in 5 days, stdlib-only until Day 5,
treated like a real solo-engineer project — not a notebook experiment.

Rule for the week: **write the math yourself before checking a reference.**
Use AI to review your attempt, not to generate it.

---

## Day 0 — Project setup (30 min, do this first)
- [ ] `git init`, create `.gitignore` (`__pycache__/`, `.venv/`, `*.pyc`)
- [ ] Set up a virtualenv (`python -m venv .venv`)
- [ ] Confirm folder structure matches:
  ```
  bjj-recommender/
  ├── data/{items.json, ratings.json}
  ├── src/{similarity.py, user_cf.py, item_cf.py,
  │        content_based.py, hybrid.py,
  │        matrix_factorization.py, data_loader.py}
  ├── tests/
  ├── cli.py
  └── README.md
  ```
- [ ] Write `data_loader.py`: `load_items()`, `load_ratings()` — just JSON reads, keep dumb and simple
- [ ] Commit: "project skeleton + seed data"

---

## Day 1 — Similarity metrics (the foundation everything else uses)
- [ ] Implement `cosine_similarity(vec_a: dict, vec_b: dict) -> float` in `similarity.py`
  - Handle sparse vectors (users won't have rated the same items) — only compare overlapping keys
- [ ] Implement `pearson_correlation(vec_a, vec_b) -> float`
  - This corrects for users who rate everything high/low differently ("hard grader" vs "easy grader")
- [ ] By hand, on paper, compute cosine similarity between `u001` and `u005` (both fundamentals-focused — should be high). Verify your code matches.
- [ ] Write 3 unit tests in `tests/test_similarity.py`: identical vectors → 1.0, orthogonal → 0.0, a hand-computed real case
- [ ] README: 2-3 sentences — what cosine similarity measures, when it breaks (e.g. two users with only 1 overlapping item)
- [ ] Commit: "similarity metrics + tests"

---

## Day 2 — User-based Collaborative Filtering
- [ ] `find_k_nearest_users(target_user, k, ratings, sim_fn) -> list[(user_id, score)]`
- [ ] `predict_rating(target_user, item, ratings, sim_fn) -> float`
  - weighted average of neighbors' ratings for that item
- [ ] `recommend_user_based(target_user, n, ratings, sim_fn) -> list[(item_id, predicted_score)]`
  - exclude items the user already rated
- [ ] Sanity check: run for `u003` (submission hunter) — recommendations should lean toward submissions, not takedowns
- [ ] README: what "cold start" means and why this approach fails for a brand new user with 0 ratings
- [ ] Commit: "user-based CF"

---

## Day 3 — Item-based Collaborative Filtering
- [ ] `build_item_similarity_matrix(ratings) -> dict[item_id, dict[item_id, score]]`
  - precompute once — this is what makes item-based CF scale in production (Amazon-style)
- [ ] `recommend_item_based(target_user, n, ratings, item_sim_matrix) -> list[(item_id, score)]`
- [ ] Compare: run both user-based and item-based for the same user, side by side, note where they disagree and why
- [ ] README: why item-based tends to be more stable than user-based as data grows (item similarity changes slowly; user tastes/counts churn faster)
- [ ] Commit: "item-based CF + comparison"

---

## Day 4 — Content-based filtering + Hybrid
- [ ] `content_similarity(item_a, item_b, items) -> float`
  - Jaccard similarity on the `tags` sets is enough — don't overbuild this
- [ ] `recommend_content_based(target_user, n, ratings, items) -> list[(item_id, score)]`
  - score = avg similarity to items the user rated highly
- [ ] Test cold-start: create a fake new user with 1 rating, confirm content-based still returns sane results when CF would fail
- [ ] `hybrid_recommend(target_user, n, ratings, items, weights={"cf": 0.6, "content": 0.4})`
  - simple weighted sum of normalized scores from each method
- [ ] README: explain the cold-start problem and how hybrid mitigates it
- [ ] Commit: "content-based + hybrid fusion"

---

## Day 5 — Matrix Factorization + CLI + ship it
- [ ] Introduce `numpy` here (first and only new dependency)
- [ ] `matrix_factorization.py`: implement SGD-based latent factor model
  - initialize user/item latent vectors randomly (small dimension, e.g. 3-5)
  - loop: predict = dot(user_vec, item_vec), compute error, update both vectors via gradient step
  - add regularization term (prevents overfitting to sparse data)
- [ ] Compare MF recommendations vs CF vs content-based for the same user — write down what differs and why
- [ ] Build `cli.py`:
  - `recommend <user_id> [--method user|item|content|hybrid|mf] [--n 5]`
  - `explain <user_id> <item_id>` → why this was/wasn't recommended
  - `list-items`, `list-users`
- [ ] Final README pass:
  - Architecture overview (one diagram or ASCII sketch of the pipeline)
  - The evolution story: similarity → CF → content-based → hybrid → MF
  - Known limitations (small dataset, no implicit feedback, no online learning)
- [ ] Tag a release: `git tag v1.0`

---

## "Real production" extras (optional, only if Day 1-5 finished early)
- [ ] Swap JSON files for SQLite (schema: `users`, `items`, `ratings` tables)
- [ ] Add logging (which method served which recommendation, for later evaluation)
- [ ] Basic offline eval: hold out 20% of ratings, measure prediction error (MAE/RMSE) per method
- [ ] Wrap in a minimal FastAPI endpoint (`GET /recommend/{user_id}`) — 30-min bonus, not the point of the week
- [ ] Write a short blog-style writeup — strong portfolio + interview material

---

## Definition of done (per day)
A day isn't done until:
1. The code runs on the seed dataset without errors
2. At least one hand-verified test case passes
3. The README has 2-3 sentences on the concept, in your own words
4. It's committed to git with a clear message