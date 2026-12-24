"""
Item-based Collaborative Filtering.

Core idea: instead of comparing USERS to find similar people, compare
ITEMS to find similar things — where "similar items" means "items that
tend to get rated similarly by the same people." Then recommend items
similar to ones the target user already rated highly.

Key difference from user_cf.py: item similarity is computed ONCE (a full
item x item matrix) and reused for every recommendation query, rather
than recomputed per user. This is what makes item-based CF scale better
in production — items change far less often than users' rating history.
"""

from src.similarity import cosine_similarity


def build_item_vectors(ratings: dict) -> dict:
    """
    Flip the ratings matrix: instead of {user_id: {item_id: rating}},
    build {item_id: {user_id: rating}} — a "vector" per item, where each
    user who rated it is a dimension.

    This is what lets you reuse cosine_similarity() unchanged — it just
    needs two dicts, it doesn't care whether the keys are user_ids or
    item_ids.

    Steps:
    1. Create an empty dict: item_vectors = {}
    2. Loop over ratings.items() -> (user_id, user_ratings)
    3. Loop over user_ratings.items() -> (item_id, rating)
    4. Make sure item_vectors[item_id] exists (create {} if not seen yet)
    5. Set item_vectors[item_id][user_id] = rating

    Returns: {item_id: {user_id: rating, ...}, ...}
    """
    item_vectors ={}
    for user_id, user_ratings in ratings.items():
        for item_id,rating in user_ratings.items():
            if(item_id not in item_vectors):
                item_vectors[item_id]={}

            item_vectors[item_id][user_id]=rating
    return item_vectors


def build_item_similarity_matrix(ratings: dict, sim_fn=cosine_similarity) -> dict:
    """
    Precompute similarity between EVERY pair of items, once.

    Steps:
    1. Get item_vectors = build_item_vectors(ratings)
    2. Create empty dict: sim_matrix = {}
    3. For every item_a in item_vectors:
         For every item_b in item_vectors:
           if item_a == item_b: skip (or you could set it to 1.0 — your call)
           compute sim_fn(item_vectors[item_a], item_vectors[item_b])
           store it: sim_matrix[item_a][item_b] = score
             (make sure sim_matrix[item_a] exists first, like step 4 above)

    Notice this is O(items^2) comparisons — fine for 24 items, would NOT
    be fine for a million-item catalog. Worth noting in your README why
    real systems use approximations (locality-sensitive hashing, etc.)
    for this at scale.

    Returns: {item_a: {item_b: similarity_score, ...}, ...}
             a full item x item similarity lookup table
        
    """
    item_vectors = build_item_vectors(ratings)
    sim_matrix ={}
    for item_a in item_vectors:
        sim_matrix[item_a]={}
        for item_b in item_vectors:
            if item_a==item_b:
                continue
            sim_matrix[item_a][item_b]= sim_fn(item_vectors[item_a],item_vectors[item_b]) 
    return sim_matrix


def recommend_item_based(target_user: str, n: int, ratings: dict,
                          item_sim_matrix: dict) -> list:
    """
    Recommend items similar to ones target_user already rated highly.

    Steps:
    1. Get the items target_user has already rated: ratings[target_user]
    2. Build a running score dict for candidate items NOT yet rated:
       candidate_scores = {}
    3. For each item the user rated (call it rated_item, with their rating):
         For each OTHER item (call it candidate) in
         item_sim_matrix[rated_item] that the user hasn't rated yet:
           similarity = item_sim_matrix[rated_item][candidate]
           contribution = similarity * their_rating_of(rated_item)
           accumulate this into candidate_scores[candidate]
           (add to existing value if present, else start it)

       This is the same "weighted by similarity" idea as predict_rating —
       an item similar to something they rated 5/5 should score higher
       than one similar to something they rated 2/5.
    4. Sort candidate_scores by score descending, return top n as
       (item_id, score) tuples

    Returns: list of (item_id, score), length <= n
    """
    target_ratings = ratings[target_user]
    candidate_scores ={}

    for rated_item,user_ratings in target_ratings.items():
        for candidate in item_sim_matrix[rated_item]:
            if candidate in target_ratings:
                continue
            similarity =item_sim_matrix[rated_item][candidate]
            contribution = similarity*user_ratings
            if candidate not in candidate_scores:
                candidate_scores[candidate]=0
            candidate_scores[candidate]+=contribution
    predictions=sorted(candidate_scores.items(),key=lambda pair:pair[1],reverse=True)
    return predictions[:n] 



if __name__ == "__main__":
    from src.builder import load_ratings

    ratings = load_ratings()

    item_sim_matrix = build_item_similarity_matrix(ratings)
    print("Items similar to i007 (Armbar):", item_sim_matrix.get("i007"))

    print("Top 5 item-based recs for u003:",
          recommend_item_based("u003", 5, ratings, item_sim_matrix))