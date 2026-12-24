"""
Content-based Filtering.

Core idea: instead of using OTHER USERS' ratings (collaborative filtering),
use each item's own FEATURES (tags) to find similar items. Recommend items
whose tags overlap with items the target user already rated highly.

This solves the cold-start problem that both user_cf and item_cf suffer
from: a brand new user with only 1 rating has no meaningful similarity to
other users (user_cf) and barely any signal for item_sim_matrix rows
(item_cf) — but content-based filtering works fine with even a single
data point, since it's reasoning about item PROPERTIES, not behavior
patterns across many users.
"""


"""
    Jaccard similarity = |intersection| / |union|

    Unlike cosine similarity (which needs numeric vectors), tags are just
    a list of strings — there's no "rating" to multiply, only "does this
    tag appear in both lists or not." Jaccard measures overlap between
    two SETS directly, which is the right tool here.

    Steps:
    1. Convert both lists to sets
    2. intersection = tags shared by both
    3. union = all tags present in either
    4. Return len(intersection) / len(union)
    5. Handle the edge case: what if both tag lists are empty?
       (union would be empty too — divide by zero)

    Returns: float in [0, 1]. 1.0 = identical tag sets, 0.0 = no overlap.

    Example: i007 (Armbar) tags = ["joint-lock", "arm", "fundamental"]
             i010 (Kimura) tags = ["joint-lock", "arm", "shoulder"]
             intersection = {"joint-lock", "arm"} -> size 2
             union = {"joint-lock", "arm", "fundamental", "shoulder"} -> size 4
             jaccard = 2/4 = 0.5
    """
def jaccard_similarity(tags_a: list, tags_b: list) -> float:
    set_a = set(tags_a)
    set_b = set(tags_b)
    common = set_a & set_b
    all_tags = set_a | set_b

    if len(all_tags) == 0:
            return 0.0

    return len(common) / len(all_tags)


def recommend_content_based(target_user: str, n: int, ratings: dict, items: dict) -> list:
    target_ratings = ratings[target_user]
    candidate_scores = {}

    for item_id, user_rating in target_ratings.items():
        for candidate in items:
            if candidate in target_ratings or candidate == item_id:
                continue

            similarity = jaccard_similarity(items[item_id]["tags"], items[candidate]["tags"])
            contribution = similarity * (user_rating / 5)

            if candidate not in candidate_scores:
                candidate_scores[candidate] = 0
            candidate_scores[candidate] += contribution

    predictions = sorted(candidate_scores.items(), key=lambda pair: pair[1], reverse=True)
    return predictions[:n]
    

def hybrid_recommend(target_user: str, n: int, ratings: dict, items: dict,
                      cf_weight: float = 0.6, content_weight: float = 0.4) -> list:
    """
    Blend user-based CF and content-based recommendations into one
    ranked list — same idea as Reciprocal Rank Fusion from Atlas, just a
    simpler weighted-sum version instead of rank-based fusion.

    Steps:
    1. Get recommendations from BOTH methods, asking for MORE than n from
       each (e.g. n*2) so you have enough candidates to blend and re-rank
       — e.g. recommend_user_based(target_user, n*2, ratings) and
       recommend_content_based(target_user, n*2, ratings, items)
    2. The two methods return scores on DIFFERENT scales (CF predicts
       ~1-5 ratings, content-based produces weighted Jaccard scores,
       likely much smaller numbers). You cannot just add them directly —
       you must NORMALIZE each method's scores to a common range first
       (e.g. 0-1) before combining. Look up min-max normalization:
       normalized = (score - min_score) / (max_score - min_score)
       Do this separately for each method's result set.
    3. Combine: for each item appearing in either list,
       final_score = cf_weight * normalized_cf_score
                    + content_weight * normalized_content_score
       (an item that only appears in ONE list still gets included —
        treat its missing score as 0 for the other method)
    4. Sort by final_score descending, return top n

    Returns: list of (item_id, final_score), length <= n
    """
    raise NotImplementedError


if __name__ == "__main__":
    from src.builder import load_ratings, load_items

    ratings = load_ratings()
    items = load_items()

    print("Jaccard(Armbar, Kimura):",
          jaccard_similarity(items["i007"]["tags"], items["i010"]["tags"]))

    print("Content-based recs for u003:",
          recommend_content_based("u003", 5, ratings, items))

    print("Hybrid recs for u003:",
          hybrid_recommend("u003", 5, ratings, items))