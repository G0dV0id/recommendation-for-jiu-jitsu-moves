"""
User-based Collaborative Filtering.

Core idea: to predict how much a user would rate an item they haven't
tried, find OTHER users with similar taste (using similarity.py), and
take a weighted average of what THEY rated that item — weighted by how
similar each neighbor is to the target user.
"""

from src.similarity import cosine_similarity
from src.builder import load_ratings
from typing import Optional


"""""
    Find the k users most similar to target_user.

    Steps:
    1. Loop over every user_id in `ratings` EXCEPT target_user itself
       (comparing a user to themselves is meaningless — always 1.0)
    2. Compute sim_fn(ratings[target_user], ratings[other_user]) for each
    3. Collect as a list of (user_id, similarity_score) tuples
    4. Sort descending by similarity_score
    5. Return the top k

    Returns: list of (user_id, similarity_score), length <= k,
             sorted highest similarity first.

    Edge case to think about: what if k is larger than the number of
    other users available? What should happen?
 """
def find_k_nearest_users(target_user: str, k: int, ratings: dict, sim_fn=cosine_similarity) -> list:
    neighbours = []
    for user_id in ratings:
        if user_id == target_user:
            continue
        score = sim_fn(ratings[target_user], ratings[user_id])
        neighbours.append((user_id, score))

    neighbours.sort(key=lambda pair: pair[1], reverse=True)
    return neighbours[:k]


    """
    Predict what target_user would rate item_id, using their k nearest
    neighbors' actual ratings for that item.

    Steps:
    1. Get the k nearest neighbors via find_k_nearest_users
    2. Filter to only neighbors who actually rated item_id
       (a "similar" user who never rated this item can't help predict it)
    3. If no neighbors rated it, return None (can't predict — be explicit
       about this rather than silently returning 0, which would look like
       a real prediction of "terrible")
    4. Otherwise, compute a WEIGHTED average:
       predicted = sum(similarity_i * rating_i) / sum(similarity_i)
       for each neighbor i who rated the item

    Think about why this is weighted rather than a plain average — what
    goes wrong if you just average all k neighbors' ratings equally,
    even when some are much more similar to the target user than others?

    Returns: float prediction, or None if no neighbor rated this item.
    """
def predict_rating(target_user: str, item_id: str, ratings: dict,
                    k: int = 3, sim_fn=cosine_similarity) -> Optional[float]:
        neighbors = find_k_nearest_users(target_user, k, ratings, sim_fn)
        relevant_neighbors = [(uid, score) for uid, score in neighbors if item_id in ratings[uid]]

        if len(relevant_neighbors) == 0:
            return None

        numerator = sum(score * ratings[uid][item_id] for uid, score in relevant_neighbors)
        denominator = sum(score for uid, score in relevant_neighbors)

        if denominator == 0:
            return None

        return numerator / denominator


def recommend_user_based(target_user: str, n: int, ratings: dict,
                          k: int = 3, sim_fn=cosine_similarity) -> list:
    # Collect every item that ANY other user has rated
    all_items = set()
    for user_id, user_ratings in ratings.items():
        if user_id != target_user:
            all_items.update(user_ratings.keys())

    # Items the target user hasn't rated yet = candidates
    already_rated = set(ratings[target_user].keys())
    candidates = all_items - already_rated

    # Predict a rating for each candidate
    predictions = []
    for item_id in candidates:
        predicted = predict_rating(target_user, item_id, ratings, k, sim_fn)
        if predicted is not None:
            predictions.append((item_id, predicted))

    # Sort by predicted rating, highest first, return top n
    predictions.sort(key=lambda pair: pair[1], reverse=True)
    return predictions[:n]

if __name__ == "__main__":
    
    ratings = load_ratings()

    print("Nearest neighbors to u003:", find_k_nearest_users("u003", 3, ratings))
    print("Predicted rating u003 -> i014 (Heel Hook):",
          predict_rating("u003", "i014", ratings))
    print("Top 5 recommendations for u003:",
          recommend_user_based("u003", 5, ratings))