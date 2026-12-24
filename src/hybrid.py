from .user_cf import recommend_user_based
from .content_based import recommend_content_based

def hybrid_recommend(target_user: str, n: int, ratings: dict, items: dict,
                      cf_weight: float = 0.6, content_weight: float = 0.4) -> list:

    # Step 1 — get more candidates than we need from each method
    cf_results = recommend_user_based(target_user, n * 2, ratings)
    content_results = recommend_content_based(target_user, n * 2, ratings, items)

    # Step 2 — normalize each method's scores to [0, 1] independently
    def normalize(results):
        if not results:
            return {}
        scores = [score for _, score in results]
        min_s, max_s = min(scores), max(scores)
        if max_s == min_s:
            # all scores identical — avoid divide by zero, treat as equally good
            return {item_id: 1.0 for item_id, _ in results}
        return {
            item_id: (score - min_s) / (max_s - min_s)
            for item_id, score in results
        }

    cf_normalized = normalize(cf_results)
    content_normalized = normalize(content_results)

    # Step 3 — combine into one score per item, using 0 if missing from a method
    all_candidates = set(cf_normalized.keys()) | set(content_normalized.keys())
    final_scores = {}
    for item_id in all_candidates:
        cf_score = cf_normalized.get(item_id, 0)
        content_score = content_normalized.get(item_id, 0)
        final_scores[item_id] = (cf_weight * cf_score) + (content_weight * content_score)

    # Step 4 — sort and return top n
    predictions = sorted(final_scores.items(), key=lambda pair: pair[1], reverse=True)
    return predictions[:n]
if __name__=="__main__":
    from src.builder import load_ratings,load_items
    ratings =load_ratings()
    items = load_items()
    print("Hybrid results for u001",hybrid_recommend("u001",5,ratings,items))