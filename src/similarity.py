"""
Similarity metrics between two users' rating vectors.

Both vectors are dicts: {item_id: rating}. Users won't have rated the same
items, so you can only compare the OVERLAPPING item_ids between two users.
If there's no overlap, similarity is undefined — decide how you want to
handle that (return 0.0? raise an error? your call, but be deliberate).
"""
import math



def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    """
    Cosine similarity = (A . B) / (||A|| * ||B||)
    Steps:
    1. Find the shared item_ids between vec_a and vec_b (only these count)
    2. Compute the dot product using only those shared items
    3. Compute the magnitude (L2 norm) of each vector — using only shared
       items, or the full vector? Think about which makes more sense and
       why, then check your reasoning against the answer when you're done.
    4. Return dot_product / (magnitude_a * magnitude_b)
    5. Handle the divide-by-zero case (no overlap, or a zero vector)

    Returns a float in roughly [-1, 1] for real rating data (ratings are
    positive, so in practice you'll see [0, 1]).
    """
    sharedkeys = set(vec_a.keys())& set(vec_b.keys())
    if not sharedkeys:
        return 0.0

    dot = sum(vec_a[k]*vec_b[k] for k in sharedkeys)
    mag_a =math.sqrt(sum(vec_a[k]**2 for k in sharedkeys))
    mag_b =math.sqrt(sum(vec_b[k]**2 for k in sharedkeys))
    if mag_a==0 or mag_b==0:
        return 0.0

    return dot/(mag_a*mag_b)



def pearson_correlation(vec_a: dict, vec_b: dict) -> float:
    """
    Pearson correlation — like cosine similarity, but first subtracts each
    user's OWN average rating from their ratings before comparing.

    Why this matters: a user who rates everything 4-5 ("easy grader") and
    a user who rates everything 1-2 ("hard grader") might actually agree
    on relative preference, but raw cosine similarity would score them as
    dissimilar. Pearson corrects for this by centering each vector on its
    own mean first.

    Steps:
    1. Find shared item_ids between vec_a and vec_b
    2. Compute mean_a = average of vec_a's ratings on shared items
       (again: shared items only, or all of a user's ratings? decide and
       be consistent — try shared-only first, it's the more common approach)
    3. Center: for each shared item, compute (rating_a - mean_a) and
       (rating_b - mean_b)
    4. Return cosine similarity of the CENTERED vectors
       (you can literally reuse your cosine_similarity logic here, or
       inline the same dot-product/magnitude math)

    Returns a float in [-1, 1]. 1 = perfectly correlated preferences,
    -1 = perfectly opposite, 0 = no linear relationship.
    """
    sharedkeys = set(vec_a.keys())& set(vec_b.keys())
    if not sharedkeys:
        return 0
    mean_a = sum(vec_a[k] for k in sharedkeys)/len(sharedkeys)
    mean_b = sum(vec_b[k] for k in sharedkeys)/len(sharedkeys)
    centred_vec_a = {k:vec_a[k]- mean_a for k in sharedkeys}
    centred_vec_b = {k:vec_b[k]- mean_b for k in sharedkeys}

    return cosine_similarity(centred_vec_a,centred_vec_b)


if __name__ == "__main__":
    # Hand-verify these before trusting your implementation elsewhere.
    identical = {"i001": 5, "i002": 3}
    same = {"i001": 5, "i002": 3}
    print("Identical vectors (expect 1.0):", cosine_similarity(identical, same))

    orthogonal_a = {"i001": 1, "i002": 0}
    orthogonal_b = {"i001": 0, "i002": 1}
    print("Orthogonal (expect 0.0):", cosine_similarity(orthogonal_a, orthogonal_b))


    #print(pearson_correlation(ratings["u0001"],ratings["u0005"]))
    # Now try a real case from the dataset — compute u001 vs u005 by hand
    # first (both are fundamentals-focused users), then check it matches.