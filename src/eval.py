"""
Offline evaluation: how ACCURATE are your predictions, really?

Up to now you've only eyeballed recommendations ("does this look
reasonable?"). That's fine for debugging, but it's not a real measure
of quality. This script does leave-one-out cross-validation:

For each (user, item, actual_rating) triple in your dataset:
  1. Temporarily HIDE that rating (pretend the user never rated it)
  2. Ask predict_rating() to guess it, using everyone else's data
  3. Compare the guess to the actual rating you hid
  4. Repeat for every rated pair in the dataset

Then aggregate the errors into two standard metrics:

MAE  (Mean Absolute Error)     = average of |predicted - actual|
     Easy to interpret: "on average, predictions are off by X stars"

RMSE (Root Mean Squared Error) = sqrt(average of (predicted - actual)^2)
     Squaring PENALIZES big misses harder than small ones — a prediction
     off by 3 stars hurts RMSE much more than 3 predictions each off by
     1 star, even though MAE would treat those as equal. RMSE is the more
     common metric in real recommender system benchmarks (e.g. the
     Netflix Prize was scored on RMSE) specifically because occasional
     wildly-wrong predictions are worse than being consistently a little off.

Given your dataset is tiny (6 users), don't expect great numbers — the
point is to have a REPEATABLE metric so you can tell if a change to
k (num neighbors) or the similarity function makes things better or worse.
"""

import math
from src.builder import load_ratings
from src.user_cf import predict_rating


def mean_absolute_error(errors: list) -> float:
    """
    errors: list of (predicted, actual) tuples.

    Steps:
    1. For each (predicted, actual) pair, compute abs(predicted - actual)
    2. Return the average of those absolute differences

    Returns: float, lower is better. 0 = perfect predictions.
    """
    return (sum(abs(predicted-actual)for predicted,actual in errors))/len(errors)


def root_mean_squared_error(errors: list) -> float:
    """
    errors: list of (predicted, actual) tuples.

    Steps:
    1. For each (predicted, actual) pair, compute (predicted - actual) ** 2
    2. Average those squared differences
    3. Take the square root of that average

    Returns: float, lower is better. 0 = perfect predictions.
    Will always be >= MAE for the same error set — think about why
    (hint: squaring amplifies larger gaps disproportionately).
    """
    return math.sqrt(sum((predicted-actual)**2 for predicted,actual in errors)/len(errors))


def evaluate_user_cf(ratings: dict, k: int = 3) -> dict:
    """
    Leave-one-out evaluation across the whole dataset.

    Steps:
    1. Create an empty list: errors = []
    2. For each user_id in ratings:
         For each item_id, actual_rating in ratings[user_id].items():
           a. Build a TEMPORARY ratings copy with this one rating removed
              (do NOT mutate the real `ratings` dict — copy it!
               tip: {uid: dict(r) for uid, r in ratings.items()} makes a
               shallow copy of every user's inner dict too, not just the
               outer one — this matters, figure out why)
           b. predicted = predict_rating(user_id, item_id, temp_ratings, k)
           c. if predicted is not None: errors.append((predicted, actual_rating))
              (skip cases where there wasn't enough data to predict at all —
               that's a coverage problem, not an accuracy problem, and
               mixing the two would distort your error metrics)
    3. Compute mae = mean_absolute_error(errors)
    4. Compute rmse = root_mean_squared_error(errors)
    5. Compute coverage = len(errors) / total_number_of_ratings_in_dataset
       (what fraction of ratings could you even attempt to predict?
        low coverage with tiny datasets is expected and worth reporting
        honestly, not hiding)

    Returns: dict like {"mae": ..., "rmse": ..., "coverage": ..., "n": ...}
    """
    errors =[]
    for user_id in ratings:
        for item_id,actual_ratings in ratings[user_id].items():
            temp_dict = {uid:dict(r) for uid,r in ratings.items()}
            del temp_dict[user_id][item_id]
            predicted = predict_rating(user_id,item_id,temp_dict,k)
            if predicted is not None:
                errors.append((predicted,actual_ratings))
    mae = mean_absolute_error(errors)
    mse = root_mean_squared_error(errors)
    total_ratings = sum(len(user_ratings) for user_ratings in ratings.values())
    coverage = len(errors)/total_ratings
    return{"mae":mae,"rmse":mse,"coverage":coverage,"n": len(errors)}



if __name__ == "__main__":
    ratings = load_ratings()

    for k in [1, 2, 3, 5]:
        results = evaluate_user_cf(ratings, k=k)
        print(f"k={k}: MAE={results['mae']:.3f}  RMSE={results['rmse']:.3f}  "
              f"coverage={results['coverage']:.1%}  (n={results['n']})")