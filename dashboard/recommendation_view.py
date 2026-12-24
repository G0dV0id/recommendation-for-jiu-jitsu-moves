"""
dashboard/recommendation_view.py

Acts as the bridge between Streamlit and the recommendation engine.
"""

from src.builder import load_items, load_ratings
from src.similarity import cosine_similarity, pearson_correlation

from src.user_cf import recommend_user_based
from src.item_cf import (
    recommend_item_based,
    build_item_similarity_matrix,
)
from src.content_based import recommend_content_based
from src.hybrid import hybrid_recommend


def get_algorithm_names():
    return [
        "User CF",
        "Item CF",
        "Content Based",
        "Hybrid",
    ]


def get_similarity_function(name: str):
    if name == "Cosine":
        return cosine_similarity

    if name == "Pearson":
        return pearson_correlation

    raise ValueError(f"Unknown similarity function: {name}")


def generate_recommendations(
    algorithm: str,
    user_id: str,
    top_n: int,
    similarity_name: str,
):

    ratings = load_ratings()
    items = load_items()

    sim_fn = get_similarity_function(similarity_name)

    if algorithm == "User CF":

        recommendations = recommend_user_based(
            target_user=user_id,
            n=top_n,
            ratings=ratings,
            sim_fn=sim_fn,
        )

    elif algorithm == "Item CF":

        item_matrix = build_item_similarity_matrix(
            ratings,
            sim_fn=sim_fn,
        )

        recommendations = recommend_item_based(
            target_user=user_id,
            n=top_n,
            ratings=ratings,
            item_sim_matrix=item_matrix,
        )

    elif algorithm == "Content Based":

        recommendations = recommend_content_based(
            target_user=user_id,
            n=top_n,
            ratings=ratings,
            items=items,
        )

    else:

        recommendations = hybrid_recommend(
            target_user=user_id,
            n=top_n,
            ratings=ratings,
            items=items,
        )

    return format_recommendations(
        recommendations,
        items,
    )


def format_recommendations(
    recommendations,
    items,
):

    formatted = []

    for item_id, score in recommendations:

        item = items[item_id]

        formatted.append(
            {
                "id": item_id,
                "name": item["name"],
                "category": item["category"],
                "difficulty": item["difficulty"],
                "tags": item["tags"],
                "score": round(score, 3),
            }
        )

    return formatted