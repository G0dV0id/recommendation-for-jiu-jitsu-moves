# dashboard/helpers.py

from src.builder import load_items, load_ratings

def get_items():
    """Load item metadata once."""
    return load_items()


def get_ratings():
    """Load all user ratings."""
    return load_ratings()


def get_user_ids():
    """
    Returns:
        list[str]
    """
    ratings = get_ratings()
    return sorted(ratings.keys())