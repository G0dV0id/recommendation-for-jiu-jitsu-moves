import json
from pathlib import Path

try:
    DATA_DIR = Path(__file__).parent.parent / "data"
except NameError:
    DATA_DIR = Path("data")


def load_items() -> dict:
    with open(DATA_DIR / "items.json") as f:
        return json.load(f)


def load_ratings() -> dict:
    with open(DATA_DIR / "ratings.json") as f:
        raw = json.load(f)
    return {user_id: {k: v for k, v in items.items() if k != "_note"}
            for user_id, items in raw.items()}


if __name__ == "__main__":
    items = load_items()
    ratings = load_ratings()
    print(f"Loaded {len(items)} items, {len(ratings)} users")