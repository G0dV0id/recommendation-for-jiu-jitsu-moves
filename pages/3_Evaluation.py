import streamlit as st
import pandas as pd

from src.builder import load_ratings
from src.eval import evaluate_user_cf

st.set_page_config(
    page_title="Evaluation Dashboard",
    layout="wide",
)

st.title("📊 Offline Evaluation Dashboard")

st.markdown(
    """
Evaluate the recommendation engine using Leave-One-Out Cross Validation.

Metrics:

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- Coverage
"""
)

ratings = load_ratings()

# ----------------------------------------
# Dataset Summary
# ----------------------------------------

total_users = len(ratings)

total_ratings = sum(
    len(r)
    for r in ratings.values()
)

rated_items = set()

for user in ratings.values():
    rated_items.update(user.keys())

total_items = len(rated_items)

st.subheader("Dataset Summary")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Users",
    total_users,
)

c2.metric(
    "Rated Items",
    total_items,
)

c3.metric(
    "Ratings",
    total_ratings,
)

st.divider()

# ----------------------------------------
# Evaluate
# ----------------------------------------

results = []

for k in [1, 2, 3, 5]:

    metrics = evaluate_user_cf(
        ratings,
        k,
    )

    results.append(
        {
            "k": k,
            "MAE": metrics["mae"],
            "RMSE": metrics["rmse"],
            "Coverage": metrics["coverage"] * 100,
            "Predictions": metrics["n"],
        }
    )

df = pd.DataFrame(results)

# ----------------------------------------
# Metrics Table
# ----------------------------------------

st.subheader("Evaluation Results")

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True,
)

st.divider()

# ----------------------------------------
# Charts
# ----------------------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("RMSE")

    rmse_df = df.set_index("k")[["RMSE"]]

    st.line_chart(
        rmse_df
    )

with col2:

    st.subheader("MAE")

    mae_df = df.set_index("k")[["MAE"]]

    st.line_chart(
        mae_df
    )

st.divider()

st.subheader("Coverage")

coverage_df = df.set_index("k")[["Coverage"]]

st.bar_chart(
    coverage_df
)

st.divider()

# ----------------------------------------
# Best Configuration
# ----------------------------------------

best = df.loc[
    df["RMSE"].idxmin()
]

st.success(
    f"""
Best Performing Neighborhood Size

k = {best['k']}

RMSE = {best['RMSE']:.3f}

MAE = {best['MAE']:.3f}

Coverage = {best['Coverage']:.1f}%
"""
)

# ----------------------------------------
# Raw Metrics
# ----------------------------------------

with st.expander("Raw Metrics"):

    st.json(results)

# ----------------------------------------
# Metric Explanations
# ----------------------------------------

with st.expander("Metric Explanations"):

    st.markdown(
        """
### MAE

Average absolute prediction error.

Lower is better.

---

### RMSE

Squares large prediction errors before averaging.

Large mistakes are penalized more heavily.

Lower is better.

---

### Coverage

Percentage of ratings the recommender was able to predict.

Higher is better.

Coverage and accuracy usually trade off against one another.
"""
    )