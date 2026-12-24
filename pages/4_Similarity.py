import streamlit as st
import pandas as pd

from src.builder import (load_items,load_ratings,)
from src.similarity import (
    cosine_similarity,
    pearson_correlation,
)

st.set_page_config(
    page_title="Similarity Explorer",
    layout="wide",
)

st.title("🔍 Similarity Explorer")

st.markdown(
    """
Compare two users using Cosine Similarity and Pearson Correlation.

Also inspect the ratings they have in common.
"""
)

ratings = load_ratings()

users = sorted(ratings.keys())

items = load_items()

# -------------------------------------------------------
# Sidebar
# -------------------------------------------------------

user_a = st.sidebar.selectbox(
    "User A",
    users,
    index=0,
)

user_b = st.sidebar.selectbox(
    "User B",
    users,
    index=1,
)

compare = st.sidebar.button(
    "Compare Users",
    use_container_width=True,
)

if compare:

    ratings_a = ratings[user_a]
    ratings_b = ratings[user_b]

    cosine = cosine_similarity(
        ratings_a,
        ratings_b,
    )

    pearson = pearson_correlation(
        ratings_a,
        ratings_b,
    )

    st.subheader("Similarity Scores")

    c1, c2 = st.columns(2)

    c1.metric(
        "Cosine Similarity",
        f"{cosine:.3f}",
    )

    c2.metric(
        "Pearson Correlation",
        f"{pearson:.3f}",
    )

    st.divider()

    common_items = sorted(
        set(ratings_a.keys()) &
        set(ratings_b.keys())
    )

    st.subheader("Common Rated Techniques")

    if not common_items:

        st.warning(
            "These users have no common ratings."
        )

    else:

        table = []

        for item in common_items:

            table.append(
                {
                    "Technique": items[item]["name"],
                    user_a: ratings_a[item],
                    user_b: ratings_b[item],
                    "Difference": abs(
                        ratings_a[item] -
                        ratings_b[item]
                    ),
                }
            )

        df = pd.DataFrame(table)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
        )

        st.divider()

        st.subheader("Rating Comparison")

        chart = df.set_index("Technique")[
            [user_a, user_b]
        ]

        st.bar_chart(chart)

        st.divider()

        with st.expander("Interpretation"):

            st.markdown(
                f"""
### Cosine Similarity

Measures how similarly the two users rate
the same techniques.

Current value:

**{cosine:.3f}**

---

### Pearson Correlation

Measures whether the users have the same
rating behaviour after removing personal
rating bias.

Current value:

**{pearson:.3f}**

Positive values indicate similar taste.

Negative values indicate opposite taste.

Values near zero indicate little correlation.
"""
            )

else:

    st.info(
        "Choose two users and click **Compare Users**."
    )