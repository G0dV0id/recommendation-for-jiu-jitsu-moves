import streamlit as st
from typing import cast 

from dashboard.helpers import get_user_ids
from dashboard.recommendation_view import (
    generate_recommendations,
    get_algorithm_names,
)

st.title("🥋 Recommendation Explorer")

users = get_user_ids()

if not users:
    st.error("No users found.")
    st.stop()

selected_user = cast(str, st.sidebar.selectbox(
    "User",
    users,
),
)

algorithm = st.sidebar.selectbox(
    "Algorithm",
    get_algorithm_names(),
)

similarity = st.sidebar.selectbox(
    "Similarity",
    [
        "Cosine",
        "Pearson",
    ],
)

top_n = st.sidebar.slider(
    "Top N",
    1,
    10,
    5,
)

generate = st.sidebar.button(
    "Generate Recommendations",
)

st.subheader("Configuration")

c1, c2, c3, c4 = st.columns(4)

c1.metric("User", selected_user)
c2.metric("Method", algorithm)
c3.metric("Similarity", similarity)
c4.metric("Top N", top_n)

st.divider()

if generate:

    recommendations = generate_recommendations(
        algorithm,
        selected_user,
        top_n,
        similarity,
    )

    st.subheader("Recommendations")

    for rank, item in enumerate(recommendations, start=1):

        with st.container(border=True):

            st.markdown(f"### {rank}. {item['name']}")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Score",
                item["score"],
            )

            col2.metric(
                "Difficulty",
                item["difficulty"],
            )

            col3.metric(
                "Category",
                item["category"],
            )

            st.caption("Tags")

            st.write(
                ", ".join(item["tags"])
            )