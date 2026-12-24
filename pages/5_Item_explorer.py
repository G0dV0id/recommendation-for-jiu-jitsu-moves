import streamlit as st
import pandas as pd

from src.builder import (
    load_items,
    load_ratings,
)

from src.item_cf import (
    build_item_similarity_matrix,
)

from src.similarity import (
    cosine_similarity,
    pearson_correlation,
)

st.set_page_config(
    page_title="Item Explorer",
    layout="wide",
)

st.title("🥋 Item Explorer")

st.markdown("""
Inspect a BJJ technique and discover which techniques
are considered most similar according to Item-Based
Collaborative Filtering.
""")

items = load_items()
ratings = load_ratings()

item_matrix = build_item_similarity_matrix(ratings)

item_ids = sorted(items.keys())

selected_item = st.sidebar.selectbox(
    "Technique",
    item_ids,
    format_func=lambda x: items[x]["name"],
)

similarity_metric = st.sidebar.selectbox(
    "Similarity Metric",
    [
        "Cosine",
        "Pearson",
    ],
)

top_n = st.sidebar.slider(
    "Top Similar Items",
    1,
    10,
    5,
)

# --------------------------------------------------------
# Metadata
# --------------------------------------------------------

item = items[selected_item]

st.subheader(item["name"])

c1, c2 = st.columns(2)

with c1:

    st.metric(
        "Difficulty",
        item["difficulty"],
    )

with c2:

    st.metric(
        "Category",
        item["category"],
    )

st.write("### Tags")

st.write(", ".join(item["tags"]))

st.divider()

# --------------------------------------------------------
# Similar Items
# --------------------------------------------------------

st.subheader("Most Similar Techniques")

similar_items = sorted(
    item_matrix[selected_item].items(),
    key=lambda x: x[1],
    reverse=True,
)

similar_items = similar_items[:top_n]

rows = []

for item_id, similarity in similar_items:

    rows.append(
        {
            "Technique": items[item_id]["name"],
            "Similarity": round(similarity, 3),
            "Category": items[item_id]["category"],
            "Difficulty": items[item_id]["difficulty"],
        }
    )

df = pd.DataFrame(rows)

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True,
)

st.bar_chart(
    df.set_index("Technique")["Similarity"]
)

st.divider()

# --------------------------------------------------------
# Compare Tags
# --------------------------------------------------------

st.subheader("Tag Comparison")

comparison_item = st.selectbox(
    "Compare With",
    item_ids,
    index=0,
    format_func=lambda x: items[x]["name"],
)

left, right = st.columns(2)

with left:

    st.markdown(f"### {item['name']}")

    st.write(item["tags"])

with right:

    st.markdown(f"### {items[comparison_item]['name']}")

    st.write(items[comparison_item]["tags"])

st.divider()

# --------------------------------------------------------
# Direct Similarity
# --------------------------------------------------------

st.subheader("Direct Similarity")

cos = cosine_similarity(
    build_item_similarity_matrix(ratings)[selected_item],
    build_item_similarity_matrix(ratings)[comparison_item],
)

pear = pearson_correlation(
    build_item_similarity_matrix(ratings)[selected_item],
    build_item_similarity_matrix(ratings)[comparison_item],
)

c1, c2 = st.columns(2)

c1.metric(
    "Cosine",
    round(cos, 3),
)

c2.metric(
    "Pearson",
    round(pear, 3),
)

st.divider()

with st.expander("How Item-Based CF Works"):

    st.markdown("""
Item-Based Collaborative Filtering compares **items** instead of users.

Each item is represented by a vector of user ratings.
""")
