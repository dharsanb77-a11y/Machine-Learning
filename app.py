"""Streamlit frontend for the KNN Content Recommendation System.

Deploy directly on Streamlit Community Cloud with app.py as the entry point.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data_loader import (
    DatasetLoadError,
    get_updated_csv_bytes,
    load_and_process_dataset,
)
from ml_model import (
    KNNModelBundle,
    RecommendationInputError,
    predict_and_recommend,
    train_knn_pipeline,
)

DATASET_PATH = Path(__file__).parent / "content_recommendation.csv"

st.set_page_config(
    page_title="NeighborPick — KNN Content Recommender",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, refined styling aligned with Streamlit theme tokens
st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        h1, h2, h3 {
            letter-spacing: -0.02em;
            color: #0F172A;
        }
        .section-caption {
            color: #64748B;
            font-size: 0.95rem;
            margin-top: -0.4rem;
            margin-bottom: 1.5rem;
        }
        .metric-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-bottom: 1.5rem;
        }
        .metric-label {
            font-size: 0.78rem;
            color: #64748B;
            margin-bottom: 0.2rem;
        }
        .metric-value {
            font-size: 1.35rem;
            font-weight: 600;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
        }
        .rec-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 0.85rem;
        }
        .rec-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
            margin-bottom: 0.35rem;
        }
        .rec-title {
            font-size: 1.05rem;
            font-weight: 600;
            color: #0F172A;
        }
        .rec-rank {
            font-family: monospace;
            font-size: 0.82rem;
            color: #1D4ED8;
            margin-right: 0.5rem;
        }
        .rec-distance {
            font-family: monospace;
            font-size: 0.82rem;
            color: #475569;
            white-space: nowrap;
        }
        .rec-meta {
            font-size: 0.86rem;
            color: #64748B;
            margin-bottom: 0.7rem;
        }
        .rec-stats {
            display: flex;
            flex-wrap: wrap;
            gap: 1.25rem;
            font-size: 0.82rem;
            color: #334155;
            font-variant-numeric: tabular-nums;
            border-top: 1px solid #F1F5F9;
            padding-top: 0.65rem;
        }
        .rec-stats span strong {
            color: #0F172A;
            font-weight: 600;
        }
        @media (max-width: 768px) {
            .metric-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_default_dataset(path_str: str) -> pd.DataFrame:
    return load_and_process_dataset(path_str)


@st.cache_resource(show_spinner=False)
def build_model_bundle(dataset: pd.DataFrame) -> KNNModelBundle:
    return train_knn_pipeline(dataset)


def format_number(value: int) -> str:
    return f"{value:,}"


def apply_preset(title: str, content_type: str, subcategory: str) -> None:
    st.session_state["input_title"] = title
    st.session_state["input_type"] = content_type
    st.session_state["input_subcategory"] = subcategory


def init_session_state() -> None:
    defaults = {
        "input_title": "",
        "input_type": "",
        "input_subcategory": "",
        "last_result": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def main() -> None:
    init_session_state()

    # Header
    st.title("NeighborPick")
    st.markdown(
        '<p class="section-caption">'
        "K-Nearest Neighbors content recommendation powered by content_recommendation.csv"
        "</p>",
        unsafe_allow_html=True,
    )

    # Sidebar: Dataset & Model Controls
    with st.sidebar:
        st.subheader("Data & Model Settings")
        uploaded_csv = st.file_uploader(
            "Upload custom CSV (optional)",
            type=["csv"],
            help="Must match the 10 columns in content_recommendation.csv.",
        )

        try:
            if uploaded_csv is not None:
                dataset = load_and_process_dataset(uploaded_csv)
                st.success(f"Loaded custom file ({len(dataset)} rows)")
            else:
                dataset = load_default_dataset(str(DATASET_PATH))
        except DatasetLoadError as exc:
            st.error(f"Dataset error: {exc}")
            st.stop()

        bundle = build_model_bundle(dataset)

        st.divider()
        st.subheader("Neighbors (K)")
        selected_k = st.slider(
            "Select K value",
            min_value=1,
            max_value=bundle.max_k,
            value=bundle.best_k,
            help=f"Best K from evaluation loop is {bundle.best_k} ({bundle.best_accuracy:.0%} test accuracy).",
        )
        if selected_k == bundle.best_k:
            st.caption(f"Using optimal Best K = {bundle.best_k} ({bundle.best_accuracy:.0%} accuracy).")
        else:
            matched_acc = next(
                (acc for k_val, acc in bundle.k_scores if k_val == selected_k),
                bundle.best_accuracy,
            )
            st.caption(f"Manual K = {selected_k} ({matched_acc:.0%} test accuracy). Best K is {bundle.best_k}.")

        st.divider()
        st.caption(
            f"Records: {len(dataset)} · Train split: {len(bundle.train_x)} · "
            f"Test split: {len(bundle.test_x)} · Categories: {len(bundle.known_categories)}"
        )

    # Main Navigation Tabs
    tab_recommend, tab_metrics, tab_dataset = st.tabs(
        ["Recommend", "Model Metrics", "Dataset Explorer"]
    )

    # ------------------------------------------------------------------
    # TAB 1: RECOMMEND
    # ------------------------------------------------------------------
    with tab_recommend:
        st.markdown("### Try a Sample Input")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            if st.button("Chatgpt Astra 6.3 · AI", use_container_width=True):
                apply_preset("Chatgpt Astra 6.3", "Tutorial", "AI")
        with p2:
            if st.button("FastAPI Guide · Code", use_container_width=True):
                apply_preset("FastAPI Crash Course", "Tutorial", "Programming")
        with p3:
            if st.button("Chennai Clips · Comedy", use_container_width=True):
                apply_preset("Chennai Comedy Clips", "Short Video", "Tamil Comedy")
        with p4:
            if st.button("Ooty Trip · Travel", use_container_width=True):
                apply_preset("Ooty Weekend Trip", "Vlog", "Travel Vlog")

        st.divider()
        left_col, right_col = st.columns([1.05, 1.45], gap="large")

        with left_col:
            st.markdown("### Content Details")
            st.caption("Enter a title, content type, and subcategory to predict its category and find similar items.")

            with st.form("recommendation_form", clear_on_submit=False):
                title_input = st.text_input(
                    "Content Title",
                    key="input_title",
                    placeholder="e.g., Chatgpt Astra 6.3 or Python Basics",
                )
                type_input = st.text_input(
                    "Content Type",
                    key="input_type",
                    placeholder="e.g., Tutorial, Short Video, Movie Clip, Vlog",
                    help="Known types: " + ", ".join(bundle.known_content_types),
                )
                sub_input = st.text_input(
                    "Subcategory",
                    key="input_subcategory",
                    placeholder="e.g., AI, Programming, Tamil Comedy, Travel Vlog",
                    help="Examples: " + ", ".join(bundle.known_subcategories[:12]) + "...",
                )

                btn_col1, btn_col2 = st.columns([1.6, 1])
                with btn_col1:
                    submitted = st.form_submit_button(
                        "Get Recommendations",
                        type="primary",
                        use_container_width=True,
                    )
                with btn_col2:
                    cleared = st.form_submit_button(
                        "Clear",
                        use_container_width=True,
                    )

            with st.expander("View available Content Types & Subcategories"):
                st.write("**Content Types:**", ", ".join(bundle.known_content_types))
                st.write("**Subcategories:**", ", ".join(bundle.known_subcategories))

            if cleared:
                st.session_state["last_result"] = None
                apply_preset("", "", "")
                st.rerun()

            if submitted:
                try:
                    result = predict_and_recommend(
                        bundle=bundle,
                        title=title_input,
                        content_type=type_input,
                        subcategory=sub_input,
                        k=selected_k,
                    )
                    st.session_state["last_result"] = result
                except RecommendationInputError as exc:
                    st.session_state["last_result"] = None
                    st.error(str(exc))

        with right_col:
            st.markdown("### Recommendation Results")
            result = st.session_state.get("last_result")

            if result is None:
                st.info(
                    "Fill in Content Title, Content Type, and Subcategory on the left "
                    "(or click a sample input above) and select **Get Recommendations**."
                )
            else:
                for warning_msg in result.warnings:
                    st.warning(warning_msg)

                st.success(
                    f"Predicted category: **{result.predicted_category}** "
                    f"based on the {result.selected_k} nearest neighbor(s)."
                )

                # Compact metric strip
                avg_dist = sum(r.distance for r in result.recommendations) / len(result.recommendations)
                st.markdown(
                    f"""
                    <div class="metric-strip">
                        <div>
                            <div class="metric-label">Predicted Category</div>
                            <div class="metric-value">{result.predicted_category}</div>
                        </div>
                        <div>
                            <div class="metric-label">Neighbors (K)</div>
                            <div class="metric-value">{result.selected_k}</div>
                        </div>
                        <div>
                            <div class="metric-label">Avg. Distance</div>
                            <div class="metric-value">{avg_dist:.3f}</div>
                        </div>
                        <div>
                            <div class="metric-label">Model Accuracy</div>
                            <div class="metric-value">{bundle.best_accuracy:.0%}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                for item in result.recommendations:
                    st.markdown(
                        f"""
                        <div class="rec-card">
                            <div class="rec-header">
                                <div class="rec-title">
                                    <span class="rec-rank">{item.rank:02d}</span>{item.title}
                                </div>
                                <div class="rec-distance">d = {item.distance:.3f}</div>
                            </div>
                            <div class="rec-meta">
                                {item.content_type} · {item.category} · {item.subcategory} · {item.match_reason}
                            </div>
                            <div class="rec-stats">
                                <span>Views <strong>{format_number(item.views)}</strong></span>
                                <span>Likes <strong>{format_number(item.likes)}</strong></span>
                                <span>Comments <strong>{format_number(item.comments)}</strong></span>
                                <span>Shares <strong>{format_number(item.shares)}</strong></span>
                                <span>Reposts <strong>{format_number(item.reposts)}</strong></span>
                                <span>Popularity <strong>{item.popularity_score:.3f}</strong></span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                with st.expander("Neighbor Category Votes"):
                    vote_df = pd.DataFrame(
                        [
                            {"Category": cat, "Votes": count}
                            for cat, count in result.vote_breakdown.items()
                        ]
                    )
                    st.dataframe(vote_df, hide_index=True, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: MODEL METRICS
    # ------------------------------------------------------------------
    with tab_metrics:
        st.markdown("### K-Value Accuracy Evaluation (K = 1 to 20)")
        st.caption(
            "Exact train_test_split(test_size=0.5, random_state=3) sweep using "
            "KNeighborsClassifier on one-hot encoded title, content_type, and subcategory."
        )

        st.markdown(
            f"""
            <div class="metric-strip">
                <div>
                    <div class="metric-label">Best K</div>
                    <div class="metric-value">{bundle.best_k}</div>
                </div>
                <div>
                    <div class="metric-label">Best Accuracy</div>
                    <div class="metric-value">{bundle.best_accuracy:.0%}</div>
                </div>
                <div>
                    <div class="metric-label">Feature Columns</div>
                    <div class="metric-value">{len(bundle.feature_columns)}</div>
                </div>
                <div>
                    <div class="metric-label">Train / Test Split</div>
                    <div class="metric-value">{len(bundle.train_x)} / {len(bundle.test_x)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ks = [pair[0] for pair in bundle.k_scores]
        accs = [pair[1] for pair in bundle.k_scores]

        chart_col1, chart_col2 = st.columns([1.45, 1], gap="large")
        with chart_col1:
            fig, ax = plt.subplots(figsize=(7.2, 3.8))
            ax.plot(ks, accs, color="#1D4ED8", linewidth=2.2, marker="o", markersize=5)
            ax.scatter([bundle.best_k], [bundle.best_accuracy], color="#15803D", s=90, zorder=5)
            ax.annotate(
                f"Best K={bundle.best_k} ({bundle.best_accuracy:.2f})",
                xy=(bundle.best_k, bundle.best_accuracy),
                xytext=(bundle.best_k + 1.2, bundle.best_accuracy - 0.01),
                fontsize=9,
                fontweight="bold",
                color="#15803D",
            )
            ax.set_xticks(ks)
            ax.set_xlabel("K Value (n_neighbors)")
            ax.set_ylabel("Accuracy Score")
            ax.set_ylim(max(0.0, min(accs) - 0.08), min(1.0, max(accs) + 0.08))
            ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True)

        with chart_col2:
            st.markdown("#### Category Distribution")
            cat_counts = (
                dataset["category"]
                .value_counts()
                .rename_axis("Category")
                .reset_index(name="Count")
            )
            st.dataframe(cat_counts, hide_index=True, use_container_width=True, height=310)

        st.markdown("#### Evaluation Table")
        eval_rows: list[Dict[str, object]] = [
            {
                "K Value": k_val,
                "Accuracy": f"{acc:.2%}",
                "Delta vs Best": f"{(acc - bundle.best_accuracy):+.2%}",
                "Selection": "Best K" if k_val == bundle.best_k else "",
            }
            for k_val, acc in bundle.k_scores
        ]
        st.dataframe(pd.DataFrame(eval_rows), hide_index=True, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: DATASET EXPLORER
    # ------------------------------------------------------------------
    with tab_dataset:
        st.markdown("### Content Dataset Explorer")
        st.caption("Showing content_recommendation.csv with computed and MinMax-scaled popularity_score.")

        filter_col1, filter_col2, filter_col3 = st.columns([2, 1, 1])
        with filter_col1:
            search_query = st.text_input(
                "Search title, content type, or subcategory",
                placeholder="e.g., AI, Cricket, Tamil, Tutorial...",
            )
        with filter_col2:
            selected_category = st.selectbox(
                "Filter by Category",
                options=["All Categories"] + bundle.known_categories,
            )
        with filter_col3:
            st.write("")
            st.write("")
            st.download_button(
                "Download updated_content.csv",
                data=get_updated_csv_bytes(dataset),
                file_name="updated_content.csv",
                mime="text/csv",
                use_container_width=True,
            )

        filtered = dataset.copy()
        if selected_category != "All Categories":
            filtered = filtered[filtered["category"] == selected_category]
        if search_query.strip():
            q = search_query.strip().lower()
            mask = (
                filtered["title"].str.lower().str.contains(q, na=False)
                | filtered["content_type"].str.lower().str.contains(q, na=False)
                | filtered["subcategory"].str.lower().str.contains(q, na=False)
            )
            filtered = filtered[mask]

        st.caption(f"Showing {len(filtered)} of {len(dataset)} records.")
        st.dataframe(
            filtered,
            hide_index=True,
            use_container_width=True,
            height=460,
        )


if __name__ == "__main__":
    main()
