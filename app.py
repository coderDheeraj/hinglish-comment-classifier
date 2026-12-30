import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src.analytics import classify_comments, common_terms
from src.youtube import extract_video_id, fetch_comments

ROOT = Path(__file__).resolve().parent
LABELS = ["Negative", "Neutral", "Positive"]

st.set_page_config(page_title="YouTube comments", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "baseline.joblib")


def configured_api_key():
    try:
        return st.secrets.get("YOUTUBE_API_KEY", os.getenv("YOUTUBE_API_KEY", ""))
    except StreamlitSecretNotFoundError:
        return os.getenv("YOUTUBE_API_KEY", "")


def show_dashboard(results, video_id, include_replies):
    counts = results["sentiment"].value_counts().reindex(LABELS, fill_value=0)
    percentages = counts / len(results) * 100

    st.subheader(f"Analysis for video `{video_id}`")
    metrics = st.columns(3)
    for column, label in zip(metrics, ["Positive", "Negative", "Neutral"]):
        column.metric(label, f"{percentages[label]:.1f}%", f"{counts[label]} comments")
    st.caption(
        f"Analyzed {len(results):,} top-level comments"
        f"{' and replies' if include_replies else ''}. "
        "Sentiment is estimated by the TF-IDF model."
    )

    chart, terms = st.columns(2)
    with chart:
        st.subheader("Sentiment distribution")
        st.bar_chart(pd.DataFrame({"Comments": counts}))

    words, phrases = common_terms(results["comment"].tolist())
    with terms:
        st.subheader("Common words")
        if words:
            st.bar_chart(pd.DataFrame(words, columns=["Word", "Count"]).set_index("Word"))
        else:
            st.info("No common words found.")

    st.subheader("Common phrases")
    if phrases:
        st.bar_chart(pd.DataFrame(phrases, columns=["Phrase", "Count"]).set_index("Phrase"))
    else:
        st.info("No common phrases found.")

    st.subheader("Most repeated comments")
    repeated = (
        results.groupby(["sentiment", "comment"], as_index=False)
        .agg(Count=("comment", "size"), Confidence=("confidence", "mean"))
        .sort_values(["Count", "Confidence"], ascending=False)
    )
    positive, negative = st.columns(2)
    with positive:
        st.markdown("**Positive**")
        st.dataframe(
            repeated[repeated.sentiment == "Positive"][["comment", "Count"]].head(5),
            hide_index=True,
            width="stretch",
        )
    with negative:
        st.markdown("**Negative**")
        st.dataframe(
            repeated[repeated.sentiment == "Negative"][["comment", "Count"]].head(5),
            hide_index=True,
            width="stretch",
        )

    with st.expander("See analyzed comments"):
        st.dataframe(results, hide_index=True, width="stretch")


def main():
    st.title("YouTube comments")
    st.write("Paste a video link to see what people are saying in the comments.")

    with st.sidebar:
        st.header("Analyze a video")
        video_url = st.text_input("YouTube video URL")
        api_key = st.text_input(
            "YouTube Data API key",
            value=configured_api_key(),
            type="password",
            help="Enable YouTube Data API v3 for this key in Google Cloud.",
        )
        max_comments = st.slider("Maximum comments", 100, 5000, 500, step=100)
        include_replies = st.checkbox(
            "Include replies",
            value=True,
            help="Fetching replies can use extra YouTube API requests.",
        )
        analyze = st.button("Fetch and analyze", type="primary", width="stretch")
        st.caption("Only public comments are available. API quota limits apply.")

    if analyze:
        try:
            video_id = extract_video_id(video_url)
            with st.spinner("Fetching comments from YouTube..."):
                comments = fetch_comments(
                    video_id,
                    api_key,
                    max_comments,
                    include_replies=include_replies,
                )
            if not comments:
                st.session_state.pop("analysis", None)
                st.info("No comments were found for this video.")
                return

            model = load_model()
            results = classify_comments(model, comments)
            st.session_state["analysis"] = {
                "video_id": video_id,
                "include_replies": include_replies,
                "results": results,
            }
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
            return

    analysis = st.session_state.get("analysis")
    if analysis:
        show_dashboard(
            analysis["results"],
            analysis["video_id"],
            analysis["include_replies"],
        )
    else:
        st.info("Enter a video URL and API key in the sidebar to get started.")


if __name__ == "__main__":
    main()
