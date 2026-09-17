import json
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Multimodal Video Intelligence",
    page_icon="🎥",
    layout="wide",
)


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def discover_videos():
    if not PROCESSED_ROOT.exists():
        return []

    videos = []

    for folder in sorted(PROCESSED_ROOT.iterdir()):
        if not folder.is_dir():
            continue

        events = folder / "events.json"
        summary = folder / "video_summary.json"
        metrics = folder / "metrics.json"

        if events.exists():
            videos.append({
                "id": folder.name,
                "folder": folder,
                "events": events,
                "summary": summary,
                "metrics": metrics,
            })

    return videos


def format_seconds(seconds):
    seconds = float(seconds or 0)

    minutes = int(seconds // 60)
    remaining = seconds % 60

    return f"{minutes:02d}:{remaining:05.2f}"


# ============================================================
# HEADER
# ============================================================

st.title("🎥 Multimodal Video Intelligence")
st.caption(
    "NCAI Multimodal Video Intelligence Pipeline"
)


# ============================================================
# VIDEO SELECTION
# ============================================================

videos = discover_videos()

if not videos:
    st.error(
        "No processed videos found. "
        "Run the pipeline first."
    )
    st.stop()


video_names = [video["id"] for video in videos]

selected_name = st.sidebar.selectbox(
    "Select processed video",
    video_names,
)

selected = next(
    video for video in videos
    if video["id"] == selected_name
)


# ============================================================
# LOAD DATA
# ============================================================

events = load_json(selected["events"])
video_summary = load_json(selected["summary"])
metrics = load_json(selected["metrics"])


if not events:
    st.error("events.json could not be loaded.")
    st.stop()


# If aggregation/metrics have not been generated yet
if not video_summary:
    video_summary = {}

if not metrics:
    metrics = {}


# ============================================================
# OVERVIEW
# ============================================================

st.header("📊 Video Overview")

video_info = video_summary.get("video", {})

duration = video_info.get(
    "duration_seconds",
    max(
        float(event.get("end_time", 0))
        for event in events
    ),
)

event_count = video_info.get(
    "events",
    len(events),
)

fusion_info = video_summary.get("fusion", {})

average_fusion = fusion_info.get(
    "average_confidence",
    0,
)

dominant_modality = fusion_info.get(
    "dominant_modality",
    "unknown",
)

coverage = metrics.get("coverage", {})

topic_events = coverage.get(
    "topics",
    {},
).get("percentage", 0)

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        "Duration",
        format_seconds(duration),
    )

with col2:
    st.metric(
        "Events",
        event_count,
    )

with col3:
    st.metric(
        "Fusion Confidence",
        f"{average_fusion * 100:.1f}%",
    )

with col4:
    st.metric(
        "Topic Coverage",
        f"{topic_events:.1f}%",
    )

with col5:
    st.metric(
        "Dominant Modality",
        dominant_modality.title(),
    )


# ============================================================
# VIDEO SUMMARY
# ============================================================

st.header("📝 Video Summary")

summary_text = video_summary.get(
    "video_summary",
    "No video-level summary available.",
)

st.info(summary_text)


# ============================================================
# PEOPLE / FACE INFORMATION
# ============================================================

st.header("👤 Visual Intelligence")

people_info = video_summary.get(
    "people",
    {},
)

people = people_info.get(
    "unique_identities",
    [],
)

face_confidence = people_info.get(
    "average_face_confidence",
    0,
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Unique Identities",
        len(people),
    )

with col2:
    st.metric(
        "Face Confidence",
        f"{face_confidence * 100:.1f}%",
    )

with col3:
    st.metric(
        "Face Events",
        metrics.get(
            "coverage",
            {}
        ).get(
            "vision",
            {}
        ).get(
            "events",
            0,
        ),
    )

if people:
    st.write("Detected identities:")

    for person in people:
        st.write(
            f"• **{person}**"
        )


# ============================================================
# SENTIMENT
# ============================================================

st.header("😊 Sentiment Analysis")

sentiment_info = video_summary.get(
    "sentiment",
    {},
)

sentiment_distribution = sentiment_info.get(
    "distribution",
    {},
)

if sentiment_distribution:

    sentiment_df = pd.DataFrame(
        {
            "Sentiment": list(
                sentiment_distribution.keys()
            ),
            "Events": list(
                sentiment_distribution.values()
            ),
        }
    )

    st.bar_chart(
        sentiment_df.set_index("Sentiment")
    )

    overall_sentiment = sentiment_info.get(
        "overall",
        "unknown",
    )

    st.write(
        f"**Overall sentiment:** "
        f"{overall_sentiment.title()}"
    )

else:
    st.info("No sentiment data available.")


# ============================================================
# TOPICS
# ============================================================

st.header("🧠 Topic Intelligence")

topic_info = video_summary.get(
    "topics",
    {},
)

detected_topics = topic_info.get(
    "detected_topics",
    [],
)

if detected_topics:

    topic_rows = []

    for topic in detected_topics:
        topic_rows.append(
            {
                "Topic": topic.get(
                    "topic",
                    "",
                ),
                "Events": topic.get(
                    "event_count",
                    0,
                ),
                "Coverage %": topic.get(
                    "percentage_of_topic_events",
                    0,
                ),
                "Avg Confidence": topic.get(
                    "average_confidence",
                    0,
                ),
            }
        )

    topic_df = pd.DataFrame(
        topic_rows
    )

    st.dataframe(
        topic_df,
        use_container_width=True,
        hide_index=True,
    )

    chart_df = topic_df[
        ["Topic", "Events"]
    ].set_index("Topic")

    st.bar_chart(chart_df)

else:
    st.info("No topics detected.")


# ============================================================
# TOPIC TIMELINE
# ============================================================

st.subheader("⏱️ Topic Timeline")

topic_timeline = topic_info.get(
    "timeline",
    [],
)

if topic_timeline:

    timeline_rows = []

    for item in topic_timeline:
        timeline_rows.append(
            {
                "Start": format_seconds(
                    item.get(
                        "start_time",
                        0,
                    )
                ),
                "End": format_seconds(
                    item.get(
                        "end_time",
                        0,
                    )
                ),
                "Topics": ", ".join(
                    item.get(
                        "topics",
                        [],
                    )
                ),
            }
        )

    st.dataframe(
        pd.DataFrame(timeline_rows),
        use_container_width=True,
        hide_index=True,
    )

else:
    st.info(
        "No topic timeline available."
    )


# ============================================================
# MODALITY COVERAGE
# ============================================================

st.header("🔗 Modality Coverage")

if coverage:

    coverage_rows = []

    for modality, data in coverage.items():

        coverage_rows.append(
            {
                "Modality": modality.title(),
                "Events": data.get(
                    "events",
                    0,
                ),
                "Coverage": data.get(
                    "percentage",
                    0,
                ),
            }
        )

    coverage_df = pd.DataFrame(
        coverage_rows
    )

    st.dataframe(
        coverage_df,
        use_container_width=True,
        hide_index=True,
    )

    chart_df = coverage_df[
        ["Modality", "Coverage"]
    ].set_index("Modality")

    st.bar_chart(chart_df)


# ============================================================
# FUSION
# ============================================================

st.header("🔀 Multimodal Fusion")

fusion_distribution = fusion_info.get(
    "dominant_modality_distribution",
    {},
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Average Fusion Confidence",
        f"{average_fusion * 100:.1f}%",
    )

with col2:
    st.metric(
        "Dominant Modality",
        dominant_modality.title(),
    )

if fusion_distribution:

    fusion_df = pd.DataFrame(
        {
            "Modality": list(
                fusion_distribution.keys()
            ),
            "Events": list(
                fusion_distribution.values()
            ),
        }
    )

    st.bar_chart(
        fusion_df.set_index("Modality")
    )


# ============================================================
# EVENT TIMELINE
# ============================================================

st.header("🎞️ Multimodal Event Timeline")

event_rows = []

for event in events:

    sentiment = event.get(
        "sentiment"
    ) or {}

    topics = event.get(
        "topics",
        [],
    )

    fusion = event.get(
        "fusion"
    ) or {}

    vision = event.get(
        "vision",
        {},
    )

    faces = vision.get(
        "faces",
        [],
    )

    event_rows.append(
        {
            "Event": event.get(
                "event_id"
            ),
            "Start": format_seconds(
                event.get(
                    "start_time",
                    0,
                )
            ),
            "End": format_seconds(
                event.get(
                    "end_time",
                    0,
                )
            ),
            "Faces": len(faces),
            "Sentiment": sentiment.get(
                "label",
                "N/A",
            ),
            "Topics": ", ".join(
                topic.get(
                    "topic",
                    "",
                )
                for topic in topics
            ),
            "Dominant": fusion.get(
                "dominant_modality",
                "N/A",
            ),
            "Fusion": fusion.get(
                "fusion_confidence",
                0,
            ),
        }
    )

event_df = pd.DataFrame(
    event_rows
)

st.dataframe(
    event_df,
    use_container_width=True,
    hide_index=True,
)


# ============================================================
# FUSION TIMELINE
# ============================================================

st.subheader("Fusion Confidence Over Time")

fusion_rows = []

for event in events:

    fusion = event.get(
        "fusion"
    ) or {}

    confidence = fusion.get(
        "fusion_confidence"
    )

    if isinstance(
        confidence,
        (int, float),
    ):
        fusion_rows.append(
            {
                "Time": float(
                    event.get(
                        "start_time",
                        0,
                    )
                ),
                "Fusion Confidence": confidence,
            }
        )

if fusion_rows:

    fusion_chart_df = pd.DataFrame(
        fusion_rows
    )

    fusion_chart_df = fusion_chart_df.set_index(
        "Time"
    )

    st.line_chart(
        fusion_chart_df
    )


# ============================================================
# TRANSCRIPT
# ============================================================

st.header("🎙️ Full Transcript")

transcript = video_summary.get(
    "transcript",
    {},
).get(
    "text",
    "",
)

if transcript:

    st.text_area(
        "Transcript",
        transcript,
        height=250,
    )

    word_count = video_summary.get(
        "transcript",
        {},
    ).get(
        "word_count",
        len(transcript.split()),
    )

    st.caption(
        f"{word_count} words"
    )

else:
    st.info(
        "No transcript available."
    )


# ============================================================
# EVENT DETAILS
# ============================================================

st.header("🔎 Event Details")

event_options = list(
    range(
        len(events)
    )
)

selected_event_index = st.selectbox(
    "Select an event",
    event_options,
    format_func=lambda x:
        f"Event {events[x].get('event_id')} "
        f"({format_seconds(events[x].get('start_time', 0))} - "
        f"{format_seconds(events[x].get('end_time', 0))})",
)

event = events[selected_event_index]

event_col1, event_col2 = st.columns(2)

with event_col1:

    st.subheader("Speech")

    speech = event.get(
        "speech"
    )

    if speech:
        st.write(
            speech.get(
                "text",
                "",
            )
        )

        st.caption(
            f"Language: "
            f"{speech.get('language', 'unknown')}"
        )
    else:
        st.write(
            "No speech detected."
        )

    st.subheader("Sentiment")

    sentiment = event.get(
        "sentiment"
    )

    if sentiment:
        st.write(
            f"{sentiment.get('label', 'unknown').title()} "
            f"({sentiment.get('confidence', 0):.3f})"
        )
    else:
        st.write(
            "No sentiment."
        )

with event_col2:

    st.subheader("Topics")

    event_topics = event.get(
        "topics",
        [],
    )

    if event_topics:
        for topic in event_topics:
            st.write(
                f"• {topic.get('topic')} "
                f"({topic.get('confidence', 0):.3f})"
            )
    else:
        st.write(
            "No topics detected."
        )

    st.subheader("Fusion")

    event_fusion = event.get(
        "fusion"
    )

    if event_fusion:

        st.write(
            f"Dominant: "
            f"**{event_fusion.get('dominant_modality', 'unknown')}**"
        )

        st.write(
            f"Confidence: "
            f"**{event_fusion.get('fusion_confidence', 0):.3f}**"
        )

        st.write(
            event_fusion.get(
                "interpretation",
                "",
            )
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "NCAI Multimodal Video Intelligence Pipeline • "
    "Event-level multimodal fusion + video-level aggregation"
)
