import json
from pathlib import Path
from collections import Counter

import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="NCAI Multimodal Video Intelligence",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
PROCESSED_ROOT = ROOT / "data" / "processed"


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 0;
    }

    .subtitle {
        font-size: 16px;
        color: #888888;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 27px;
        font-weight: 650;
        margin-top: 30px;
        margin-bottom: 12px;
    }

    .small-muted {
        color: #888888;
        font-size: 13px;
    }

    div[data-testid="stMetric"] {
        border-radius: 10px;
        padding: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    try:
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        return None
    return None


def discover_videos():
    videos = []

    if not PROCESSED_ROOT.exists():
        return videos

    for folder in sorted(PROCESSED_ROOT.iterdir()):
        if not folder.is_dir():
            continue

        events_path = folder / "events.json"

        if events_path.exists():
            videos.append(
                {
                    "id": folder.name,
                    "folder": folder,
                    "events": events_path,
                    "metrics": folder / "metrics.json",
                    "summary": folder / "video_summary.json",
                }
            )

    return videos


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def fmt_time(seconds):
    seconds = safe_float(seconds)

    minutes = int(seconds // 60)
    secs = seconds % 60

    return f"{minutes:02d}:{secs:05.2f}"


def get_vision(event):
    """
    Supports:
      event["vision"]
      event["faces"]
    """
    vision = event.get("vision")

    if isinstance(vision, dict):
        return vision

    return {}


def get_faces(event):
    vision = get_vision(event)

    faces = vision.get("faces", [])

    if isinstance(faces, list):
        return faces

    faces = event.get("faces", [])

    if isinstance(faces, list):
        return faces

    return []


def get_speech(event):
    speech = event.get("speech")

    if isinstance(speech, dict):
        return speech

    return None


def get_sentiment(event):
    sentiment = event.get("sentiment")

    if isinstance(sentiment, dict):
        return sentiment

    return None


def get_topics(event):
    topics = event.get("topics", [])

    if isinstance(topics, list):
        return topics

    return []


def get_summary(event):
    summary = event.get("summary")

    if isinstance(summary, dict):
        return summary.get("text", "")

    if isinstance(summary, str):
        return summary

    return ""


def get_fusion(event):
    fusion = event.get("fusion")

    if isinstance(fusion, dict):
        return fusion

    return None


# ============================================================
# CALCULATE VIDEO INTELLIGENCE DIRECTLY FROM EVENTS
# ============================================================

def calculate_intelligence(events):
    total_events = len(events)

    # --------------------------------------------------------
    # Vision
    # --------------------------------------------------------

    vision_events = 0
    face_confidences = []
    people_counter = Counter()

    for event in events:
        faces = get_faces(event)

        if faces:
            vision_events += 1

        for face in faces:
            if not isinstance(face, dict):
                continue

            person_id = face.get("person_id")

            if person_id:
                people_counter[person_id] += 1

            confidence = safe_float(
                face.get("confidence"),
                0,
            )

            if confidence > 0:
                face_confidences.append(confidence)

    # --------------------------------------------------------
    # Speech
    # --------------------------------------------------------

    speech_events = 0
    transcript_parts = []
    transcript_words = 0

    for event in events:
        speech = get_speech(event)

        if speech:
            text = str(
                speech.get("text", "")
            ).strip()

            if text:
                speech_events += 1
                transcript_parts.append(text)

                transcript_words += len(
                    text.split()
                )

    # --------------------------------------------------------
    # Sentiment
    # --------------------------------------------------------

    sentiment_events = 0
    sentiment_labels = []
    sentiment_confidences = []

    for event in events:
        sentiment = get_sentiment(event)

        if sentiment:
            label = str(
                sentiment.get(
                    "label",
                    ""
                )
            ).strip().lower()

            if label:
                sentiment_events += 1
                sentiment_labels.append(label)

            confidence = safe_float(
                sentiment.get(
                    "confidence",
                    0,
                )
            )

            if confidence > 0:
                sentiment_confidences.append(
                    confidence
                )

    sentiment_distribution = Counter(
        sentiment_labels
    )

    # --------------------------------------------------------
    # Topics
    # --------------------------------------------------------

    topic_events = 0
    topic_distribution = Counter()
    topic_confidences = {}

    topic_timeline = []

    for event in events:
        topics = get_topics(event)

        if topics:
            topic_events += 1

        event_topics = []

        for topic in topics:
            if not isinstance(topic, dict):
                continue

            name = str(
                topic.get(
                    "topic",
                    ""
                )
            ).strip()

            confidence = safe_float(
                topic.get(
                    "confidence",
                    0,
                )
            )

            if not name:
                continue

            topic_distribution[name] += 1

            topic_confidences.setdefault(
                name,
                []
            ).append(confidence)

            event_topics.append(name)

        if event_topics:
            topic_timeline.append(
                {
                    "start_time": safe_float(
                        event.get(
                            "start_time",
                            0,
                        )
                    ),
                    "end_time": safe_float(
                        event.get(
                            "end_time",
                            0,
                        )
                    ),
                    "topics": event_topics,
                }
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary_events = 0
    event_summaries = []

    for event in events:
        text = get_summary(event)

        if text:
            summary_events += 1

            event_summaries.append(
                {
                    "event_id": event.get(
                        "event_id"
                    ),
                    "start_time": safe_float(
                        event.get(
                            "start_time",
                            0,
                        )
                    ),
                    "end_time": safe_float(
                        event.get(
                            "end_time",
                            0,
                        )
                    ),
                    "text": text,
                }
            )

    # --------------------------------------------------------
    # Fusion
    # --------------------------------------------------------

    fusion_events = 0
    fusion_confidences = []
    dominant_modalities = Counter()

    fusion_timeline = []

    for event in events:
        fusion = get_fusion(event)

        if not fusion:
            continue

        fusion_events += 1

        confidence = safe_float(
            fusion.get(
                "fusion_confidence",
                0,
            )
        )

        if confidence > 0:
            fusion_confidences.append(
                confidence
            )

        dominant = str(
            fusion.get(
                "dominant_modality",
                ""
            )
        ).strip()

        if dominant:
            dominant_modalities[
                dominant
            ] += 1

        fusion_timeline.append(
            {
                "time": safe_float(
                    event.get(
                        "start_time",
                        0,
                    )
                ),
                "confidence": confidence,
            }
        )

    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    duration = 0

    for event in events:
        duration = max(
            duration,
            safe_float(
                event.get(
                    "end_time",
                    0,
                )
            ),
        )

    # --------------------------------------------------------
    # Coverage
    # --------------------------------------------------------

    def coverage(count):
        if total_events == 0:
            return 0

        return count / total_events * 100

    coverage_data = {
        "Vision": vision_events,
        "Speech": speech_events,
        "Sentiment": sentiment_events,
        "Topics": topic_events,
        "Summary": summary_events,
        "Fusion": fusion_events,
    }

    coverage_percent = {
        name: coverage(count)
        for name, count in coverage_data.items()
    }

    overall_coverage = (
        sum(coverage_percent.values())
        / len(coverage_percent)
        if coverage_percent
        else 0
    )

    # --------------------------------------------------------
    # Overall sentiment
    # --------------------------------------------------------

    if sentiment_distribution:
        overall_sentiment = (
            sentiment_distribution
            .most_common(1)[0][0]
        )
    else:
        overall_sentiment = "unknown"

    # --------------------------------------------------------
    # Average values
    # --------------------------------------------------------

    avg_face_confidence = (
        sum(face_confidences)
        / len(face_confidences)
        if face_confidences
        else 0
    )

    avg_sentiment_confidence = (
        sum(sentiment_confidences)
        / len(sentiment_confidences)
        if sentiment_confidences
        else 0
    )

    avg_fusion_confidence = (
        sum(fusion_confidences)
        / len(fusion_confidences)
        if fusion_confidences
        else 0
    )

    topic_average_confidence = {}

    for topic, values in topic_confidences.items():
        topic_average_confidence[topic] = (
            sum(values) / len(values)
            if values
            else 0
        )

    dominant_modality = (
        dominant_modalities.most_common(1)[0][0]
        if dominant_modalities
        else "unknown"
    )

    transcript = " ".join(
        transcript_parts
    ).strip()

    return {
        "duration": duration,
        "events": total_events,

        "vision_events": vision_events,
        "people": people_counter,
        "face_confidences": face_confidences,
        "avg_face_confidence": avg_face_confidence,

        "speech_events": speech_events,
        "transcript": transcript,
        "transcript_words": transcript_words,

        "sentiment_events": sentiment_events,
        "sentiment_distribution": sentiment_distribution,
        "sentiment_confidences": sentiment_confidences,
        "avg_sentiment_confidence": avg_sentiment_confidence,
        "overall_sentiment": overall_sentiment,

        "topic_events": topic_events,
        "topic_distribution": topic_distribution,
        "topic_average_confidence": topic_average_confidence,
        "topic_timeline": topic_timeline,

        "summary_events": summary_events,
        "event_summaries": event_summaries,

        "fusion_events": fusion_events,
        "fusion_confidences": fusion_confidences,
        "avg_fusion_confidence": avg_fusion_confidence,
        "dominant_modalities": dominant_modalities,
        "dominant_modality": dominant_modality,
        "fusion_timeline": fusion_timeline,

        "coverage": coverage_data,
        "coverage_percent": coverage_percent,
        "overall_coverage": overall_coverage,
    }


# ============================================================
# LOAD VIDEO LIST
# ============================================================

videos = discover_videos()

if not videos:
    st.error(
        "No processed videos were found in "
        "`data/processed/`."
    )
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🎥 Video Selection")

video_names = [
    video["id"]
    for video in videos
]

selected_name = st.sidebar.selectbox(
    "Select processed video",
    video_names,
)

selected = next(
    video
    for video in videos
    if video["id"] == selected_name
)


# ============================================================
# LOAD SELECTED VIDEO
# ============================================================

events = load_json(
    selected["events"]
)

if not isinstance(events, list):
    st.error(
        f"Could not load events from "
        f"{selected['events']}"
    )
    st.stop()


metrics_file = load_json(
    selected["metrics"]
)

summary_file = load_json(
    selected["summary"]
)

data = calculate_intelligence(
    events
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🎥 Multimodal Video Intelligence</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">NCAI Multimodal Video Intelligence Pipeline</div>',
    unsafe_allow_html=True,
)

st.caption(
    f"Currently viewing: **{selected_name}**"
)


# ============================================================
# OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-title">📊 Video Overview</div>',
    unsafe_allow_html=True,
)

c1, c2, c3, c4, c5, c6 = st.columns(6)

with c1:
    st.metric(
        "Duration",
        fmt_time(data["duration"]),
    )

with c2:
    st.metric(
        "Events",
        data["events"],
    )

with c3:
    st.metric(
        "Faces",
        data["vision_events"],
    )

with c4:
    st.metric(
        "Speech",
        data["speech_events"],
    )

with c5:
    st.metric(
        "Topics",
        data["topic_events"],
    )

with c6:
    st.metric(
        "Fusion",
        data["fusion_events"],
    )


# ============================================================
# PIPELINE HEALTH
# ============================================================

st.markdown(
    '<div class="section-title">🩺 Pipeline Health</div>',
    unsafe_allow_html=True,
)

health_rows = []

for modality, count in data["coverage"].items():

    health_rows.append(
        {
            "Modality": modality,
            "Events": count,
            "Coverage": round(
                data["coverage_percent"][modality],
                2,
            ),
        }
    )

health_df = pd.DataFrame(
    health_rows
)

st.dataframe(
    health_df,
    use_container_width=True,
    hide_index=True,
)

st.progress(
    min(
        data["overall_coverage"] / 100,
        1,
    ),
    text=(
        f"Overall pipeline coverage: "
        f"{data['overall_coverage']:.2f}%"
    ),
)


# ============================================================
# VIDEO SUMMARY
# ============================================================

st.markdown(
    '<div class="section-title">📝 Video Summary</div>',
    unsafe_allow_html=True,
)

# Prefer existing aggregator summary.
existing_summary = ""

if isinstance(summary_file, dict):
    existing_summary = summary_file.get(
        "video_summary",
        ""
    )

if existing_summary:
    st.info(existing_summary)

else:
    topic_names = list(
        data["topic_distribution"].keys()
    )

    topic_text = (
        ", ".join(topic_names)
        if topic_names
        else "no specific topics"
    )

    generated_summary = (
        f"The video is approximately "
        f"{data['duration']:.1f} seconds long "
        f"and contains {data['events']} "
        f"multimodal events. "
        f"The detected topics include "
        f"{topic_text}. "
        f"The overall detected sentiment is "
        f"{data['overall_sentiment']}. "
        f"{len(data['people'])} unique "
        f"person identity label(s) were detected. "
        f"The dominant modality is "
        f"{data['dominant_modality']}, "
        f"with an average fusion confidence "
        f"of {data['avg_fusion_confidence']:.3f}."
    )

    st.info(generated_summary)


# ============================================================
# VISUAL INTELLIGENCE
# ============================================================

st.markdown(
    '<div class="section-title">👤 Visual Intelligence</div>',
    unsafe_allow_html=True,
)

v1, v2, v3 = st.columns(3)

with v1:
    st.metric(
        "Unique Identities",
        len(data["people"]),
    )

with v2:
    st.metric(
        "Average Face Confidence",
        f"{data['avg_face_confidence'] * 100:.1f}%",
    )

with v3:
    st.metric(
        "Events With Faces",
        data["vision_events"],
    )

if data["people"]:

    people_rows = []

    for person, count in data["people"].items():
        people_rows.append(
            {
                "Identity": person,
                "Detected Events": count,
            }
        )

    st.dataframe(
        pd.DataFrame(people_rows),
        use_container_width=True,
        hide_index=True,
    )

else:
    st.warning(
        "No facial identities were detected "
        "in this video's events."
    )


# ============================================================
# SENTIMENT
# ============================================================

st.markdown(
    '<div class="section-title">😊 Sentiment Analysis</div>',
    unsafe_allow_html=True,
)

s1, s2, s3 = st.columns(3)

with s1:
    st.metric(
        "Overall Sentiment",
        data["overall_sentiment"].title(),
    )

with s2:
    st.metric(
        "Sentiment Events",
        data["sentiment_events"],
    )

with s3:
    st.metric(
        "Average Confidence",
        f"{data['avg_sentiment_confidence'] * 100:.1f}%",
    )

if data["sentiment_distribution"]:

    sentiment_df = pd.DataFrame(
        {
            "Sentiment": list(
                data["sentiment_distribution"].keys()
            ),
            "Events": list(
                data["sentiment_distribution"].values()
            ),
        }
    )

    st.bar_chart(
        sentiment_df.set_index(
            "Sentiment"
        )
    )


# ============================================================
# TOPIC INTELLIGENCE
# ============================================================

st.markdown(
    '<div class="section-title">🧠 Topic Intelligence</div>',
    unsafe_allow_html=True,
)

if data["topic_distribution"]:

    topic_rows = []

    for topic, count in (
        data["topic_distribution"].items()
    ):

        topic_rows.append(
            {
                "Topic": topic,
                "Events": count,
                "Average Confidence": round(
                    data[
                        "topic_average_confidence"
                    ].get(topic, 0),
                    3,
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

    st.bar_chart(
        topic_df.set_index(
            "Topic"
        )[["Events"]]
    )

else:
    st.info(
        "No topics were detected for this video."
    )


# ============================================================
# TOPIC TIMELINE
# ============================================================

st.subheader("⏱️ Topic Timeline")

if data["topic_timeline"]:

    topic_timeline_rows = []

    for item in data["topic_timeline"]:

        topic_timeline_rows.append(
            {
                "Start": fmt_time(
                    item["start_time"]
                ),
                "End": fmt_time(
                    item["end_time"]
                ),
                "Topics": ", ".join(
                    item["topics"]
                ),
            }
        )

    st.dataframe(
        pd.DataFrame(
            topic_timeline_rows
        ),
        use_container_width=True,
        hide_index=True,
    )

else:
    st.info(
        "No topic timeline available."
    )


# ============================================================
# FUSION
# ============================================================

st.markdown(
    '<div class="section-title">🔀 Multimodal Fusion</div>',
    unsafe_allow_html=True,
)

f1, f2, f3 = st.columns(3)

with f1:
    st.metric(
        "Average Fusion Confidence",
        f"{data['avg_fusion_confidence'] * 100:.1f}%",
    )

with f2:
    st.metric(
        "Dominant Modality",
        data["dominant_modality"].title(),
    )

with f3:
    st.metric(
        "Fusion Events",
        data["fusion_events"],
    )

if data["dominant_modalities"]:

    fusion_distribution_df = pd.DataFrame(
        {
            "Modality": list(
                data[
                    "dominant_modalities"
                ].keys()
            ),
            "Events": list(
                data[
                    "dominant_modalities"
                ].values()
            ),
        }
    )

    st.bar_chart(
        fusion_distribution_df.set_index(
            "Modality"
        )
    )


# ============================================================
# FUSION TIMELINE
# ============================================================

st.subheader(
    "📈 Fusion Confidence Over Time"
)

if data["fusion_timeline"]:

    fusion_df = pd.DataFrame(
        data["fusion_timeline"]
    )

    fusion_df = fusion_df.rename(
        columns={
            "time": "Time (seconds)",
            "confidence": "Fusion Confidence",
        }
    )

    fusion_df = fusion_df.set_index(
        "Time (seconds)"
    )

    st.line_chart(
        fusion_df
    )

else:
    st.info(
        "No fusion results available."
    )


# ============================================================
# TRANSCRIPT
# ============================================================

st.markdown(
    '<div class="section-title">🎙️ Transcript</div>',
    unsafe_allow_html=True,
)

t1, t2 = st.columns(2)

with t1:
    st.metric(
        "Speech Events",
        data["speech_events"],
    )

with t2:
    st.metric(
        "Transcript Words",
        data["transcript_words"],
    )

if data["transcript"]:

    st.text_area(
        "Full Transcript",
        data["transcript"],
        height=260,
    )

else:
    st.info(
        "No transcript available."
    )


# ============================================================
# TIMESTAMPED TRANSCRIPT
# ============================================================

st.subheader(
    "⏱️ Timestamped Transcript"
)

transcript_rows = []

for event in events:

    speech = get_speech(event)

    if not speech:
        continue

    text = str(
        speech.get(
            "text",
            ""
        )
    ).strip()

    if not text:
        continue

    transcript_rows.append(
        {
            "Start": fmt_time(
                event.get(
                    "start_time",
                    0,
                )
            ),
            "End": fmt_time(
                event.get(
                    "end_time",
                    0,
                )
            ),
            "Transcript": text,
        }
    )

if transcript_rows:

    st.dataframe(
        pd.DataFrame(
            transcript_rows
        ),
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# EVENT TIMELINE
# ============================================================

st.markdown(
    '<div class="section-title">🎞️ Multimodal Event Timeline</div>',
    unsafe_allow_html=True,
)

event_rows = []

for event in events:

    faces = get_faces(event)
    sentiment = get_sentiment(event)
    topics = get_topics(event)
    fusion = get_fusion(event)

    event_rows.append(
        {
            "Event": event.get(
                "event_id",
                "",
            ),
            "Start": fmt_time(
                event.get(
                    "start_time",
                    0,
                )
            ),
            "End": fmt_time(
                event.get(
                    "end_time",
                    0,
                )
            ),
            "Faces": len(faces),
            "Speech": "✓"
            if get_speech(event)
            else "—",
            "Sentiment": (
                sentiment.get(
                    "label",
                    "N/A",
                ).title()
                if sentiment
                else "N/A"
            ),
            "Topics": ", ".join(
                topic.get(
                    "topic",
                    "",
                )
                for topic in topics
                if isinstance(topic, dict)
            ),
            "Dominant": (
                fusion.get(
                    "dominant_modality",
                    "N/A",
                ).title()
                if fusion
                else "N/A"
            ),
            "Fusion": (
                round(
                    safe_float(
                        fusion.get(
                            "fusion_confidence",
                            0,
                        )
                    ),
                    3,
                )
                if fusion
                else 0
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
# INDIVIDUAL EVENT INSPECTOR
# ============================================================

st.markdown(
    '<div class="section-title">🔎 Event Inspector</div>',
    unsafe_allow_html=True,
)

event_indices = list(
    range(len(events))
)

selected_index = st.selectbox(
    "Select an event to inspect",
    event_indices,
    format_func=lambda i:
        (
            f"Event {events[i].get('event_id', i)}  |  "
            f"{fmt_time(events[i].get('start_time', 0))} → "
            f"{fmt_time(events[i].get('end_time', 0))}"
        ),
)

selected_event = events[
    selected_index
]

left, right = st.columns(2)


# ------------------------------------------------------------
# EVENT SPEECH
# ------------------------------------------------------------

with left:

    st.subheader("🎙️ Speech")

    speech = get_speech(
        selected_event
    )

    if speech:

        st.write(
            speech.get(
                "text",
                "",
            )
        )

        st.caption(
            "Language: "
            + str(
                speech.get(
                    "language",
                    "unknown",
                )
            )
        )

        language_probability = safe_float(
            speech.get(
                "language_probability",
                0,
            )
        )

        st.caption(
            f"Language probability: "
            f"{language_probability:.3f}"
        )

    else:
        st.info(
            "No speech detected."
        )


# ------------------------------------------------------------
# EVENT VISION
# ------------------------------------------------------------

with right:

    st.subheader("👤 Vision")

    faces = get_faces(
        selected_event
    )

    if faces:

        for face in faces:

            if isinstance(face, dict):

                person = face.get(
                    "person_id",
                    "Unknown",
                )

                confidence = safe_float(
                    face.get(
                        "confidence",
                        0,
                    )
                )

                st.write(
                    f"**{person}** — "
                    f"{confidence * 100:.1f}% confidence"
                )

    else:
        st.info(
            "No face detected in this event."
        )


# ------------------------------------------------------------
# EVENT SENTIMENT / TOPICS
# ------------------------------------------------------------

left2, right2 = st.columns(2)

with left2:

    st.subheader("😊 Sentiment")

    sentiment = get_sentiment(
        selected_event
    )

    if sentiment:

        label = sentiment.get(
            "label",
            "unknown",
        )

        confidence = safe_float(
            sentiment.get(
                "confidence",
                0,
            )
        )

        st.write(
            f"**{str(label).title()}**"
        )

        st.progress(
            min(
                confidence,
                1,
            ),
            text=f"Confidence: {confidence:.3f}",
        )

    else:
        st.info(
            "No sentiment result."
        )


with right2:

    st.subheader("🧠 Topics")

    topics = get_topics(
        selected_event
    )

    if topics:

        for topic in topics:

            if not isinstance(
                topic,
                dict,
            ):
                continue

            name = topic.get(
                "topic",
                "",
            )

            confidence = safe_float(
                topic.get(
                    "confidence",
                    0,
                )
            )

            st.write(
                f"**{name}** — "
                f"{confidence:.3f}"
            )

    else:
        st.info(
            "No topics detected."
        )


# ------------------------------------------------------------
# EVENT SUMMARY / FUSION
# ------------------------------------------------------------

left3, right3 = st.columns(2)

with left3:

    st.subheader("📝 Event Summary")

    summary = get_summary(
        selected_event
    )

    if summary:
        st.write(summary)
    else:
        st.info(
            "No event summary."
        )


with right3:

    st.subheader("🔀 Fusion")

    fusion = get_fusion(
        selected_event
    )

    if fusion:

        dominant = fusion.get(
            "dominant_modality",
            "unknown",
        )

        confidence = safe_float(
            fusion.get(
                "fusion_confidence",
                0,
            )
        )

        st.write(
            f"Dominant modality: "
            f"**{str(dominant).title()}**"
        )

        st.progress(
            min(
                confidence,
                1,
            ),
            text=(
                f"Fusion confidence: "
                f"{confidence:.3f}"
            ),
        )

        interpretation = fusion.get(
            "interpretation",
            "",
        )

        if interpretation:
            st.write(
                interpretation
            )

    else:
        st.info(
            "No fusion result."
        )


# ============================================================
# RAW DATA
# ============================================================

with st.expander(
    "🧪 Developer / Raw Event Data"
):

    st.json(
        selected_event
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "NCAI Multimodal Video Intelligence Pipeline "
    "• Event-level multimodal analysis "
    "• Video-level intelligence "
    "• Dashboard reads events.json as the primary source"
)
