import json
from pathlib import Path
from collections import Counter

import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="NCAI | Multimodal Video Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
PROCESSED_ROOT = ROOT / "data" / "processed"
RAW_ROOT = ROOT / "data" / "raw"


# ============================================================
# GLOBAL STYLING
# ============================================================

st.markdown(
    """
    <style>

    /* -------------------------------------------------------
       GLOBAL
    ------------------------------------------------------- */

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    /* -------------------------------------------------------
       TYPOGRAPHY
    ------------------------------------------------------- */

    .brand {
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 3px;
        color: #7c8cff;
        text-transform: uppercase;
        margin-bottom: 4px;
    }

    .hero-title {
        font-size: 42px;
        line-height: 1.05;
        font-weight: 800;
        letter-spacing: -1.5px;
        margin: 0;
    }

    .hero-subtitle {
        color: #8b93a7;
        font-size: 15px;
        margin-top: 10px;
        margin-bottom: 0;
    }

    .section-label {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #8b93a7;
        margin-top: 34px;
        margin-bottom: 12px;
    }

    /* -------------------------------------------------------
       HERO
    ------------------------------------------------------- */

    .hero-card {
        padding: 28px 30px;
        border-radius: 20px;
        background:
            linear-gradient(
                135deg,
                rgba(124, 140, 255, 0.14),
                rgba(20, 24, 35, 0.35)
            );
        border: 1px solid rgba(124, 140, 255, 0.20);
        margin-bottom: 20px;
    }

    .status-pill {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 999px;
        background: rgba(34, 197, 94, 0.10);
        border: 1px solid rgba(34, 197, 94, 0.25);
        color: #5ee58a;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1px;
    }

    /* -------------------------------------------------------
       METRIC CARDS
    ------------------------------------------------------- */

    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid rgba(255, 255, 255, 0.075);
        border-radius: 16px;
        padding: 18px 20px;
        min-height: 105px;
    }

    div[data-testid="stMetricLabel"] {
        color: #8b93a7;
    }

    div[data-testid="stMetricValue"] {
        font-weight: 750;
    }

    /* -------------------------------------------------------
       CUSTOM CARDS
    ------------------------------------------------------- */

    .info-card {
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid rgba(255, 255, 255, 0.075);
        border-radius: 18px;
        padding: 22px;
        min-height: 150px;
    }

    .card-title {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #8b93a7;
        margin-bottom: 10px;
    }

    .card-value {
        font-size: 25px;
        font-weight: 750;
        margin-bottom: 4px;
    }

    .card-description {
        color: #8b93a7;
        font-size: 13px;
        line-height: 1.55;
    }

    /* -------------------------------------------------------
       MODALITY CARDS
    ------------------------------------------------------- */

    .modality-card {
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid rgba(255, 255, 255, 0.075);
        border-radius: 16px;
        padding: 18px;
        text-align: left;
        min-height: 120px;
    }

    .modality-icon {
        font-size: 22px;
        margin-bottom: 8px;
    }

    .modality-name {
        font-size: 14px;
        font-weight: 700;
    }

    .modality-status {
        color: #8b93a7;
        font-size: 12px;
        margin-top: 5px;
    }

    /* -------------------------------------------------------
       EVENT CARDS
    ------------------------------------------------------- */

    .event-card {
        background: rgba(255, 255, 255, 0.025);
        border: 1px solid rgba(255, 255, 255, 0.075);
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 10px;
    }

    .event-time {
        color: #7c8cff;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }

    .event-id {
        font-size: 16px;
        font-weight: 700;
        margin-top: 3px;
    }

    .event-text {
        color: #aeb5c5;
        font-size: 13px;
        line-height: 1.55;
        margin-top: 8px;
    }

    /* -------------------------------------------------------
       BADGES
    ------------------------------------------------------- */

    .badge {
        display: inline-block;
        padding: 5px 9px;
        border-radius: 7px;
        margin-right: 5px;
        margin-top: 5px;
        background: rgba(124, 140, 255, 0.10);
        border: 1px solid rgba(124, 140, 255, 0.18);
        color: #aeb7ff;
        font-size: 11px;
        font-weight: 600;
    }

    /* -------------------------------------------------------
       SIDEBAR
    ------------------------------------------------------- */

    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    .sidebar-brand {
        font-size: 20px;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin-bottom: 2px;
    }

    .sidebar-caption {
        color: #7f8798;
        font-size: 11px;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 25px;
    }

    .sidebar-status {
        padding: 12px;
        border-radius: 12px;
        background: rgba(34,197,94,0.06);
        border: 1px solid rgba(34,197,94,0.15);
        font-size: 12px;
        margin-top: 18px;
    }

    /* -------------------------------------------------------
       TABLE
    ------------------------------------------------------- */

    div[data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
    }

    /* -------------------------------------------------------
       PROGRESS
    ------------------------------------------------------- */

    div[data-testid="stProgressBar"] {
        margin-top: 8px;
        margin-bottom: 8px;
    }

    /* -------------------------------------------------------
       EXPANDERS
    ------------------------------------------------------- */

    div[data-testid="stExpander"] {
        border: 1px solid rgba(255,255,255,0.075);
        border-radius: 14px;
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
    vision = event.get("vision")
    return vision if isinstance(vision, dict) else {}


def get_faces(event):
    vision = get_vision(event)
    faces = vision.get("faces", [])

    if isinstance(faces, list):
        return faces

    faces = event.get("faces", [])

    return faces if isinstance(faces, list) else []


def get_speech(event):
    speech = event.get("speech")
    return speech if isinstance(speech, dict) else None


def get_sentiment(event):
    sentiment = event.get("sentiment")
    return sentiment if isinstance(sentiment, dict) else None


def get_topics(event):
    topics = event.get("topics", [])
    return topics if isinstance(topics, list) else []


def get_summary(event):
    summary = event.get("summary")

    if isinstance(summary, dict):
        return summary.get("text", "")

    if isinstance(summary, str):
        return summary

    return ""


def get_fusion(event):
    fusion = event.get("fusion")
    return fusion if isinstance(fusion, dict) else None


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


def find_raw_video(video_id):
    candidates = [
        RAW_ROOT / video_id,
        RAW_ROOT / f"{video_id}.mp4",
        RAW_ROOT / f"{video_id}.MP4",
        RAW_ROOT / f"{video_id}.mov",
        RAW_ROOT / f"{video_id}.MOV",
    ]

    for path in candidates:
        if path.exists():
            return path

    # Handle processed ID where original extension differs.
    for path in RAW_ROOT.iterdir() if RAW_ROOT.exists() else []:
        if path.stem == video_id:
            return path

    return None


# ============================================================
# CALCULATE INTELLIGENCE
# ============================================================

def calculate_intelligence(events):

    total_events = len(events)

    vision_events = 0
    face_confidences = []
    people_counter = Counter()

    speech_events = 0
    transcript_parts = []
    transcript_words = 0

    sentiment_events = 0
    sentiment_labels = []
    sentiment_confidences = []

    topic_events = 0
    topic_distribution = Counter()
    topic_confidences = {}
    topic_timeline = []

    summary_events = 0
    event_summaries = []

    fusion_events = 0
    fusion_confidences = []
    dominant_modalities = Counter()
    fusion_timeline = []

    for event in events:

        # ----------------------------------------------------
        # VISION
        # ----------------------------------------------------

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
                face.get("confidence", 0)
            )

            if confidence > 0:
                face_confidences.append(confidence)

        # ----------------------------------------------------
        # SPEECH
        # ----------------------------------------------------

        speech = get_speech(event)

        if speech:

            text = str(
                speech.get("text", "")
            ).strip()

            if text:

                speech_events += 1
                transcript_parts.append(text)
                transcript_words += len(text.split())

        # ----------------------------------------------------
        # SENTIMENT
        # ----------------------------------------------------

        sentiment = get_sentiment(event)

        if sentiment:

            label = str(
                sentiment.get("label", "")
            ).strip().lower()

            if label:

                sentiment_events += 1
                sentiment_labels.append(label)

            confidence = safe_float(
                sentiment.get("confidence", 0)
            )

            if confidence > 0:
                sentiment_confidences.append(
                    confidence
                )

        # ----------------------------------------------------
        # TOPICS
        # ----------------------------------------------------

        topics = get_topics(event)

        if topics:
            topic_events += 1

        event_topics = []

        for topic in topics:

            if not isinstance(topic, dict):
                continue

            name = str(
                topic.get("topic", "")
            ).strip()

            confidence = safe_float(
                topic.get("confidence", 0)
            )

            if not name:
                continue

            topic_distribution[name] += 1

            topic_confidences.setdefault(
                name, []
            ).append(confidence)

            event_topics.append(name)

        if event_topics:

            topic_timeline.append(
                {
                    "start_time": safe_float(
                        event.get("start_time", 0)
                    ),
                    "end_time": safe_float(
                        event.get("end_time", 0)
                    ),
                    "topics": event_topics,
                }
            )

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        summary = get_summary(event)

        if summary:

            summary_events += 1

            event_summaries.append(
                {
                    "event_id": event.get(
                        "event_id"
                    ),
                    "start_time": safe_float(
                        event.get("start_time", 0)
                    ),
                    "end_time": safe_float(
                        event.get("end_time", 0)
                    ),
                    "text": summary,
                }
            )

        # ----------------------------------------------------
        # FUSION
        # ----------------------------------------------------

        fusion = get_fusion(event)

        if fusion:

            fusion_events += 1

            confidence = safe_float(
                fusion.get(
                    "fusion_confidence", 0
                )
            )

            if confidence > 0:
                fusion_confidences.append(
                    confidence
                )

            dominant = str(
                fusion.get(
                    "dominant_modality", ""
                )
            ).strip()

            if dominant:
                dominant_modalities[dominant] += 1

            fusion_timeline.append(
                {
                    "time": safe_float(
                        event.get("start_time", 0)
                    ),
                    "confidence": confidence,
                }
            )

    duration = max(
        [
            safe_float(
                event.get("end_time", 0)
            )
            for event in events
        ],
        default=0,
    )

    def coverage(count):
        return (
            count / total_events * 100
            if total_events
            else 0
        )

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

    sentiment_distribution = Counter(
        sentiment_labels
    )

    overall_sentiment = (
        sentiment_distribution.most_common(1)[0][0]
        if sentiment_distribution
        else "unknown"
    )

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

    topic_average_confidence = {
        topic: (
            sum(values) / len(values)
            if values
            else 0
        )
        for topic, values
        in topic_confidences.items()
    }

    dominant_modality = (
        dominant_modalities.most_common(1)[0][0]
        if dominant_modalities
        else "unknown"
    )

    return {
        "duration": duration,
        "events": total_events,
        "vision_events": vision_events,
        "people": people_counter,
        "avg_face_confidence": avg_face_confidence,
        "speech_events": speech_events,
        "transcript": " ".join(
            transcript_parts
        ).strip(),
        "transcript_words": transcript_words,
        "sentiment_events": sentiment_events,
        "sentiment_distribution": sentiment_distribution,
        "avg_sentiment_confidence": avg_sentiment_confidence,
        "overall_sentiment": overall_sentiment,
        "topic_events": topic_events,
        "topic_distribution": topic_distribution,
        "topic_average_confidence": topic_average_confidence,
        "topic_timeline": topic_timeline,
        "summary_events": summary_events,
        "event_summaries": event_summaries,
        "fusion_events": fusion_events,
        "avg_fusion_confidence": avg_fusion_confidence,
        "dominant_modalities": dominant_modalities,
        "dominant_modality": dominant_modality,
        "fusion_timeline": fusion_timeline,
        "coverage": coverage_data,
        "coverage_percent": coverage_percent,
        "overall_coverage": overall_coverage,
    }


# ============================================================
# LOAD VIDEOS
# ============================================================

videos = discover_videos()

if not videos:

    st.error(
        "No processed videos found in data/processed/."
    )

    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">NCAI ◈</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-caption">Video Intelligence</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Analysis")

    video_names = [
        video["id"]
        for video in videos
    ]

    selected_name = st.selectbox(
        "Processed video",
        video_names,
        label_visibility="collapsed",
    )

    selected = next(
        video
        for video in videos
        if video["id"] == selected_name
    )

    st.markdown(
        """
        <div class="sidebar-status">
            ● <b>Pipeline Online</b><br>
            <span style="color:#7f8798;">
            Vision · Speech · NLP · Fusion
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Modules")

    st.caption("◉ Vision")
    st.caption("◉ Speech / Whisper")
    st.caption("◉ Sentiment")
    st.caption("◉ Topic Intelligence")
    st.caption("◉ Multimodal Fusion")

    st.markdown("---")

    st.caption(
        "NCAI Multimodal Video Intelligence"
    )

    st.caption(
        "Demo Dashboard"
    )


# ============================================================
# LOAD SELECTED DATA
# ============================================================

events = load_json(
    selected["events"]
)

if not isinstance(events, list):

    st.error(
        f"Could not load {selected['events']}"
    )

    st.stop()


metrics_file = load_json(
    selected["metrics"]
)

summary_file = load_json(
    selected["summary"]
)

data = calculate_intelligence(events)

raw_video = find_raw_video(selected_name)


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero-card">

        <div style="display:flex;
                    justify-content:space-between;
                    align-items:flex-start;
                    gap:20px;">

            <div>

                <div class="brand">
                    NCAI / ARTIFICIAL INTELLIGENCE
                </div>

                <div class="hero-title">
                    Multimodal Video Intelligence
                </div>

                <div class="hero-subtitle">
                    Event-level understanding across vision,
                    speech, sentiment, topics and multimodal fusion.
                </div>

            </div>

            <div class="status-pill">
                ● SYSTEM ONLINE
            </div>

        </div>

    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# VIDEO HEADER
# ============================================================

st.markdown(
    '<div class="section-label">Current Analysis</div>',
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div style="
        display:flex;
        justify-content:space-between;
        align-items:center;
        margin-bottom:14px;
    ">

        <div>
            <div style="
                font-size:24px;
                font-weight:750;
            ">
                {selected_name}
            </div>

            <div style="
                color:#7f8798;
                font-size:13px;
                margin-top:4px;
            ">
                Multimodal event analysis
            </div>
        </div>

        <div style="
            color:#7f8798;
            font-size:13px;
        ">
            {data["events"]} temporal events
        </div>

    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# KEY METRICS
# ============================================================

m1, m2, m3, m4, m5 = st.columns(5)

with m1:
    st.metric(
        "Duration",
        fmt_time(data["duration"]),
    )

with m2:
    st.metric(
        "Events",
        data["events"],
    )

with m3:
    st.metric(
        "People",
        len(data["people"]),
    )

with m4:
    st.metric(
        "Speech Events",
        data["speech_events"],
    )

with m5:
    st.metric(
        "Fusion Coverage",
        f"{data['fusion_events'] / data['events'] * 100:.1f}%"
        if data["events"]
        else "0%",
    )


# ============================================================
# VIDEO + SUMMARY
# ============================================================

st.markdown(
    '<div class="section-label">Video & Intelligence Summary</div>',
    unsafe_allow_html=True,
)

video_col, summary_col = st.columns(
    [1.35, 1],
    gap="large",
)

with video_col:

    if raw_video:

        try:
            st.video(
                str(raw_video)
            )
        except Exception:
            st.info(
                "Video preview unavailable."
            )

    else:

        st.info(
            "Original video file was not found in data/raw/. "
            "Analysis results are still available."
        )


with summary_col:

    existing_summary = ""

    if isinstance(summary_file, dict):

        existing_summary = str(
            summary_file.get(
                "video_summary",
                ""
            )
        ).strip()

    st.markdown(
        """
        <div class="info-card">

            <div class="card-title">
                AI Video Summary
            </div>

        """,
        unsafe_allow_html=True,
    )

    if existing_summary:

        st.markdown(
            f"""
            <div class="card-description"
                 style="font-size:14px;
                        color:#c2c8d5;">
                {existing_summary}
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        topic_names = list(
            data["topic_distribution"].keys()
        )

        topic_text = (
            ", ".join(topic_names)
            if topic_names
            else "general content"
        )

        st.markdown(
            f"""
            <div class="card-description"
                 style="font-size:14px;
                        color:#c2c8d5;">
                This video contains
                <b>{data["events"]}</b> temporal events
                across approximately
                <b>{data["duration"]:.1f}</b> seconds.
                Detected topics include
                <b>{topic_text}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        "<br>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="card-description">
            Dominant modality:
            <b>{data["dominant_modality"].title()}</b><br>
            Overall detected sentiment:
            <b>{data["overall_sentiment"].title()}</b><br>
            Average fusion confidence:
            <b>{data["avg_fusion_confidence"] * 100:.1f}%</b>
        </div>

        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MODALITY OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-label">Multimodal Intelligence</div>',
    unsafe_allow_html=True,
)

modality_data = [
    (
        "👁️",
        "Vision",
        data["vision_events"],
        "Face detection & identity tracking",
    ),
    (
        "🎙️",
        "Speech",
        data["speech_events"],
        "Whisper transcription",
    ),
    (
        "😊",
        "Sentiment",
        data["sentiment_events"],
        "Event-level sentiment",
    ),
    (
        "🧠",
        "Topics",
        data["topic_events"],
        "Semantic topic detection",
    ),
    (
        "🔀",
        "Fusion",
        data["fusion_events"],
        "Cross-modal evidence fusion",
    ),
]

cols = st.columns(5)

for col, item in zip(cols, modality_data):

    icon, name, count, description = item

    with col:

        percentage = (
            count / data["events"] * 100
            if data["events"]
            else 0
        )

        st.markdown(
            f"""
            <div class="modality-card">

                <div class="modality-icon">
                    {icon}
                </div>

                <div class="modality-name">
                    {name}
                </div>

                <div style="
                    font-size:22px;
                    font-weight:750;
                    margin-top:7px;
                ">
                    {count}
                </div>

                <div class="modality-status">
                    {percentage:.0f}% event coverage
                </div>

            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# PIPELINE COVERAGE
# ============================================================

st.markdown(
    '<div class="section-label">Pipeline Coverage</div>',
    unsafe_allow_html=True,
)

coverage_cols = st.columns(3)

for index, (modality, count) in enumerate(
    data["coverage"].items()
):

    with coverage_cols[index % 3]:

        percentage = data[
            "coverage_percent"
        ][modality]

        st.markdown(
            f"""
            <div style="
                margin-bottom:4px;
                font-size:13px;
                font-weight:600;
            ">
                {modality}
                <span style="
                    float:right;
                    color:#8b93a7;
                ">
                    {percentage:.1f}%
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(
            min(percentage / 100, 1)
        )


st.caption(
    f"Average event-level pipeline coverage: "
    f"{data['overall_coverage']:.2f}%. "
    f"This is coverage, not supervised model accuracy."
)


# ============================================================
# SENTIMENT + TOPICS
# ============================================================

st.markdown(
    '<div class="section-label">Semantic Intelligence</div>',
    unsafe_allow_html=True,
)

sent_col, topic_col = st.columns(
    2,
    gap="large",
)

with sent_col:

    st.markdown(
        """
        <div class="card-title">
            😊 Sentiment Analysis
        </div>
        """,
        unsafe_allow_html=True,
    )

    a, b = st.columns(2)

    with a:
        st.metric(
            "Overall",
            data["overall_sentiment"].title(),
        )

    with b:
        st.metric(
            "Confidence",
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
            ),
            height=220,
        )

with topic_col:

    st.markdown(
        """
        <div class="card-title">
            🧠 Topic Intelligence
        </div>
        """,
        unsafe_allow_html=True,
    )

    if data["topic_distribution"]:

        topic_df = pd.DataFrame(
            {
                "Topic": list(
                    data["topic_distribution"].keys()
                ),
                "Events": list(
                    data["topic_distribution"].values()
                ),
            }
        )

        st.bar_chart(
            topic_df.set_index("Topic"),
            height=260,
        )

    else:

        st.info(
            "No topic results available."
        )


# ============================================================
# VISION
# ============================================================

st.markdown(
    '<div class="section-label">Visual Intelligence</div>',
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

    people_rows = [
        {
            "Identity": person,
            "Detected Events": count,
        }
        for person, count
        in data["people"].items()
    ]

    st.dataframe(
        pd.DataFrame(people_rows),
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# FUSION
# ============================================================

st.markdown(
    '<div class="section-label">Multimodal Fusion</div>',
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

    st.line_chart(
        fusion_df.set_index(
            "Time (seconds)"
        ),
        height=240,
    )


# ============================================================
# TRANSCRIPT
# ============================================================

st.markdown(
    '<div class="section-label">Speech Intelligence</div>',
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
        height=220,
    )


# ============================================================
# TIMESTAMPED TRANSCRIPT
# ============================================================

with st.expander(
    "⏱️ View Timestamped Transcript"
):

    transcript_rows = []

    for event in events:

        speech = get_speech(event)

        if not speech:
            continue

        text = str(
            speech.get("text", "")
        ).strip()

        if not text:
            continue

        transcript_rows.append(
            {
                "Start": fmt_time(
                    event.get("start_time", 0)
                ),
                "End": fmt_time(
                    event.get("end_time", 0)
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
# TOPIC TIMELINE
# ============================================================

with st.expander(
    "🧠 View Topic Timeline"
):

    if data["topic_timeline"]:

        topic_rows = []

        for item in data["topic_timeline"]:

            topic_rows.append(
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
            pd.DataFrame(topic_rows),
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No topic timeline available."
        )


# ============================================================
# EVENT TIMELINE
# ============================================================

st.markdown(
    '<div class="section-label">Multimodal Event Timeline</div>',
    unsafe_allow_html=True,
)

for index, event in enumerate(events):

    start = safe_float(
        event.get("start_time", 0)
    )

    end = safe_float(
        event.get("end_time", 0)
    )

    faces = get_faces(event)
    speech = get_speech(event)
    sentiment = get_sentiment(event)
    topics = get_topics(event)
    fusion = get_fusion(event)

    speech_text = (
        str(
            speech.get("text", "")
        ).strip()
        if speech
        else ""
    )

    sentiment_label = (
        str(
            sentiment.get(
                "label",
                "unknown",
            )
        ).title()
        if sentiment
        else "N/A"
    )

    dominant = (
        str(
            fusion.get(
                "dominant_modality",
                "unknown",
            )
        ).title()
        if fusion
        else "N/A"
    )

    topic_names = [
        str(
            topic.get(
                "topic",
                ""
            )
        )
        for topic in topics
        if isinstance(topic, dict)
    ]

    topic_names = [
        topic
        for topic in topic_names
        if topic
    ]

    with st.expander(
        f"EVENT {index + 1:02d}   •   "
        f"{fmt_time(start)} → {fmt_time(end)}"
    ):

        st.markdown(
            f"""
            <div class="event-card">

                <div class="event-time">
                    {fmt_time(start)} → {fmt_time(end)}
                </div>

                <div class="event-id">
                    Multimodal Event {index + 1:02d}
                </div>

                <div>
                    <span class="badge">
                        👤 {len(faces)} face(s)
                    </span>

                    <span class="badge">
                        🎙 {("Speech" if speech else "No Speech")}
                    </span>

                    <span class="badge">
                        😊 {sentiment_label}
                    </span>

                    <span class="badge">
                        🔀 {dominant}
                    </span>
                </div>

                <div class="event-text">
                    {speech_text if speech_text else "No speech transcript for this event."}
                </div>

            </div>
            """,
            unsafe_allow_html=True,
        )

        left, right = st.columns(2)

        with left:

            st.markdown("**👤 Vision**")

            if faces:

                for face in faces:

                    if not isinstance(face, dict):
                        continue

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
                        f"{confidence * 100:.1f}%"
                    )

            else:

                st.caption(
                    "No face detected."
                )

            st.markdown("**😊 Sentiment**")

            if sentiment:

                confidence = safe_float(
                    sentiment.get(
                        "confidence",
                        0,
                    )
                )

                st.write(
                    str(
                        sentiment.get(
                            "label",
                            "unknown",
                        )
                    ).title()
                )

                st.progress(
                    min(confidence, 1),
                    text=f"Confidence {confidence:.3f}",
                )

            else:

                st.caption(
                    "No sentiment result."
                )

        with right:

            st.markdown("**🧠 Topics**")

            if topic_names:

                for topic in topics:

                    if not isinstance(topic, dict):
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

                st.caption(
                    "No topics detected."
                )

            st.markdown("**🔀 Fusion**")

            if fusion:

                confidence = safe_float(
                    fusion.get(
                        "fusion_confidence",
                        0,
                    )
                )

                st.write(
                    f"Dominant modality: "
                    f"**{dominant}**"
                )

                st.progress(
                    min(confidence, 1),
                    text=f"Fusion confidence {confidence:.3f}",
                )

                interpretation = fusion.get(
                    "interpretation",
                    "",
                )

                if interpretation:

                    st.caption(
                        interpretation
                    )


# ============================================================
# RAW DATA
# ============================================================

with st.expander(
    "🧪 Developer / Raw Event Data"
):

    st.json(
        events
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:50px;
        padding-top:20px;
        border-top:1px solid rgba(255,255,255,0.06);
        color:#697184;
        font-size:11px;
        text-align:center;
        letter-spacing:0.3px;
    ">
        NCAI Multimodal Video Intelligence Pipeline
        &nbsp;•&nbsp;
        Vision
        &nbsp;•&nbsp;
        Speech
        &nbsp;•&nbsp;
        NLP
        &nbsp;•&nbsp;
        Multimodal Fusion
    </div>
    """,
    unsafe_allow_html=True,
)

