from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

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
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

RAW_ROOT.mkdir(parents=True, exist_ok=True)
PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #0b0f14;
        color: #e8edf3;
    }

    [data-testid="stHeader"] {
        background: #0b0f14;
    }

    [data-testid="stSidebar"] {
        background: #10151c;
        border-right: 1px solid #222c36;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3 {
        color: #f4f7fa !important;
    }

    p, span, label {
        color: #c7d0da;
    }

    .brand {
        font-size: 1.45rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 3px;
    }

    .brand-sub {
        color: #8793a1;
        font-size: 0.82rem;
        margin-bottom: 25px;
    }

    .eyebrow {
        color: #7f8b99;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    .upload-box {
        background: #111820;
        border: 1px solid #2a3540;
        border-radius: 14px;
        padding: 22px;
        margin: 12px 0 20px 0;
    }

    .section-note {
        color: #8793a1;
        font-size: 0.85rem;
    }

    [data-testid="stMetric"] {
        background: #111820;
        border: 1px solid #222c36;
        border-radius: 12px;
        padding: 14px;
    }

    [data-testid="stMetricLabel"] {
        color: #8d99a7 !important;
    }

    [data-testid="stMetricValue"] {
        color: #f1f5f9 !important;
    }

    [data-testid="stExpander"] {
        background: #111820;
        border: 1px solid #222c36;
        border-radius: 10px;
    }

    .stButton > button {
        border-radius: 8px;
        min-height: 42px;
    }

    .status-online {
        color: #78d89b;
        font-weight: 600;
        font-size: 0.84rem;
    }

    .status-processing {
        color: #f2c66d;
        font-weight: 600;
        font-size: 0.84rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

def load_json(path: Path, default=None):
    if default is None:
        default = {}

    try:
        if not path.exists():
            return default

        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    except Exception:
        return default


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


def normalize_events(data):
    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ("events", "data", "results"):
            if isinstance(data.get(key), list):
                return data[key]

    return []


def get_vision(event):
    return event.get("vision") or {}


def get_faces(event):
    vision = get_vision(event)

    faces = vision.get("faces")

    if isinstance(faces, list):
        return faces

    if isinstance(faces, dict):
        return [faces]

    return []


def get_speech(event):
    return event.get("speech") or {}


def get_sentiment(event):
    return event.get("sentiment") or {}


def get_topics(event):
    value = event.get("topics")

    if value is None:
        value = event.get("topic")

    if isinstance(value, dict):
        return value

    if isinstance(value, list):
        return {"topics": value}

    return {}


def get_summary(event):
    value = event.get("summary")

    if isinstance(value, str):
        return value

    if isinstance(value, dict):
        for key in ("text", "summary", "content"):
            if value.get(key):
                return str(value[key])

    return ""


def get_fusion(event):
    return event.get("fusion") or {}


def transcript_text(speech):
    for key in (
        "text",
        "transcript",
        "normalized_text",
        "event_text",
    ):
        value = speech.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    words = speech.get("words")

    if isinstance(words, list):
        output = []

        for word in words:
            if isinstance(word, dict):
                text = word.get("word") or word.get("text") or ""
            else:
                text = str(word)

            if text:
                output.append(text)

        return " ".join(output).strip()

    return ""


def sentiment_label(sentiment):
    for key in ("label", "sentiment", "class"):
        value = sentiment.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip().title()

    return "Unknown"


def sentiment_confidence(sentiment):
    for key in ("confidence", "score", "probability"):
        if key in sentiment:
            return safe_float(sentiment[key])

    return 0.0


def topic_names(topics):
    if not isinstance(topics, dict):
        return []

    values = topics.get(
        "topics",
        topics.get(
            "labels",
            topics.get("detected_topics"),
        ),
    )

    if isinstance(values, list):

        output = []

        for item in values:

            if isinstance(item, str):
                output.append(item)

            elif isinstance(item, dict):
                name = (
                    item.get("topic")
                    or item.get("label")
                    or item.get("name")
                )

                if name:
                    output.append(str(name))

        return output

    for key in ("topic", "label", "name"):

        value = topics.get(key)

        if isinstance(value, str) and value.strip():
            return [value.strip()]

    return []


def fusion_confidence(fusion):
    for key in (
        "confidence",
        "fusion_confidence",
        "evidence_strength",
        "score",
    ):
        if key in fusion:
            return safe_float(fusion[key])

    return 0.0


def dominant_modality(fusion):
    for key in (
        "dominant_modality",
        "dominant",
        "primary_modality",
    ):
        value = fusion.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip().title()

    return "Speech"


def event_start(event):
    return safe_float(
        event.get(
            "start_time",
            event.get("start", 0),
        )
    )


def event_end(event):
    return safe_float(
        event.get(
            "end_time",
            event.get("end", event_start(event)),
        )
    )


def event_index(event, fallback):
    return (
        event.get("index")
        or event.get("event_index")
        or event.get("id")
        or fallback
    )


def discover_analyses():
    if not PROCESSED_ROOT.exists():
        return []

    result = []

    for folder in sorted(PROCESSED_ROOT.iterdir()):

        if not folder.is_dir():
            continue

        if (
            (folder / "events.json").exists()
            or (folder / "metrics.json").exists()
        ):
            result.append(folder.name)

    return result


def discover_video(video_id):
    for path in RAW_ROOT.iterdir():

        if not path.is_file():
            continue

        if path.stem == video_id:
            return path

    return None


def calculate_analysis(events, metrics):
    total = len(events)

    vision_events = 0
    speech_events = 0
    sentiment_events = 0
    topic_events = 0
    summary_events = 0
    fusion_events = 0

    identities = set()
    face_confidences = []

    transcript_parts = []
    transcript_words = 0

    sentiment_counts = Counter()
    sentiment_confidences = []

    topic_counts = Counter()

    fusion_confidences = []
    dominant_modalities = []

    rows = []

    for position, event in enumerate(events, 1):

        vision = get_vision(event)
        faces = get_faces(event)
        speech = get_speech(event)
        sentiment = get_sentiment(event)
        topics = get_topics(event)
        summary = get_summary(event)
        fusion = get_fusion(event)

        if vision:
            vision_events += 1

        for face in faces:

            if not isinstance(face, dict):
                continue

            confidence = (
                face.get("confidence")
                or face.get("det_score")
                or face.get("score")
            )

            if confidence is not None:
                face_confidences.append(
                    safe_float(confidence)
                )

            identity = (
                face.get("identity")
                or face.get("person_id")
                or face.get("name")
            )

            if identity:
                identities.add(str(identity))

        text = transcript_text(speech)

        if text:
            speech_events += 1
            transcript_parts.append(text)
            transcript_words += len(text.split())

        label = sentiment_label(sentiment)

        if sentiment and label != "Unknown":
            sentiment_events += 1
            sentiment_counts[label] += 1

            confidence = sentiment_confidence(sentiment)

            if confidence:
                sentiment_confidences.append(confidence)

        topics_found = topic_names(topics)

        if topics_found:
            topic_events += 1

            for topic in topics_found:
                topic_counts[topic] += 1

        if summary:
            summary_events += 1

        fconf = fusion_confidence(fusion)

        if fusion or fconf:
            fusion_events += 1

        if fconf:
            fusion_confidences.append(fconf)

        dominant = dominant_modality(fusion)

        if dominant:
            dominant_modalities.append(dominant)

        start = event_start(event)
        end = event_end(event)

        rows.append(
            {
                "Event": event_index(event, position),
                "Start": fmt_time(start),
                "End": fmt_time(end),
                "Duration": f"{max(0, end - start):.2f}s",
                "Speech": "Yes" if text else "No",
                "Faces": len(faces),
                "Sentiment": label,
                "Topics": ", ".join(topics_found) if topics_found else "—",
                "Fusion": (
                    f"{fconf * 100:.1f}%"
                    if fconf
                    else "—"
                ),
            }
        )

    duration = 0.0

    if isinstance(metrics, dict):
        duration = safe_float(
            metrics.get("duration")
            or metrics.get("video_duration")
            or metrics.get("duration_seconds")
        )

    if not duration and events:
        duration = max(event_end(e) for e in events)

    avg_face = (
        sum(face_confidences)
        / len(face_confidences)
        if face_confidences
        else 0
    )

    avg_sentiment = (
        sum(sentiment_confidences)
        / len(sentiment_confidences)
        if sentiment_confidences
        else 0
    )

    avg_fusion = (
        sum(fusion_confidences)
        / len(fusion_confidences)
        if fusion_confidences
        else 0
    )

    overall_sentiment = (
        sentiment_counts.most_common(1)[0][0]
        if sentiment_counts
        else "Unknown"
    )

    dominant = (
        Counter(dominant_modalities).most_common(1)[0][0]
        if dominant_modalities
        else "Unknown"
    )

    coverage = {
        "Vision": vision_events / total if total else 0,
        "Speech": speech_events / total if total else 0,
        "Sentiment": sentiment_events / total if total else 0,
        "Topics": topic_events / total if total else 0,
        "Summary": summary_events / total if total else 0,
        "Fusion": fusion_events / total if total else 0,
    }

    overall_coverage = (
        sum(coverage.values()) / len(coverage)
        if coverage
        else 0
    )

    return {
        "duration": duration,
        "events": total,
        "vision_events": vision_events,
        "speech_events": speech_events,
        "sentiment_events": sentiment_events,
        "topic_events": topic_events,
        "summary_events": summary_events,
        "fusion_events": fusion_events,
        "identities": identities,
        "avg_face": avg_face,
        "avg_sentiment": avg_sentiment,
        "avg_fusion": avg_fusion,
        "overall_sentiment": overall_sentiment,
        "dominant": dominant,
        "transcript_parts": transcript_parts,
        "transcript_words": transcript_words,
        "sentiment_counts": sentiment_counts,
        "topic_counts": topic_counts,
        "fusion_confidences": fusion_confidences,
        "coverage": coverage,
        "overall_coverage": overall_coverage,
        "rows": rows,
    }


# ============================================================
# REAL PIPELINE EXECUTION
# ============================================================

def process_uploaded_video(uploaded_file):
    """
    Save an uploaded video into data/raw and execute the
    project's real multimodal pipeline.

    Returns:
        destination: saved video path
        result_path: generated events.json path
        video_id: processed analysis directory name
    """

    import re

    filename = Path(uploaded_file.name).name

    # Keep the original extension but make the filename safe.
    suffix = Path(filename).suffix.lower()

    if suffix not in {".mp4", ".mov", ".m4v", ".avi"}:
        raise ValueError(
            f"Unsupported video format: {suffix}"
        )

    stem = Path(filename).stem

    # Remove problematic Unicode/special characters while keeping
    # the filename readable.
    safe_stem = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        stem,
    ).strip("._-")

    if not safe_stem:
        safe_stem = "uploaded_video"

    video_id = safe_stem
    destination = RAW_ROOT / f"{video_id}{suffix}"

    # Avoid accidental collisions with an existing raw video.
    counter = 1

    while destination.exists():
        video_id = f"{safe_stem}_{counter}"
        destination = RAW_ROOT / f"{video_id}{suffix}"
        counter += 1

    RAW_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(destination, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Import only when analysis actually starts.
    from main import run_pipeline

    result_path = run_pipeline(
        video_path=destination,
        sample_fps=1.0,
    )

    return destination, Path(result_path), video_id


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">NCAI ◈</div>
        <div class="brand-sub">
        Multimodal Video Intelligence
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### System")

    st.markdown(
        '<div class="status-online">● Pipeline Online</div>',
        unsafe_allow_html=True,
    )

    st.markdown("")

    st.markdown("**Modules**")
    st.caption("Vision / Face Recognition")
    st.caption("Speech / Whisper")
    st.caption("Sentiment Intelligence")
    st.caption("Topic Intelligence")
    st.caption("Multimodal Fusion")

    st.markdown("---")

    analyses = discover_analyses()

    if analyses:

        # If a newly uploaded video has just been processed,
        # automatically select that analysis after rerun.
        preferred_analysis = st.session_state.get(
            "selected_analysis"
        )

        if (
            preferred_analysis
            and preferred_analysis in analyses
        ):
            default_index = analyses.index(
                preferred_analysis
            )

        elif "IMG_3714" in analyses:
            default_index = analyses.index(
                "IMG_3714"
            )

        else:
            default_index = 0

        selected_analysis = st.selectbox(
            "Processed Analysis",
            analyses,
            index=default_index,
        )

        # Keep the current selection persistent.
        st.session_state[
            "selected_analysis"
        ] = selected_analysis

    else:
        selected_analysis = None

    st.markdown("---")

    st.caption(
        "NCAI Multimodal Video Intelligence"
    )

    st.caption(
        "Demo Build • Python + Streamlit"
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="eyebrow">NCAI • AI RESEARCH SYSTEM</div>',
    unsafe_allow_html=True,
)

st.title("Multimodal Video Intelligence")

st.write(
    "Upload a new video or inspect an existing pipeline analysis."
)


# ============================================================
# UPLOAD / NEW ANALYSIS
# ============================================================

st.markdown("## Analyze New Video")

st.markdown(
    """
    <div class="upload-box">
    <b>Run the NCAI pipeline on a new video</b><br>
    <span class="section-note">
    Supported formats: MP4, MOV, M4V, AVI
    </span>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Choose a video",
    type=[
        "mp4",
        "mov",
        "m4v",
        "avi",
    ],
)

if uploaded_file:

    st.success(
        f"Selected: {uploaded_file.name} "
        f"({uploaded_file.size / (1024 * 1024):.1f} MB)"
    )

    preview_col, action_col = st.columns(
        [2, 1]
    )

    with preview_col:

        st.video(
            uploaded_file
        )

    with action_col:

        st.markdown("### Ready")

        st.write(
            "The uploaded video will be processed "
            "using the real NCAI multimodal pipeline."
        )

        analyze_button = st.button(
            "🚀 Analyze Video",
            type="primary",
            use_container_width=True,
        )

        if analyze_button:

            status = st.status(
                "Running NCAI Multimodal Pipeline...",
                expanded=True,
            )

            try:

                status.write(
                    "Saving uploaded video..."
                )

                destination, result_path, video_id = (
                    process_uploaded_video(
                        uploaded_file
                    )
                )

                # Tell the dashboard which analysis to display
                # after Streamlit reruns the script.
                st.session_state[
                    "selected_analysis"
                ] = video_id

                status.write(
                    "Video ingestion and multimodal processing completed."
                )

                status.write(
                    "Events, metrics and video-level summary generated."
                )

                status.update(
                    label="Analysis Complete",
                    state="complete",
                    expanded=False,
                )

                st.success(
                    f"Analysis completed for "
                    f"**{destination.stem}**."
                )

                st.info(
                    "Scroll down to inspect the newly generated results."
                )

                st.rerun()

            except Exception as exc:

                status.update(
                    label="Pipeline Error",
                    state="error",
                    expanded=True,
                )

                st.error(
                    f"{type(exc).__name__}: {exc}"
                )

                st.exception(exc)


# ============================================================
# SELECTED ANALYSIS
# ============================================================

if not selected_analysis:

    st.info(
        "Upload a video above to start your first analysis."
    )

    st.stop()


analysis_dir = (
    PROCESSED_ROOT / selected_analysis
)

events_data = load_json(
    analysis_dir / "events.json",
    [],
)

metrics_data = load_json(
    analysis_dir / "metrics.json",
    {},
)

summary_data = load_json(
    analysis_dir / "video_summary.json",
    {},
)

events = normalize_events(events_data)

if not events:

    st.warning(
        f"No events.json data found for {selected_analysis}."
    )

    st.stop()

analysis = calculate_analysis(
    events,
    metrics_data,
)

video_path = discover_video(
    selected_analysis
)


# ============================================================
# ANALYSIS HEADER
# ============================================================

st.markdown("---")

st.markdown(
    f"### Current Analysis: `{selected_analysis}`"
)

st.caption(
    f"{analysis['events']} synchronized temporal events"
)


# ============================================================
# KPI
# ============================================================

c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.metric(
        "Duration",
        fmt_time(analysis["duration"]),
    )

with c2:
    st.metric(
        "Events",
        analysis["events"],
    )

with c3:
    st.metric(
        "Identities",
        len(analysis["identities"]),
    )

with c4:
    st.metric(
        "Speech Events",
        analysis["speech_events"],
    )

with c5:
    st.metric(
        "Fusion",
        f"{analysis['avg_fusion'] * 100:.1f}%",
    )


# ============================================================
# VIDEO + SUMMARY
# ============================================================

left, right = st.columns(
    [1.4, 1]
)

with left:

    st.subheader("Video Preview")

    if video_path and video_path.exists():

        st.video(
            str(video_path)
        )

    else:

        st.warning(
            "Original video file was not found."
        )


with right:

    st.subheader("AI Analysis Summary")

    summary_text = ""

    if isinstance(summary_data, dict):

        for key in (
            "text",
            "summary",
            "video_summary",
            "content",
        ):

            value = summary_data.get(key)

            if isinstance(value, str) and value.strip():

                summary_text = value.strip()
                break

    elif isinstance(summary_data, str):

        summary_text = summary_data

    if summary_text:

        st.info(summary_text)

    else:

        st.info(
            "No video-level summary available."
        )

    st.markdown("")

    x, y = st.columns(2)

    with x:
        st.metric(
            "Dominant Modality",
            analysis["dominant"],
        )

    with y:
        st.metric(
            "Overall Sentiment",
            analysis["overall_sentiment"],
        )


# ============================================================
# PIPELINE HEALTH
# ============================================================

st.markdown("---")

st.subheader("Pipeline Health")

st.caption(
    "Coverage describes whether a module produced output. "
    "It is not supervised model accuracy."
)

health = st.columns(6)

for column, (name, value) in zip(
    health,
    analysis["coverage"].items(),
):

    with column:

        events_count = round(
            value * analysis["events"]
        )

        st.metric(
            name,
            f"{value * 100:.1f}%",
            f"{events_count}/{analysis['events']}",
        )

st.progress(
    analysis["overall_coverage"],
    text=(
        "Average event-level pipeline coverage: "
        f"{analysis['overall_coverage'] * 100:.1f}%"
    ),
)


# ============================================================
# INTELLIGENCE OVERVIEW
# ============================================================

st.markdown("---")

st.subheader("Intelligence Overview")

a, b, c, d = st.columns(4)

with a:
    st.markdown("**VISION**")
    st.metric(
        "Face Events",
        analysis["vision_events"],
    )
    st.caption(
        f"Average confidence: "
        f"{analysis['avg_face'] * 100:.1f}%"
    )

with b:
    st.markdown("**SPEECH**")
    st.metric(
        "Speech Events",
        analysis["speech_events"],
    )
    st.caption(
        f"{analysis['transcript_words']} transcript words"
    )

with c:
    st.markdown("**SEMANTIC**")
    st.metric(
        "Sentiment Events",
        analysis["sentiment_events"],
    )
    st.caption(
        f"Overall: {analysis['overall_sentiment']}"
    )

with d:
    st.markdown("**FUSION**")
    st.metric(
        "Fusion Events",
        analysis["fusion_events"],
    )
    st.caption(
        f"Evidence: {analysis['avg_fusion'] * 100:.1f}%"
    )


# ============================================================
# SENTIMENT + TOPICS
# ============================================================

st.markdown("---")

st.subheader("Semantic Intelligence")

sem1, sem2 = st.columns(2)

with sem1:

    st.markdown("**Sentiment Distribution**")

    if analysis["sentiment_counts"]:

        df = pd.DataFrame(
            {
                "Sentiment": list(
                    analysis["sentiment_counts"].keys()
                ),
                "Events": list(
                    analysis["sentiment_counts"].values()
                ),
            }
        ).set_index("Sentiment")

        st.bar_chart(df)

    else:

        st.info(
            "No sentiment data available."
        )


with sem2:

    st.markdown("**Topic Intelligence**")

    if analysis["topic_counts"]:

        df = pd.DataFrame(
            {
                "Topic": list(
                    analysis["topic_counts"].keys()
                ),
                "Events": list(
                    analysis["topic_counts"].values()
                ),
            }
        ).set_index("Topic")

        st.bar_chart(df)

    else:

        st.info(
            "No topic detections were generated "
            "for this analysis."
        )


# ============================================================
# FUSION
# ============================================================

st.markdown("---")

st.subheader("Multimodal Fusion")

f1, f2, f3 = st.columns(3)

with f1:
    st.metric(
        "Average Fusion Confidence",
        f"{analysis['avg_fusion'] * 100:.1f}%",
    )

with f2:
    st.metric(
        "Dominant Modality",
        analysis["dominant"],
    )

with f3:
    st.metric(
        "Fusion Events",
        analysis["fusion_events"],
        f"of {analysis['events']}",
    )

if analysis["fusion_confidences"]:

    fusion_df = pd.DataFrame(
        {
            "Event": range(
                1,
                len(
                    analysis["fusion_confidences"]
                ) + 1,
            ),
            "Confidence": [
                value * 100
                for value in analysis[
                    "fusion_confidences"
                ]
            ],
        }
    ).set_index("Event")

    st.line_chart(
        fusion_df
    )


# ============================================================
# SPEECH
# ============================================================

st.markdown("---")

st.subheader("Speech Intelligence")

s1, s2 = st.columns(2)

with s1:
    st.metric(
        "Speech Events",
        analysis["speech_events"],
    )

with s2:
    st.metric(
        "Transcript Words",
        analysis["transcript_words"],
    )

transcript = " ".join(
    analysis["transcript_parts"]
).strip()

if transcript:

    with st.expander(
        "Full Transcript",
        expanded=False,
    ):

        st.write(transcript)

else:

    st.info(
        "No transcript available."
    )


# ============================================================
# VISUAL
# ============================================================

st.markdown("---")

st.subheader("Visual Intelligence")

v1, v2, v3 = st.columns(3)

with v1:
    st.metric(
        "Unique Identities",
        len(analysis["identities"]),
    )

with v2:
    st.metric(
        "Face Events",
        analysis["vision_events"],
    )

with v3:
    st.metric(
        "Average Face Confidence",
        f"{analysis['avg_face'] * 100:.1f}%",
    )

if analysis["identities"]:

    st.caption(
        "Detected identities: "
        + ", ".join(
            sorted(analysis["identities"])
        )
    )


# ============================================================
# EVENT TIMELINE
# ============================================================

st.markdown("---")

st.subheader("Multimodal Event Timeline")

st.caption(
    "Five-second temporal windows produced by the pipeline."
)

timeline_df = pd.DataFrame(
    analysis["rows"]
)

st.dataframe(
    timeline_df,
    use_container_width=True,
    hide_index=True,
    height=430,
)


# ============================================================
# EVENT INSPECTOR
# ============================================================

st.markdown("---")

st.subheader("Event Inspector")

event_numbers = list(
    range(len(events))
)

selected_position = st.selectbox(
    "Select temporal event",
    event_numbers,
    format_func=lambda i: (
        f"Event {event_index(events[i], i + 1)}  ·  "
        f"{fmt_time(event_start(events[i]))} → "
        f"{fmt_time(event_end(events[i]))}"
    ),
)

event = events[selected_position]

speech = get_speech(event)
vision = get_vision(event)
faces = get_faces(event)
sentiment = get_sentiment(event)
topics = get_topics(event)
fusion = get_fusion(event)
summary = get_summary(event)

e1, e2, e3, e4 = st.columns(4)

with e1:
    st.metric(
        "Faces",
        len(faces),
    )

with e2:
    st.metric(
        "Sentiment",
        sentiment_label(sentiment),
    )

with e3:
    st.metric(
        "Topics",
        len(topic_names(topics)),
    )

with e4:
    fc = fusion_confidence(fusion)
    st.metric(
        "Fusion",
        f"{fc * 100:.1f}%"
        if fc
        else "—",
    )


event_left, event_right = st.columns(2)

with event_left:

    st.markdown("**Speech**")

    text = transcript_text(speech)

    if text:
        st.info(text)
    else:
        st.caption("No speech detected.")

    st.markdown("**Vision**")

    if faces:

        face_rows = []

        for number, face in enumerate(
            faces,
            1,
        ):

            if not isinstance(face, dict):
                continue

            identity = (
                face.get("identity")
                or face.get("person_id")
                or face.get("name")
                or f"Person_{number:03d}"
            )

            confidence = (
                face.get("confidence")
                or face.get("det_score")
                or face.get("score")
                or 0
            )

            face_rows.append(
                {
                    "Identity": identity,
                    "Confidence": (
                        f"{safe_float(confidence) * 100:.1f}%"
                    ),
                }
            )

        if face_rows:

            st.dataframe(
                pd.DataFrame(face_rows),
                use_container_width=True,
                hide_index=True,
            )

    else:

        st.caption(
            "No faces detected."
        )


with event_right:

    st.markdown("**Sentiment**")

    label = sentiment_label(sentiment)

    if label != "Unknown":

        st.write(label)

        confidence = sentiment_confidence(
            sentiment
        )

        if confidence:

            st.progress(
                min(confidence, 1.0),
                text=(
                    f"Confidence: "
                    f"{confidence * 100:.1f}%"
                ),
            )

    else:

        st.caption(
            "No sentiment output."
        )

    st.markdown("**Topics**")

    names = topic_names(topics)

    if names:

        for name in names:
            st.write(f"• {name}")

    else:

        st.caption(
            "No topics detected."
        )

    st.markdown("**Summary**")

    if summary:
        st.write(summary)
    else:
        st.caption(
            "No event summary."
        )


with st.expander(
    "Event Fusion Details",
    expanded=False,
):

    if fusion:
        st.json(fusion)
    else:
        st.caption(
            "No fusion information."
        )


with st.expander(
    "Raw Event JSON",
    expanded=False,
):

    st.json(event)


# ============================================================
# RAW OUTPUTS
# ============================================================

st.markdown("---")

st.subheader("Pipeline Outputs")

with st.expander(
    "events.json",
    expanded=False,
):
    st.json(events_data)

with st.expander(
    "metrics.json",
    expanded=False,
):
    st.json(metrics_data)

with st.expander(
    "video_summary.json",
    expanded=False,
):
    st.json(summary_data)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "NCAI Multimodal Video Intelligence • "
    "Vision + Speech + Sentiment + Topics + Fusion"
)
