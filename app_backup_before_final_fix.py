import json
import subprocess
import sys
from pathlib import Path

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
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def format_time(seconds):
    seconds = float(seconds or 0)

    minutes = int(seconds // 60)
    seconds = int(seconds % 60)

    return f"{minutes:02d}:{seconds:02d}"


def get_vision(event):
    return event.get("vision", {})


def get_faces(event):
    vision = get_vision(event)

    if isinstance(vision, dict):
        return vision.get("faces", [])

    return []


def get_speech(event):
    return event.get("speech")


def get_sentiment(event):
    return event.get("sentiment", {})


def get_topics(event):
    return event.get("topics", [])


def get_summary(event):
    summary = event.get("summary", {})

    if isinstance(summary, dict):
        return summary.get("text", "")

    return str(summary)


def get_fusion(event):
    return event.get("fusion", {})


def get_fusion_confidence(event):
    fusion = get_fusion(event)

    if not isinstance(fusion, dict):
        return 0.0

    return float(
        fusion.get(
            "fusion_confidence",
            fusion.get("confidence", 0),
        )
    )


def find_events_file(video_name):

    video_id = Path(video_name).stem

    events_file = (
        PROCESSED_DIR
        / video_id
        / "events.json"
    )

    if events_file.exists():
        return events_file

    return None


def load_events(events_file):

    if not events_file or not events_file.exists():
        return []

    try:

        with open(
            events_file,
            "r",
            encoding="utf-8",
        ) as f:

            data = json.load(f)

        if not isinstance(data, list):
            st.error(
                "events.json does not contain a list of events."
            )
            return []

        return data

    except Exception as e:

        st.error(
            f"Could not load events.json: {e}"
        )

        return []


# ============================================================
# HEADER
# ============================================================

st.title(
    "🎥 Multimodal Video Intelligence Pipeline"
)

st.caption(
    "NCAI — Multimodal Video Analysis Dashboard"
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Pipeline")

st.sidebar.subheader(
    "Upload Video"
)

uploaded_file = st.sidebar.file_uploader(
    "Choose a video",
    type=[
        "mp4",
        "mov",
        "avi",
        "mkv",
    ],
)


# ============================================================
# UPLOAD
# ============================================================

video_path = None
events_file = None


if uploaded_file:

    video_name = Path(
        uploaded_file.name
    ).name

    video_path = RAW_DIR / video_name

    # --------------------------------------------------------
    # Save uploaded video
    # --------------------------------------------------------

    if not video_path.exists():

        with open(
            video_path,
            "wb",
        ) as f:

            f.write(
                uploaded_file.getbuffer()
            )

    st.sidebar.success(
        f"Uploaded: {video_name}"
    )

    st.sidebar.caption(
        f"Size: "
        f"{video_path.stat().st_size / (1024 * 1024):.1f} MB"
    )

    # --------------------------------------------------------
    # Run pipeline
    # --------------------------------------------------------

    run_pipeline = st.sidebar.button(
        "▶️ Run Pipeline",
        type="primary",
        use_container_width=True,
    )

    if run_pipeline:

        st.session_state["pipeline_running"] = True
        st.session_state["pipeline_video"] = video_name

        st.info(
            "🚀 Pipeline started. "
            "This may take some time depending on video length."
        )

        command = [
            sys.executable,
            "main.py",
            "--input",
            str(video_path),
            "--output-dir",
            str(PROCESSED_DIR),
        ]

        log_placeholder = st.empty()

        try:

            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=BASE_DIR,
            )

            logs = []

            for line in process.stdout:

                line = line.rstrip()

                if line:

                    logs.append(line)

                    log_placeholder.code(
                        "\n".join(logs[-35:]),
                        language="text",
                    )

            return_code = process.wait()

            if return_code == 0:

                st.session_state["pipeline_running"] = False

                st.success(
                    "✅ Pipeline completed successfully!"
                )

                events_file = find_events_file(
                    video_name
                )

                if events_file:

                    st.session_state[
                        "events_file"
                    ] = str(events_file)

                    st.rerun()

                else:

                    st.error(
                        "Pipeline completed, "
                        "but events.json was not found."
                    )

            else:

                st.session_state["pipeline_running"] = False

                st.error(
                    f"Pipeline failed with exit code "
                    f"{return_code}."
                )

        except Exception as e:

            st.session_state["pipeline_running"] = False

            st.error(
                f"Could not start pipeline: {e}"
            )


# ============================================================
# SELECT PREVIOUS RESULT
# ============================================================

st.sidebar.divider()

st.sidebar.subheader(
    "📂 Existing Results"
)

processed_videos = []

if PROCESSED_DIR.exists():

    for directory in sorted(
        PROCESSED_DIR.iterdir()
    ):

        if directory.is_dir():

            events = (
                directory / "events.json"
            )

            if events.exists():

                processed_videos.append(
                    directory.name
                )


selected_previous = None

if processed_videos:

    selected_previous = st.sidebar.selectbox(
        "Load processed video",
        ["-- Select --"] + processed_videos,
    )

    if selected_previous != "-- Select --":

        events_file = (
            PROCESSED_DIR
            / selected_previous
            / "events.json"
        )

        st.session_state[
            "events_file"
        ] = str(events_file)

        # Try all common video extensions
        for extension in [
            ".mp4",
            ".mov",
            ".avi",
            ".mkv",
        ]:

            previous_video = (
                RAW_DIR
                / f"{selected_previous}{extension}"
            )

            if previous_video.exists():

                video_path = previous_video
                break


# ============================================================
# LOAD EVENTS
# ============================================================

if "events_file" in st.session_state:

    events_file = Path(
        st.session_state["events_file"]
    )

elif uploaded_file:

    events_file = find_events_file(
        uploaded_file.name
    )


events = load_events(
    events_file
)


# ============================================================
# NO RESULTS
# ============================================================

if not events:

    st.info(
        "👈 Upload a video from the sidebar "
        "and click **Run Pipeline**."
    )

    st.markdown(
        """
        ### Current pipeline

        | Module | Status |
        |---|---|
        | 🎬 Video Ingestion | Ready |
        | 🎤 Speech Recognition | Ready |
        | 👤 Face Detection | Ready |
        | 😊 Sentiment Analysis | Ready |
        | 🏷️ Topic Modeling | Ready |
        | 📝 Summarization | Ready |
        | 🔗 Multimodal Fusion | Ready |

        Upload a video to begin processing.
        """
    )

    st.stop()


# ============================================================
# SIDEBAR STATUS
# ============================================================

st.sidebar.success(
    "✅ Pipeline output loaded"
)

st.sidebar.write(
    f"Events loaded: {len(events)}"
)

if events_file:

    st.sidebar.caption(
        f"Output: {events_file.parent.name}"
    )


# ============================================================
# VIDEO
# ============================================================

st.header(
    "🎬 Input Video"
)

display_video = None


if uploaded_file:

    display_video = video_path

elif video_path and video_path.exists():

    display_video = video_path

elif events_file:

    video_id = events_file.parent.name

    for extension in [
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
    ]:

        candidate = (
            RAW_DIR
            / f"{video_id}{extension}"
        )

        if candidate.exists():

            display_video = candidate
            break


if display_video and display_video.exists():

    st.video(
        str(display_video)
    )

else:

    st.warning(
        "Video file not found, "
        "but processed results are available."
    )


# ============================================================
# PIPELINE OVERVIEW
# ============================================================

st.header(
    "📊 Pipeline Overview"
)

total_events = len(events)


speech_events = sum(
    1
    for event in events
    if event.get("speech")
)


face_events = sum(
    1
    for event in events
    if get_faces(event)
)


sentiment_events = sum(
    1
    for event in events
    if event.get("sentiment")
)


topic_events = sum(
    1
    for event in events
    if event.get("topics")
)


summary_events = sum(
    1
    for event in events
    if event.get("summary")
)


fusion_events = sum(
    1
    for event in events
    if event.get("fusion")
)


col1, col2, col3, col4, col5, col6 = st.columns(6)


with col1:

    st.metric(
        "Events",
        total_events,
    )


with col2:

    st.metric(
        "🎤 Speech",
        speech_events,
    )


with col3:

    st.metric(
        "👤 Face",
        face_events,
    )


with col4:

    st.metric(
        "😊 Sentiment",
        sentiment_events,
    )


with col5:

    st.metric(
        "🏷 Topics",
        topic_events,
    )


with col6:

    st.metric(
        "🔗 Fusion",
        fusion_events,
    )


st.divider()


# ============================================================
# TIMELINE
# ============================================================

st.header(
    "⏱️ Multimodal Timeline"
)

event_numbers = list(
    range(
        1,
        len(events) + 1,
    )
)


selected_event_number = st.selectbox(
    "Select an event",
    event_numbers,
    format_func=lambda x: (
        f"Event {x} — "
        f"{format_time(events[x - 1].get('start_time', 0))} "
        f"→ "
        f"{format_time(events[x - 1].get('end_time', 0))}"
    ),
)


event = events[
    selected_event_number - 1
]


start_time = float(
    event.get(
        "start_time",
        0,
    )
)

end_time = float(
    event.get(
        "end_time",
        0,
    )
)


st.info(
    f"⏱️ Event {selected_event_number}: "
    f"{start_time:.2f}s → {end_time:.2f}s"
)


# ============================================================
# VISION + SENTIMENT
# ============================================================

left, right = st.columns(2)


# ------------------------------------------------------------
# FACE
# ------------------------------------------------------------

with left:

    st.subheader(
        "👤 Vision / Face Recognition"
    )

    faces = get_faces(
        event
    )

    if faces:

        vision = get_vision(event)

        face_count = vision.get(
            "face_count",
            len(faces),
        )

        st.write(
            f"**Faces detected:** {face_count}"
        )

        for index, face in enumerate(faces):

            person_id = face.get(
                "person_id",
                "Unknown",
            )

            confidence = float(
                face.get(
                    "confidence",
                    0,
                )
            )

            st.write(
                f"**Person {index + 1}:** "
                f"{person_id}"
            )

            st.progress(
                min(
                    max(
                        confidence,
                        0,
                    ),
                    1,
                )
            )

            st.caption(
                f"Detection confidence: "
                f"{confidence * 100:.1f}%"
            )

    else:

        st.info(
            "No face detected."
        )


# ------------------------------------------------------------
# SENTIMENT
# ------------------------------------------------------------

with right:

    st.subheader(
        "😊 Sentiment Analysis"
    )

    sentiment = get_sentiment(
        event
    )

    if sentiment:

        label = sentiment.get(
            "label",
            "unknown",
        )

        confidence = float(
            sentiment.get(
                "confidence",
                0,
            )
        )

        st.metric(
            "Sentiment",
            label.capitalize(),
        )

        st.progress(
            min(
                max(
                    confidence,
                    0,
                ),
                1,
            )
        )

        st.caption(
            f"Confidence: "
            f"{confidence * 100:.1f}%"
        )

    else:

        st.info(
            "No sentiment result."
        )


st.divider()


# ============================================================
# SPEECH
# ============================================================

st.subheader(
    "🎤 Speech Recognition"
)

speech = get_speech(
    event
)

if speech:

    speech_text = speech.get(
        "text",
        "",
    )

    speech_start = float(
        speech.get(
            "start_time",
            start_time,
        )
    )

    speech_end = float(
        speech.get(
            "end_time",
            end_time,
        )
    )

    st.write(
        speech_text
    )

    st.caption(
        f"Speech timing: "
        f"{speech_start:.2f}s → "
        f"{speech_end:.2f}s"
    )

    words = speech.get(
        "words",
        [],
    )

    if words:

        with st.expander(
            f"🔤 Word-level timestamps "
            f"({len(words)} words)"
        ):

            for word in words:

                word_text = word.get(
                    "word",
                    "",
                )

                word_start = float(
                    word.get(
                        "start_time",
                        0,
                    )
                )

                word_end = float(
                    word.get(
                        "end_time",
                        0,
                    )
                )

                st.write(
                    f"`{word_start:.2f}s - "
                    f"{word_end:.2f}s` "
                    f"**{word_text}**"
                )

else:

    st.info(
        "No speech detected."
    )


st.divider()


# ============================================================
# TOPICS + SUMMARY
# ============================================================

left, right = st.columns(2)


# ------------------------------------------------------------
# TOPICS
# ------------------------------------------------------------

with left:

    st.subheader(
        "🏷️ Topic Modeling"
    )

    topics = get_topics(
        event
    )

    if topics:

        for topic in topics:

            if isinstance(
                topic,
                dict,
            ):

                topic_name = topic.get(
                    "topic",
                    "Unknown",
                )

                confidence = float(
                    topic.get(
                        "confidence",
                        0,
                    )
                )

                st.write(
                    f"**{topic_name}**"
                )

                st.progress(
                    min(
                        max(
                            confidence,
                            0,
                        ),
                        1,
                    )
                )

                st.caption(
                    f"{confidence * 100:.1f}% confidence"
                )

            else:

                st.write(
                    str(topic)
                )

    else:

        st.info(
            "No topics detected for this event."
        )


# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

with right:

    st.subheader(
        "📝 Summary"
    )

    summary_text = get_summary(
        event
    )

    if summary_text:

        st.write(
            summary_text
        )

    else:

        st.info(
            "No summary available."
        )


st.divider()


# ============================================================
# MULTIMODAL FUSION
# ============================================================

st.header(
    "🔗 Multimodal Fusion"
)

fusion = get_fusion(
    event
)

if fusion:

    fusion_col1, fusion_col2 = st.columns(2)

    with fusion_col1:

        dominant = fusion.get(
            "dominant_modality",
            "Unknown",
        )

        confidence = get_fusion_confidence(
            event
        )

        st.metric(
            "Dominant Modality",
            str(dominant).capitalize(),
        )

        st.progress(
            min(
                max(
                    confidence,
                    0,
                ),
                1,
            )
        )

        st.caption(
            f"Fusion confidence: "
            f"{confidence * 100:.1f}%"
        )

    with fusion_col2:

        modalities = event.get(
            "modalities",
            {},
        )

        st.write(
            "**Active Modalities**"
        )

        for name, active in modalities.items():

            if active:

                st.success(
                    f"✓ {name.capitalize()}"
                )

            else:

                st.write(
                    f"○ {name.capitalize()}"
                )

    interpretation = fusion.get(
        "interpretation",
        "",
    )

    if interpretation:

        st.info(
            interpretation
        )

else:

    st.info(
        "Fusion result unavailable."
    )


st.divider()


# ============================================================
# RAW EVENT
# ============================================================

with st.expander(
    "🔍 View Raw Event JSON"
):

    st.json(
        event
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Multimodal Video Intelligence Pipeline | NCAI"
)