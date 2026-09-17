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
    try:
        seconds = float(seconds or 0)
    except (TypeError, ValueError):
        seconds = 0.0

    minutes = int(seconds // 60)
    seconds = int(seconds % 60)

    return f"{minutes:02d}:{seconds:02d}"


def get_vision(event):
    vision = event.get("vision", {})

    if isinstance(vision, dict):
        return vision

    return {}


def get_faces(event):
    """
    IMPORTANT:
    Face information is stored in:

        event["vision"]["faces"]
    """

    vision = get_vision(event)

    faces = vision.get("faces", [])

    if isinstance(faces, list):
        return faces

    return []


def get_face_count(event):
    """
    Face count is stored in:

        event["vision"]["face_count"]
    """

    vision = get_vision(event)

    try:
        return int(vision.get("face_count", 0))
    except (TypeError, ValueError):
        return 0


def get_speech(event):
    speech = event.get("speech")

    if isinstance(speech, dict):
        return speech

    return None


def get_sentiment(event):
    sentiment = event.get("sentiment", {})

    if isinstance(sentiment, dict):
        return sentiment

    return {}


def get_topics(event):
    topics = event.get("topics", [])

    if isinstance(topics, list):
        return topics

    return []


def get_summary(event):
    summary = event.get("summary", {})

    if isinstance(summary, dict):
        return summary.get("text", "")

    if summary is None:
        return ""

    return str(summary)


def get_fusion(event):
    fusion = event.get("fusion", {})

    if isinstance(fusion, dict):
        return fusion

    return {}


def get_modalities(event):
    modalities = event.get("modalities", {})

    if isinstance(modalities, dict):
        return modalities

    return {}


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

    if not events_file:
        return []

    if not events_file.exists():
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


def find_video_for_id(video_id):

    extensions = [
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
    ]

    for extension in extensions:

        candidate = (
            RAW_DIR
            / f"{video_id}{extension}"
        )

        if candidate.exists():
            return candidate

    return None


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

st.sidebar.title(
    "⚙️ Pipeline"
)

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
# INITIAL VARIABLES
# ============================================================

video_path = None
events_file = None


# ============================================================
# UPLOAD VIDEO
# ============================================================

if uploaded_file:

    video_name = Path(
        uploaded_file.name
    ).name

    video_path = (
        RAW_DIR
        / video_name
    )

    # Save uploaded video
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
    # RUN PIPELINE
    # --------------------------------------------------------

    run_pipeline = st.sidebar.button(
        "▶️ Run Pipeline",
        type="primary",
        use_container_width=True,
    )

    if run_pipeline:

        st.info(
            "🚀 Pipeline started. "
            "Please wait while the video is processed."
        )

        # IMPORTANT:
        #
        # main.py accepts:
        #
        #     python main.py VIDEO
        #
        # It does NOT accept:
        #
        #     --input
        #     --output-dir
        #
        command = [
            sys.executable,
            "main.py",
            str(video_path),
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
                        "\n".join(
                            logs[-40:]
                        ),
                        language="text",
                    )

            return_code = process.wait()

            if return_code == 0:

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

                    st.session_state[
                        "selected_video"
                    ] = Path(
                        video_name
                    ).stem

                    st.rerun()

                else:

                    st.error(
                        "Pipeline completed, "
                        "but events.json was not found."
                    )

            else:

                st.error(
                    f"❌ Pipeline failed "
                    f"with exit code {return_code}."
                )

        except Exception as e:

            st.error(
                f"❌ Could not start pipeline: {e}"
            )


# ============================================================
# EXISTING RESULTS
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

        if not directory.is_dir():
            continue

        events_path = (
            directory
            / "events.json"
        )

        if events_path.exists():

            processed_videos.append(
                directory.name
            )


if processed_videos:

    default_index = 0

    previous_selection = st.session_state.get(
        "selected_video"
    )

    if previous_selection in processed_videos:

        default_index = (
            processed_videos.index(
                previous_selection
            ) + 1
        )

    selected_previous = st.sidebar.selectbox(
        "Load processed video",
        ["-- Select --"] + processed_videos,
        index=default_index,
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

        st.session_state[
            "selected_video"
        ] = selected_previous

        previous_video = (
            find_video_for_id(
                selected_previous
            )
        )

        if previous_video:

            video_path = previous_video


else:

    selected_previous = None

    st.sidebar.caption(
        "No processed results yet."
    )


# ============================================================
# LOAD EVENTS FILE
# ============================================================

if "events_file" in st.session_state:

    candidate_events_file = Path(
        st.session_state[
            "events_file"
        ]
    )

    if candidate_events_file.exists():

        events_file = (
            candidate_events_file
        )


elif uploaded_file:

    events_file = find_events_file(
        uploaded_file.name
    )


# ============================================================
# LOAD EVENTS
# ============================================================

events = load_events(
    events_file
)


# ============================================================
# NO RESULTS
# ============================================================

if not events:

    st.info(
        "👈 Upload a video from the sidebar "
        "and click **Run Pipeline**, or select "
        "an existing processed video."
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

if uploaded_file and video_path:

    display_video = video_path

elif video_path and video_path.exists():

    display_video = video_path

elif events_file:

    video_id = (
        events_file.parent.name
    )

    display_video = find_video_for_id(
        video_id
    )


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
    if get_speech(event)
)

face_events = sum(
    1
    for event in events
    if get_faces(event)
)

sentiment_events = sum(
    1
    for event in events
    if get_sentiment(event)
)

topic_events = sum(
    1
    for event in events
    if get_topics(event)
)

summary_events = sum(
    1
    for event in events
    if get_summary(event)
)


col1, col2, col3, col4, col5 = st.columns(5)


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
        "👤 Faces",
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
        f"{format_time(events[x - 1].get('start_time', 0))}"
        f" → "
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


# ============================================================
# VISION
# ============================================================

with left:

    st.subheader(
        "👤 Vision / Face Detection"
    )

    # --------------------------------------------------------
    # IMPORTANT SCHEMA
    #
    # events.json:
    #
    # "vision": {
    #     "faces": [
    #         {
    #             "confidence": 0.84
    #         }
    #     ],
    #     "face_count": 1
    # }
    # --------------------------------------------------------

    faces = get_faces(
        event
    )

    face_count = get_face_count(
        event
    )

    if faces:

        st.success(
            f"✅ {face_count} face(s) detected"
        )

        for index, face in enumerate(
            faces
        ):

            if not isinstance(
                face,
                dict,
            ):

                continue

            st.markdown(
                f"### Face {index + 1}"
            )

            person_id = face.get(
                "person_id"
            )

            if not person_id:

                person_id = face.get(
                    "identity"
                )

            if person_id:

                st.write(
                    f"**Person:** {person_id}"
                )

            else:

                st.write(
                    "**Person:** Detected "
                    "(identity not assigned)"
                )

            try:

                confidence = float(
                    face.get(
                        "confidence",
                        0,
                    )
                )

            except (
                TypeError,
                ValueError,
            ):

                confidence = 0.0

            confidence = min(
                max(
                    confidence,
                    0.0,
                ),
                1.0,
            )

            st.progress(
                confidence
            )

            st.caption(
                f"Detection confidence: "
                f"{confidence * 100:.1f}%"
            )

    else:

        st.warning(
            "No face detected in this event."
        )


# ============================================================
# SENTIMENT
# ============================================================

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

        try:

            confidence = float(
                sentiment.get(
                    "confidence",
                    0,
                )
            )

        except (
            TypeError,
            ValueError,
        ):

            confidence = 0.0

        confidence = min(
            max(
                confidence,
                0.0,
            ),
            1.0,
        )

        st.metric(
            "Sentiment",
            str(
                label
            ).capitalize(),
        )

        st.progress(
            confidence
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

    if speech_text:

        st.write(
            speech_text
        )

    else:

        st.info(
            "Speech detected but transcript is empty."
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

                if not isinstance(
                    word,
                    dict,
                ):

                    continue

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


# ============================================================
# TOPICS
# ============================================================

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

                try:

                    confidence = float(
                        topic.get(
                            "confidence",
                            0,
                        )
                    )

                except (
                    TypeError,
                    ValueError,
                ):

                    confidence = 0.0

                confidence = min(
                    max(
                        confidence,
                        0.0,
                    ),
                    1.0,
                )

                st.write(
                    f"**{topic_name}**"
                )

                st.progress(
                    confidence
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


# ============================================================
# SUMMARY
# ============================================================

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

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # Actual events.json uses:
        #
        # "fusion_confidence": 0.5748
        #
        # NOT:
        #
        # "confidence"
        # ----------------------------------------------------

        try:

            confidence = float(
                fusion.get(
                    "fusion_confidence",
                    fusion.get(
                        "confidence",
                        0,
                    ),
                )
            )

        except (
            TypeError,
            ValueError,
        ):

            confidence = 0.0

        confidence = min(
            max(
                confidence,
                0.0,
            ),
            1.0,
        )

        st.metric(
            "Dominant Modality",
            str(
                dominant
            ).capitalize(),
        )

        st.progress(
            confidence
        )

        st.caption(
            f"Fusion confidence: "
            f"{confidence * 100:.1f}%"
        )

    with fusion_col2:

        modalities = get_modalities(
            event
        )

        st.write(
            "**Active Modalities**"
        )

        if modalities:

            for name, active in modalities.items():

                if active:

                    st.success(
                        f"✓ {name.capitalize()}"
                    )

                else:

                    st.write(
                        f"○ {name.capitalize()}"
                    )

        else:

            st.info(
                "No modality information available."
            )


    # --------------------------------------------------------
    # INTERPRETATION
    # --------------------------------------------------------

    interpretation = fusion.get(
        "interpretation",
        "",
    )

    if interpretation:

        st.markdown(
            "### 🧠 Fusion Interpretation"
        )

        st.info(
            interpretation
        )


else:

    st.warning(
        "Fusion result unavailable."
    )


st.divider()


# ============================================================
# RAW EVENT JSON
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