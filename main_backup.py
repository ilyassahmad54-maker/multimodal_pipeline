import argparse
import json
from pathlib import Path

import cv2
import soundfile as sf

from src.ingestion.video_reader import process_video
from pipeline import process_video_chunk
from schemas import SpeechResult, WordTimestamp


# ============================================================
# LOAD FRAME MANIFEST
# ============================================================

def load_frame_manifest(manifest_path):

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Frame manifest not found: {manifest_path}"
        )

    with open(
        manifest_path,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(
            "frame_manifest.json must contain a list."
        )

    return data


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(audio_path):

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
    )

    return audio, sample_rate


# ============================================================
# RUN WHISPER AUTOMATICALLY
# ============================================================

def run_whisper(audio_path, whisper_path):
    """
    Generate whisper.json automatically if it does not exist.
    """

    import subprocess
    import sys

    if whisper_path.exists():
        print(
            f"Whisper output already exists: {whisper_path}",
            flush=True,
        )
        return

    print()
    print("=" * 60)
    print("WHISPER TRANSCRIPTION")
    print("=" * 60)

    print(
        f"Audio : {audio_path}",
        flush=True,
    )

    print(
        f"Output: {whisper_path}",
        flush=True,
    )

    whisper_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        sys.executable,
        str(
            Path(__file__).resolve().parent
            / "whisper_worker.py"
        ),
        str(audio_path),
        str(whisper_path),
    ]

    print(
        "[WHISPER] Starting automatic transcription...",
        flush=True,
    )

    subprocess.run(
        command,
        check=True,
    )

    if not whisper_path.exists():
        raise RuntimeError(
            "Whisper finished but whisper.json "
            "was not created."
        )

    print(
        "[WHISPER] whisper.json created successfully.",
        flush=True,
    )


# ============================================================
# FIND CLOSEST FRAME
# ============================================================

def get_frame_for_timestamp(
    frames,
    timestamp,
):

    if not frames:
        return None

    return min(
        frames,
        key=lambda frame: abs(
            float(
                frame.get(
                    "timestamp_sec",
                    0.0,
                )
            ) - timestamp
        ),
    )


# ============================================================
# RESOLVE FRAME PATH
# ============================================================

def resolve_frame_path(
    output_dir,
    frame_path,
):

    if not frame_path:
        return None

    path = Path(
        str(frame_path)
    )

    if path.is_absolute():
        return path

    candidate = output_dir / path

    if candidate.exists():
        return candidate

    return path


# ============================================================
# LOAD WHISPER JSON
# ============================================================

def load_whisper_json(
    whisper_path,
):

    print(
        f"Loading Whisper JSON: {whisper_path}",
        flush=True,
    )

    if not whisper_path.exists():
        raise FileNotFoundError(
            f"Whisper JSON not found: "
            f"{whisper_path}\n"
            f"Run Whisper transcription first."
        )

    with open(
        whisper_path,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(
            "Invalid whisper.json: "
            "root must be an object."
        )

    language = data.get(
        "language",
        "unknown",
    )

    print(
        f"Whisper language: {language}",
        flush=True,
    )

    probability = data.get(
        "language_probability"
    )

    if probability is not None:
        try:
            print(
                f"Language probability: "
                f"{float(probability):.3f}",
                flush=True,
            )
        except (
            TypeError,
            ValueError,
        ):
            pass

    segments = data.get(
        "segments",
        [],
    )

    if not isinstance(
        segments,
        list,
    ):
        raise ValueError(
            "'segments' must be a list."
        )

    results = []

    total_words = 0

    for index, segment in enumerate(
        segments,
        start=1,
    ):

        if not isinstance(
            segment,
            dict,
        ):
            continue

        text = str(
            segment.get(
                "text",
                "",
            )
        ).strip()

        if not text:
            continue

        try:

            start_time = float(
                segment.get(
                    "start_time",
                    segment.get(
                        "start",
                        0.0,
                    ),
                )
            )

            end_time = float(
                segment.get(
                    "end_time",
                    segment.get(
                        "end",
                        start_time,
                    ),
                )
            )

        except (
            TypeError,
            ValueError,
        ):

            print(
                f"[WARNING] Invalid "
                f"timestamps in segment "
                f"{index}. Skipping.",
                flush=True,
            )

            continue

        if end_time <= start_time:
            continue

        # ----------------------------------------------------
        # WORDS
        # ----------------------------------------------------

        words = []

        raw_words = segment.get(
            "words",
            [],
        )

        if isinstance(
            raw_words,
            list,
        ):

            for raw_word in raw_words:

                if not isinstance(
                    raw_word,
                    dict,
                ):
                    continue

                word_text = str(
                    raw_word.get(
                        "word",
                        raw_word.get(
                            "text",
                            "",
                        ),
                    )
                ).strip()

                if not word_text:
                    continue

                try:

                    word_start = float(
                        raw_word.get(
                            "start_time",
                            raw_word.get(
                                "start",
                                start_time,
                            ),
                        )
                    )

                    word_end = float(
                        raw_word.get(
                            "end_time",
                            raw_word.get(
                                "end",
                                word_start,
                            ),
                        )
                    )

                except (
                    TypeError,
                    ValueError,
                ):

                    continue

                if word_end <= word_start:
                    continue

                words.append(
                    WordTimestamp(
                        word=word_text,
                        start_time=word_start,
                        end_time=word_end,
                    )
                )

        total_words += len(words)

        results.append(
            SpeechResult(
                text=text,
                start_time=start_time,
                end_time=end_time,
                words=words,
            )
        )

    print(
        f"Whisper segments loaded: "
        f"{len(results)}",
        flush=True,
    )

    print(
        f"Whisper word timestamps loaded: "
        f"{total_words}",
        flush=True,
    )

    return results


# ============================================================
# GET SPEECH FOR EVENT
# ============================================================

def get_speech_for_event(
    speech_segments,
    start_time,
    end_time,
):
    """
    Return only speech that overlaps the event.

    Word-level timestamps are preferred.
    This prevents the same Whisper segment from being copied
    into multiple 5-second events.
    """

    selected_words = []
    fallback_segments = []

    for segment in speech_segments:

        segment_start = float(
            getattr(
                segment,
                "start_time",
                0.0,
            )
        )

        segment_end = float(
            getattr(
                segment,
                "end_time",
                segment_start,
            )
        )

        # Segment completely before event
        if segment_end <= start_time:
            continue

        # Segment completely after event
        if segment_start >= end_time:
            continue

        fallback_segments.append(segment)

        words = getattr(
            segment,
            "words",
            [],
        ) or []

        for word in words:

            if isinstance(
                word,
                dict,
            ):

                word_text = str(
                    word.get(
                        "word",
                        word.get(
                            "text",
                            "",
                        ),
                    )
                ).strip()

                word_start = float(
                    word.get(
                        "start_time",
                        word.get(
                            "start",
                            segment_start,
                        ),
                    )
                    or segment_start
                )

                word_end = float(
                    word.get(
                        "end_time",
                        word.get(
                            "end",
                            word_start,
                        ),
                    )
                    or word_start
                )

            else:

                word_text = str(
                    getattr(
                        word,
                        "word",
                        getattr(
                            word,
                            "text",
                            "",
                        ),
                    )
                ).strip()

                word_start = float(
                    getattr(
                        word,
                        "start_time",
                        getattr(
                            word,
                            "start",
                            segment_start,
                        ),
                    )
                    or segment_start
                )

                word_end = float(
                    getattr(
                        word,
                        "end_time",
                        getattr(
                            word,
                            "end",
                            word_start,
                        ),
                    )
                    or word_start
                )

            if not word_text:
                continue

            if word_end <= word_start:
                continue

            # ------------------------------------------------
            # KEEP ONLY WORDS OVERLAPPING EVENT
            # ------------------------------------------------

            if (
                word_end > start_time
                and word_start < end_time
            ):

                selected_words.append(
                    {
                        "word": word_text,
                        "start": max(
                            word_start,
                            start_time,
                        ),
                        "end": min(
                            word_end,
                            end_time,
                        ),
                    }
                )

    # ========================================================
    # WORD-LEVEL RESULT
    # ========================================================

    if selected_words:

        unique_words = []
        seen = set()

        for word in selected_words:

            key = (
                word["word"],
                round(
                    word["start"],
                    3,
                ),
                round(
                    word["end"],
                    3,
                ),
            )

            if key not in seen:

                seen.add(key)

                unique_words.append(
                    word
                )

        # Sort chronologically
        unique_words.sort(
            key=lambda x: x["start"]
        )

        combined_text = " ".join(
            word["word"]
            for word in unique_words
        ).strip()

        speech_start = min(
            word["start"]
            for word in unique_words
        )

        speech_end = max(
            word["end"]
            for word in unique_words
        )

        return SpeechResult(
            text=combined_text,
            start_time=speech_start,
            end_time=speech_end,
            words=[
                {
                    "word": word["word"],
                    "start_time": word["start"],
                    "end_time": word["end"],
                }
                for word in unique_words
            ],
        )

    # ========================================================
    # FALLBACK TO SEGMENT TEXT
    # ========================================================

    if fallback_segments:

        texts = []

        for segment in fallback_segments:

            text = str(
                getattr(
                    segment,
                    "text",
                    "",
                )
            ).strip()

            if text:
                texts.append(text)

        combined_text = " ".join(
            texts
        ).strip()

        if combined_text:

            first_segment = fallback_segments[0]
            last_segment = fallback_segments[-1]

            first_start = float(
                getattr(
                    first_segment,
                    "start_time",
                    start_time,
                )
            )

            last_end = float(
                getattr(
                    last_segment,
                    "end_time",
                    end_time,
                )
            )

            speech_start = max(
                start_time,
                min(
                    first_start,
                    end_time,
                ),
            )

            speech_end = min(
                end_time,
                max(
                    last_end,
                    start_time,
                ),
            )

            return SpeechResult(
                text=combined_text,
                start_time=speech_start,
                end_time=speech_end,
                words=[],
            )

    return None


# ============================================================
# SERIALIZE EVENT
# ============================================================

def serialize_event(event):

    serialized = {}

    # --------------------------------------------------------
    # BASIC EVENT INFORMATION
    # --------------------------------------------------------

    serialized["event_id"] = getattr(
        event,
        "event_id",
        None,
    )

    serialized["video_id"] = getattr(
        event,
        "video_id",
        None,
    )

    serialized["start_time"] = getattr(
        event,
        "start_time",
        None,
    )

    serialized["end_time"] = getattr(
        event,
        "end_time",
        None,
    )

    # --------------------------------------------------------
    # VISION
    # --------------------------------------------------------

    faces = getattr(
        event,
        "faces",
        [],
    ) or []

    serialized["vision"] = {
        "faces": [
            serialize_face(face)
            for face in faces
        ],
        "face_count": len(faces),
    }

    # --------------------------------------------------------
    # SPEECH
    # --------------------------------------------------------

    speech = getattr(
        event,
        "speech",
        None,
    )

    if speech is not None:

        serialized["speech"] = {
            "text": getattr(
                speech,
                "text",
                "",
            ),
            "start_time": getattr(
                speech,
                "start_time",
                None,
            ),
            "end_time": getattr(
                speech,
                "end_time",
                None,
            ),
            "words": [
                serialize_word(word)
                for word in (
                    getattr(
                        speech,
                        "words",
                        [],
                    )
                    or []
                )
            ],
        }

    else:

        serialized["speech"] = None

    # --------------------------------------------------------
    # SENTIMENT
    # --------------------------------------------------------

    sentiment = getattr(
        event,
        "sentiment",
        None,
    )

    if sentiment is not None:

        serialized["sentiment"] = {
            "label": getattr(
                sentiment,
                "label",
                None,
            ),
            "confidence": getattr(
                sentiment,
                "confidence",
                None,
            ),
        }

    else:

        serialized["sentiment"] = None

    # --------------------------------------------------------
    # TOPICS
    # --------------------------------------------------------

    topics = getattr(
        event,
        "topics",
        [],
    ) or []

    serialized["topics"] = [
        serialize_topic(topic)
        for topic in topics
    ]

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = getattr(
        event,
        "summary",
        None,
    )

    if summary is not None:

        serialized["summary"] = {
            "text": getattr(
                summary,
                "text",
                "",
            ),
        }

    else:

        serialized["summary"] = None

    # --------------------------------------------------------
    # MODALITY STATUS
    # --------------------------------------------------------

    modalities = getattr(
        event,
        "modalities",
        None,
    )

    if modalities is not None:

        serialized["modalities"] = {
            "vision": getattr(
                modalities,
                "vision",
                False,
            ),
            "speech": getattr(
                modalities,
                "speech",
                False,
            ),
            "sentiment": getattr(
                modalities,
                "sentiment",
                False,
            ),
            "topics": getattr(
                modalities,
                "topics",
                False,
            ),
            "summary": getattr(
                modalities,
                "summary",
                False,
            ),
        }

    else:

        serialized["modalities"] = None

    # --------------------------------------------------------
    # FUSION
    # --------------------------------------------------------

    fusion = getattr(
        event,
        "fusion",
        None,
    )

    if fusion is not None:

        serialized["fusion"] = {
            "fusion_confidence": getattr(
                fusion,
                "fusion_confidence",
                None,
            ),
            "dominant_modality": getattr(
                fusion,
                "dominant_modality",
                None,
            ),
            "interpretation": getattr(
                fusion,
                "interpretation",
                None,
            ),
        }

    else:

        serialized["fusion"] = None

    return serialized


# ============================================================
# SERIALIZE FACE
# ============================================================

def serialize_face(face):

    if isinstance(
        face,
        dict,
    ):
        return face

    result = {}

    for attribute in [
        "name",
        "identity",
        "confidence",
        "bbox",
        "x1",
        "y1",
        "x2",
        "y2",
    ]:

        if hasattr(
            face,
            attribute,
        ):

            value = getattr(
                face,
                attribute,
            )

            if value is not None:

                result[attribute] = value

    return result


# ============================================================
# SERIALIZE WORD
# ============================================================

def serialize_word(word):

    if isinstance(
        word,
        dict,
    ):
        return {
            "word": word.get(
                "word",
                word.get(
                    "text",
                    "",
                ),
            ),
            "start_time": word.get(
                "start_time",
                word.get(
                    "start",
                    None,
                ),
            ),
            "end_time": word.get(
                "end_time",
                word.get(
                    "end",
                    None,
                ),
            ),
        }

    return {
        "word": getattr(
            word,
            "word",
            getattr(
                word,
                "text",
                "",
            ),
        ),
        "start_time": getattr(
            word,
            "start_time",
            getattr(
                word,
                "start",
                None,
            ),
        ),
        "end_time": getattr(
            word,
            "end_time",
            getattr(
                word,
                "end",
                None,
            ),
        ),
    }


# ============================================================
# SERIALIZE TOPIC
# ============================================================

def serialize_topic(topic):

    if isinstance(
        topic,
        dict,
    ):
        return topic

    return {
        "topic": getattr(
            topic,
            "topic",
            None,
        ),
        "confidence": getattr(
            topic,
            "confidence",
            None,
        ),
    }


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Multimodal Video Intelligence Pipeline"
        )
    )

    parser.add_argument(
        "video",
        type=str,
        help="Path to input video",
    )

    args = parser.parse_args()

    video_path = Path(
        args.video
    ).resolve()

    if not video_path.exists():

        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    video_id = video_path.stem

    print()
    print("=" * 70)
    print("MULTIMODAL VIDEO INTELLIGENCE PIPELINE")
    print("=" * 70)

    print(
        f"Video: {video_path}",
        flush=True,
    )

    print(
        f"Video ID: {video_id}",
        flush=True,
    )

    # ========================================================
    # PHASE 1 — VIDEO INGESTION
    # ========================================================

    print()
    print("=" * 70)
    print("PHASE 1: VIDEO INGESTION")
    print("=" * 70)

    output_dir = process_video(
        str(video_path)
    )

    output_dir = Path(
        output_dir
    )

    print(
        f"Ingestion output: {output_dir}",
        flush=True,
    )

    # ========================================================
    # LOAD FRAME MANIFEST
    # ========================================================

    frame_manifest_path = (
        output_dir
        / "frame_manifest.json"
    )

    frames = load_frame_manifest(
        frame_manifest_path
    )

    print(
        f"Frames available: {len(frames)}",
        flush=True,
    )

    # ========================================================
    # AUDIO
    # ========================================================

    audio_path = (
        output_dir
        / "audio.wav"
    )

    if audio_path.exists():

        print(
            f"Audio found: {audio_path}",
            flush=True,
        )

        try:

            audio, sample_rate = load_audio(
                audio_path
            )

            print(
                f"Audio sample rate: "
                f"{sample_rate}",
                flush=True,
            )

            print(
                f"Audio samples: "
                f"{len(audio)}",
                flush=True,
            )

        except Exception as exc:

            print(
                f"[WARNING] Audio loading failed: "
                f"{exc}",
                flush=True,
            )

    else:

        print(
            "[WARNING] audio.wav not found.",
            flush=True,
        )

    # ========================================================
    # WHISPER
    # ========================================================

    whisper_path = (
        output_dir
        / "whisper.json"
    )

    run_whisper(
        audio_path,
        whisper_path,
    )

    speech_segments = load_whisper_json(
        whisper_path
    )

    # ========================================================
    # VIDEO METADATA
    # ========================================================

    metadata_path = (
        output_dir
        / "metadata.json"
    )

    duration = None

    if metadata_path.exists():

        with open(
            metadata_path,
            "r",
            encoding="utf-8",
        ) as f:

            metadata = json.load(f)

        duration = metadata.get(
            "duration_sec"
        )

    if duration is None:

        cap = cv2.VideoCapture(
            str(video_path)
        )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        frame_count = cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        cap.release()

        if fps and fps > 0:

            duration = (
                frame_count / fps
            )

    if duration is None:

        raise RuntimeError(
            "Unable to determine video duration."
        )

    print(
        f"Video duration: "
        f"{duration:.3f}s",
        flush=True,
    )

    # ========================================================
    # PHASE 2 — MULTIMODAL PROCESSING
    # ========================================================

    print()
    print("=" * 70)
    print("PHASE 2: MULTIMODAL PROCESSING")
    print("=" * 70)

    event_duration = 5.0

    events = []

    event_index = 0

    current_time = 0.0

    while current_time < duration:

        start_time = current_time

        end_time = min(
            current_time
            + event_duration,
            duration,
        )

        # ----------------------------------------------------
        # FIND FRAME
        # ----------------------------------------------------

        frame_info = (
            get_frame_for_timestamp(
                frames,
                start_time,
            )
        )

        frame = None

        frame_path = None

        if frame_info is not None:

            frame_path = (
                frame_info.get(
                    "path"
                )
            )

            resolved_path = (
                resolve_frame_path(
                    output_dir,
                    frame_path,
                )
            )

            if (
                resolved_path is not None
                and resolved_path.exists()
            ):

                frame = cv2.imread(
                    str(resolved_path)
                )

        # ----------------------------------------------------
        # GET SPEECH
        # ----------------------------------------------------

        speech = get_speech_for_event(
            speech_segments,
            start_time,
            end_time,
        )

        # ----------------------------------------------------
        # PROCESS EVENT
        # ----------------------------------------------------

        event = process_video_chunk(
            video_id=video_id,
            frame=frame,
            speech=speech,
            start_time=start_time,
            end_time=end_time,
            frame_key=frame_path,
        )

        events.append(event)

        print(
            f"[EVENT {event_index + 1}] "
            f"{start_time:.1f}s - "
            f"{end_time:.1f}s processed.",
            flush=True,
        )

        event_index += 1

        current_time = end_time

    # ========================================================
    # SERIALIZE EVENTS
    # ========================================================

    serialized_events = [
        serialize_event(event)
        for event in events
    ]

    events_path = (
        output_dir
        / "events.json"
    )

    with open(
        events_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            serialized_events,
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print()
    print("=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)

    print(
        f"Video ID: {video_id}",
        flush=True,
    )

    print(
        f"Duration: {duration:.3f}s",
        flush=True,
    )

    print(
        f"Events generated: {len(events)}",
        flush=True,
    )

    print(
        f"Events output: {events_path}",
        flush=True,
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

