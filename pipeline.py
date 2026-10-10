from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from schemas import (
    MultimodalEvent,
    SpeechResult,
    FusionResult,
)

from modules.face import detect_faces
from modules.sentiment import analyze_sentiment
from modules.topics import identify_topics
from modules.summary import summarize_text

from modules.speech import (
    load_whisper_json,
    get_speech_for_interval,
    validate_word_alignment,
)

try:
    from synchronizer import synchronize_event
except Exception:
    synchronize_event = None


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_SAMPLE_FPS = 1.0
EVENT_DURATION = 5.0

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(PROJECT_ROOT / "data"))).resolve()
RAW_ROOT = DATA_ROOT / "raw"
PROCESSED_ROOT = DATA_ROOT / "processed"


# ============================================================
# PRINT HELPERS
# ============================================================

def separator(char: str = "=", length: int = 70) -> None:
    print(char * length)


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ============================================================
# VIDEO INFORMATION
# ============================================================

def get_video_info(
    video_path: Path,
) -> Dict[str, float]:

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    fps = safe_float(
        cap.get(cv2.CAP_PROP_FPS),
        30.0,
    )

    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0:
        fps = 30.0

    duration = (
        frame_count / fps
        if frame_count > 0
        else 0.0
    )

    cap.release()

    return {
        "fps": fps,
        "frame_count": frame_count,
        "duration": duration,
    }


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

def ensure_processed_directory(
    video_id: str,
) -> Path:

    output_dir = PROCESSED_ROOT / video_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return output_dir


# ============================================================
# AUDIO EXTRACTION
# ============================================================

def extract_audio(
    video_path: Path,
    output_dir: Path,
) -> Optional[Path]:

    audio_path = output_dir / "audio.wav"

    if (
        audio_path.exists()
        and audio_path.stat().st_size > 0
    ):
        print(
            f"[AUDIO] Reusing existing audio: "
            f"{audio_path}"
        )
        return audio_path

    print(
        "[AUDIO] Extracting audio with FFmpeg..."
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(audio_path),
    ]

    try:

        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

    except Exception as exc:

        print(
            f"[WARNING] Audio extraction failed: {exc}"
        )

        return None

    if (
        not audio_path.exists()
        or audio_path.stat().st_size == 0
    ):

        print(
            "[WARNING] FFmpeg did not create "
            "a valid audio file."
        )

        return None

    print(
        f"[AUDIO] Created: {audio_path}"
    )

    return audio_path


# ============================================================
# FRAME SAMPLING
# ============================================================

def sample_frames(
    video_path: Path,
    output_dir: Path,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
) -> List[Dict[str, Any]]:

    frames_dir = output_dir / "frames"

    frames_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        output_dir / "frame_manifest.json"
    )

    # --------------------------------------------------------
    # Reuse existing manifest
    # --------------------------------------------------------

    if manifest_path.exists():

        try:

            with open(
                manifest_path,
                "r",
                encoding="utf-8",
            ) as f:

                manifest = json.load(f)

            if (
                isinstance(manifest, list)
                and manifest
            ):

                valid = all(
                    isinstance(item, dict)
                    and Path(
                        item.get("path", "")
                    ).exists()
                    for item in manifest
                )

                if valid:

                    print(
                        f"[FRAMES] Reusing "
                        f"{len(manifest)} sampled frames."
                    )

                    return manifest

        except Exception:
            pass

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    fps = safe_float(
        cap.get(cv2.CAP_PROP_FPS),
        30.0,
    )

    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0:
        fps = 30.0

    duration = (
        frame_count / fps
        if frame_count > 0
        else 0.0
    )

    sample_fps = max(
        0.1,
        float(sample_fps),
    )

    interval = 1.0 / sample_fps

    manifest: List[Dict[str, Any]] = []

    current_time = 0.0
    frame_index = 0

    while current_time < duration:

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            current_time * 1000.0,
        )

        ok, frame = cap.read()

        if not ok:
            break

        filename = (
            f"frame_{frame_index:06d}.jpg"
        )

        frame_path = frames_dir / filename

        success = cv2.imwrite(
            str(frame_path),
            frame,
        )

        if not success:

            print(
                f"[WARNING] Could not save "
                f"{frame_path}"
            )

            current_time += interval
            frame_index += 1
            continue

        manifest.append(
            {
                "frame_index": frame_index,
                "timestamp": float(current_time),
                "path": str(frame_path),
            }
        )

        frame_index += 1
        current_time += interval

    cap.release()

    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            manifest,
            f,
            indent=2,
        )

    print(
        f"[FRAMES] Sampled "
        f"{len(manifest)} frames."
    )

    return manifest


# ============================================================
# WHISPER
# ============================================================

def try_generate_whisper(
    audio_path: Optional[Path],
    output_dir: Path,
) -> Optional[Path]:

    if audio_path is None:
        return None

    whisper_path = (
        output_dir / "whisper.json"
    )

    # --------------------------------------------------------
    # Reuse existing Whisper output
    # --------------------------------------------------------

    if (
        whisper_path.exists()
        and whisper_path.stat().st_size > 0
    ):

        print(
            f"[WHISPER] Reusing existing output: "
            f"{whisper_path}"
        )

        return whisper_path

    print(
        "[SPEECH] whisper.json not found."
    )

    # --------------------------------------------------------
    # Automatically run whisper_worker.py
    # --------------------------------------------------------

    worker_path = (
        PROJECT_ROOT / "whisper_worker.py"
    )

    if not worker_path.exists():

        print(
            "[SPEECH] whisper_worker.py not found."
        )

        return None

    print(
        "[SPEECH] Starting Whisper worker..."
    )

    command = [
        sys.executable,
        str(worker_path),
        str(audio_path),
        str(whisper_path),
    ]

    try:

        result = subprocess.run(
            command,
            check=True,
        )

        if result.returncode != 0:
            return None

    except subprocess.CalledProcessError as exc:

        print(
            f"[WARNING] Whisper worker failed: "
            f"{exc}"
        )

        return None

    except Exception as exc:

        print(
            f"[WARNING] Could not start Whisper: "
            f"{exc}"
        )

        return None

    if (
        whisper_path.exists()
        and whisper_path.stat().st_size > 0
    ):

        print(
            f"[WHISPER] Created: {whisper_path}"
        )

        return whisper_path

    print(
        "[WARNING] Whisper did not create output."
    )

    return None


# ============================================================
# SPEECH ALIGNMENT
# ============================================================

def speech_for_event(
    speech_segments: List[SpeechResult],
    start_time: float,
    end_time: float,
) -> Optional[SpeechResult]:

    if not speech_segments:
        return None

    try:

        return get_speech_for_interval(
            speech_segments,
            start_time,
            end_time,
        )

    except Exception as exc:

        print(
            f"[WARNING] Speech alignment failed: "
            f"{exc}"
        )

        return None


# ============================================================
# FACE SERIALIZATION
# ============================================================

def serialize_face(
    face: Any,
) -> Dict[str, Any]:

    if isinstance(face, dict):
        return dict(face)

    result: Dict[str, Any] = {}

    attributes = [
        "person_id",
        "name",
        "identity",
        "confidence",
        "bbox",
        "x1",
        "y1",
        "x2",
        "y2",
    ]

    for attribute in attributes:

        if hasattr(face, attribute):

            value = getattr(
                face,
                attribute,
            )

            if value is not None:
                result[attribute] = value

    return result


# ============================================================
# TOPIC SERIALIZATION
# ============================================================

def serialize_topic(
    topic: Any,
) -> Dict[str, Any]:

    if isinstance(topic, dict):
        return dict(topic)

    result: Dict[str, Any] = {}

    for attribute in [
        "topic",
        "confidence",
    ]:

        if hasattr(topic, attribute):

            value = getattr(
                topic,
                attribute,
            )

            if value is not None:
                result[attribute] = value

    return result


# ============================================================
# SENTIMENT SERIALIZATION
# ============================================================

def serialize_sentiment(
    sentiment: Any,
) -> Optional[Dict[str, Any]]:

    if sentiment is None:
        return None

    if isinstance(sentiment, dict):
        return dict(sentiment)

    return {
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


# ============================================================
# SUMMARY SERIALIZATION
# ============================================================

def serialize_summary(
    summary: Any,
) -> Optional[Dict[str, Any]]:

    if summary is None:
        return None

    if isinstance(summary, dict):
        return dict(summary)

    return {
        "text": getattr(
            summary,
            "text",
            "",
        )
    }


# ============================================================
# SPEECH SERIALIZATION
# ============================================================

def serialize_speech(
    speech: Optional[SpeechResult],
) -> Optional[Dict[str, Any]]:

    if speech is None:
        return None

    return {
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

        "language": getattr(
            speech,
            "language",
            None,
        ),

        "language_probability": getattr(
            speech,
            "language_probability",
            None,
        ),

        "words": [
            {
                "word": getattr(
                    word,
                    "word",
                    "",
                ),

                "start_time": getattr(
                    word,
                    "start_time",
                    None,
                ),

                "end_time": getattr(
                    word,
                    "end_time",
                    None,
                ),
            }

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


# ============================================================
# FALLBACK FUSION
# ============================================================

def fallback_fusion(
    faces,
    speech,
    sentiment,
    topics,
    summary,
) -> FusionResult:

    vision_available = bool(faces)

    speech_available = (
        speech is not None
        and bool(
            getattr(
                speech,
                "text",
                "",
            ).strip()
        )
    )

    sentiment_available = (
        sentiment is not None
    )

    topics_available = bool(topics)

    summary_available = (
        summary is not None
    )

    active = []

    if vision_available:
        active.append("vision")

    if speech_available:
        active.append("speech")

    if sentiment_available:
        active.append("sentiment")

    if topics_available:
        active.append("topics")

    if summary_available:
        active.append("summary")

    if not active:

        return FusionResult(
            fusion_confidence=0.0,
            dominant_modality="none",
            interpretation=(
                "No multimodal evidence available."
            ),
        )

    score = 0.0

    if vision_available:
        score += 0.10

    if speech_available:
        score += 0.20

    if sentiment_available:

        confidence = safe_float(
            getattr(
                sentiment,
                "confidence",
                0.0,
            )
        )

        score += 0.25 * confidence

    if topics_available:

        topic_confidences = [
            safe_float(
                getattr(
                    topic,
                    "confidence",
                    0.0,
                )
            )

            for topic in topics
        ]

        if topic_confidences:

            score += (
                0.25
                * max(topic_confidences)
            )

    if summary_available:
        score += 0.10

    if (
        speech_available
        and sentiment_available
    ):
        score += 0.05

    if (
        speech_available
        and topics_available
    ):
        score += 0.05

    score = min(
        1.0,
        round(score, 4),
    )

    candidates: Dict[str, float] = {}

    if vision_available:
        candidates["vision"] = 0.10

    if speech_available:
        candidates["speech"] = 0.20

    if sentiment_available:

        candidates["sentiment"] = (
            0.25
            * safe_float(
                getattr(
                    sentiment,
                    "confidence",
                    0.0,
                )
            )
        )

    if topics_available:

        candidates["topics"] = (
            0.25
            * max(
                [
                    safe_float(
                        getattr(
                            topic,
                            "confidence",
                            0.0,
                        )
                    )

                    for topic in topics
                ],
                default=0.0,
            )
        )

    if summary_available:
        candidates["summary"] = 0.10

    dominant = max(
        candidates,
        key=candidates.get,
    )

    parts: List[str] = []

    if faces:

        parts.append(
            f"{len(faces)} face(s) present."
        )

    if speech_available:

        text = getattr(
            speech,
            "text",
            "",
        )

        parts.append(
            f'Speech: "{text}"'
        )

    if sentiment_available:

        label = getattr(
            sentiment,
            "label",
            "unknown",
        )

        confidence = safe_float(
            getattr(
                sentiment,
                "confidence",
                0.0,
            )
        )

        parts.append(
            f"Sentiment: {label} "
            f"({confidence:.2f} model confidence)."
        )

    if topics_available:

        topic_names = [
            str(
                getattr(
                    topic,
                    "topic",
                    "",
                )
            )

            for topic in topics
        ]

        topic_names = [
            name
            for name in topic_names
            if name
        ]

        if topic_names:

            parts.append(
                "Topics: "
                + ", ".join(topic_names)
                + "."
            )

    if summary_available:

        summary_text = getattr(
            summary,
            "text",
            "",
        )

        if summary_text:

            parts.append(
                f"Summary: {summary_text}"
            )

    return FusionResult(
        fusion_confidence=score,
        dominant_modality=dominant,
        interpretation=" ".join(parts),
    )


# ============================================================
# FUSION
# ============================================================

def run_fusion(
    event: MultimodalEvent,
) -> FusionResult:

    if synchronize_event is not None:

        try:

            result = synchronize_event(
                event.event_id,
                event.video_id,
                event.start_time,
                event.end_time,
                event.faces,
                event.speech,
                event.sentiment,
                event.topics,
                event.summary,
            )

            if isinstance(
                result,
                MultimodalEvent,
            ):

                if result.fusion is not None:

                    event.fusion = (
                        result.fusion
                    )

                    return result.fusion

            if isinstance(
                result,
                FusionResult,
            ):

                event.fusion = result

                return result

            if isinstance(
                result,
                dict,
            ):

                fusion = FusionResult(
                    fusion_confidence=safe_float(
                        result.get(
                            "fusion_confidence",
                            0.0,
                        )
                    ),

                    dominant_modality=str(
                        result.get(
                            "dominant_modality",
                            "none",
                        )
                    ),

                    interpretation=str(
                        result.get(
                            "interpretation",
                            "",
                        )
                    ),
                )

                event.fusion = fusion

                return fusion

        except Exception as exc:

            print(
                "[WARNING] synchronizer failed; "
                f"using fallback fusion: {exc}"
            )

    fusion = fallback_fusion(
        event.faces,
        event.speech,
        event.sentiment,
        event.topics,
        event.summary,
    )

    event.fusion = fusion

    return fusion


# ============================================================
# EVENT SERIALIZATION
# ============================================================

def serialize_event(
    event: MultimodalEvent,
) -> Dict[str, Any]:

    faces = (
        getattr(
            event,
            "faces",
            [],
        )
        or []
    )

    speech = getattr(
        event,
        "speech",
        None,
    )

    sentiment = getattr(
        event,
        "sentiment",
        None,
    )

    topics = (
        getattr(
            event,
            "topics",
            [],
        )
        or []
    )

    summary = getattr(
        event,
        "summary",
        None,
    )

    modalities = getattr(
        event,
        "modalities",
        None,
    )

    fusion = getattr(
        event,
        "fusion",
        None,
    )

    serialized: Dict[str, Any] = {

        "event_id": getattr(
            event,
            "event_id",
            None,
        ),

        "video_id": getattr(
            event,
            "video_id",
            None,
        ),

        "timestamp": getattr(
            event,
            "timestamp",
            None,
        ),

        "start_time": getattr(
            event,
            "start_time",
            None,
        ),

        "end_time": getattr(
            event,
            "end_time",
            None,
        ),

        "vision": {
            "faces": [
                serialize_face(face)
                for face in faces
            ],
            "face_count": len(faces),
        },

        "speech": serialize_speech(
            speech
        ),

        "sentiment": serialize_sentiment(
            sentiment
        ),

        "topics": [
            serialize_topic(topic)
            for topic in topics
        ],

        "summary": serialize_summary(
            summary
        ),

        "modalities": None,

        "fusion": None,
    }

    # --------------------------------------------------------
    # Modalities
    # --------------------------------------------------------

    if modalities is not None:

        serialized["modalities"] = {

            "vision": bool(
                getattr(
                    modalities,
                    "vision",
                    False,
                )
            ),

            "speech": bool(
                getattr(
                    modalities,
                    "speech",
                    False,
                )
            ),

            "sentiment": bool(
                getattr(
                    modalities,
                    "sentiment",
                    False,
                )
            ),

            "topics": bool(
                getattr(
                    modalities,
                    "topics",
                    False,
                )
            ),

            "summary": bool(
                getattr(
                    modalities,
                    "summary",
                    False,
                )
            ),
        }

    # --------------------------------------------------------
    # Fusion
    # --------------------------------------------------------

    if fusion is not None:

        if isinstance(
            fusion,
            dict,
        ):

            serialized["fusion"] = dict(
                fusion
            )

        else:

            serialized["fusion"] = {

                "fusion_confidence": getattr(
                    fusion,
                    "fusion_confidence",
                    0.0,
                ),

                "dominant_modality": getattr(
                    fusion,
                    "dominant_modality",
                    "none",
                ),

                "interpretation": getattr(
                    fusion,
                    "interpretation",
                    "",
                ),
            }

    return serialized


# ============================================================
# EVENT PROCESSING
# ============================================================

def process_event(
    event_id: int,
    video_id: str,
    frame,
    start_time: float,
    end_time: float,
    speech_segments: List[SpeechResult],
    cache_key: Optional[str] = None,
) -> MultimodalEvent:

    print()
    print(
        f"[PROCESS] "
        f"{start_time:.1f}s - {end_time:.1f}s"
    )

    # ========================================================
    # VISION
    # ========================================================

    print("[FACE] Starting...")

    face_start = time.time()

    faces = []

    if frame is None:

        print(
            "[FACE] No frame available."
        )

    else:

        try:

            faces = detect_faces(
                frame,
                cache_key=cache_key,
            )

        except TypeError:

            try:

                faces = detect_faces(
                    frame
                )

            except Exception as exc:

                print(
                    f"[WARNING] Face detection failed: "
                    f"{exc}"
                )

                faces = []

        except Exception as exc:

            print(
                f"[WARNING] Face detection failed: "
                f"{exc}"
            )

            faces = []

    faces = faces or []

    print(
        f"[FACE] Detected {len(faces)} face(s) "
        f"in {time.time() - face_start:.2f}s"
    )

    # ========================================================
    # SPEECH
    # ========================================================

    speech = speech_for_event(
        speech_segments,
        start_time,
        end_time,
    )

    if speech is not None:

        print(
            f"[SPEECH] {speech.text}"
        )

        language = getattr(
            speech,
            "language",
            None,
        )

        language_probability = getattr(
            speech,
            "language_probability",
            None,
        )

        if language:

            print(
                f"[SPEECH] Language: "
                f"{language}"
            )

        if language_probability is not None:

            print(
                f"[SPEECH] Language confidence: "
                f"{safe_float(language_probability):.3f}"
            )

    else:

        print(
            "[SPEECH] No speech in this event."
        )

    # ========================================================
    # SENTIMENT
    # ========================================================

    print(
        "[SENTIMENT] Starting..."
    )

    sentiment = None

    if speech is not None:

        try:

            sentiment = analyze_sentiment(
                speech.text
            )

            if sentiment is not None:

                print(
                    "[SENTIMENT] "
                    f"{sentiment.label} "
                    f"confidence="
                    f"{safe_float(sentiment.confidence):.3f}"
                )

        except Exception as exc:

            print(
                f"[WARNING] Sentiment failed: "
                f"{exc}"
            )

    else:

        print(
            "[SENTIMENT] No speech available."
        )

    # ========================================================
    # TOPICS
    # ========================================================

    print(
        "[TOPICS] Starting..."
    )

    topics = []

    if speech is not None:

        try:

            topics = (
                identify_topics(
                    speech.text
                )
                or []
            )

            if topics:

                print(
                    "[TOPICS] "
                    + ", ".join(
                        f"{getattr(t, 'topic', 'unknown')}"
                        f"({safe_float(getattr(t, 'confidence', 0.0)):.3f})"
                        for t in topics
                    )
                )

            else:

                print(
                    "[TOPICS] NONE"
                )

        except Exception as exc:

            print(
                f"[WARNING] Topic detection failed: "
                f"{exc}"
            )

    else:

        print(
            "[TOPICS] No speech available."
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    print(
        "[SUMMARY] Starting..."
    )

    summary = None

    try:
        speech_text = speech.text if speech is not None else ""
        summary = summarize_text(
            speech_text,
            topics=topics,
            sentiment=sentiment,
            faces=faces,
        )

        if summary is not None and summary.text:
            print(
                f"[SUMMARY] {summary.text}"
            )
        else:
            summary = None
            print(
                "[SUMMARY] No speech or visual summary available."
            )

    except Exception as exc:
        print(
            f"[WARNING] Summary failed: {exc}"
        )
        summary = None

    # ========================================================
    # EVENT
    # ========================================================

    event = MultimodalEvent(

        event_id=event_id,

        video_id=video_id,

        timestamp=start_time,

        start_time=start_time,

        end_time=end_time,

        faces=faces,

        speech=speech,

        sentiment=sentiment,

        topics=topics,

        summary=summary,
    )

    # ========================================================
    # MODALITY STATUS
    # ========================================================

    event.modalities.vision = (
        len(faces) > 0
    )

    event.modalities.speech = (
        speech is not None
        and bool(
            getattr(
                speech,
                "text",
                "",
            ).strip()
        )
    )

    event.modalities.sentiment = (
        sentiment is not None
    )

    event.modalities.topics = (
        len(topics) > 0
    )

    event.modalities.summary = (
        summary is not None
    )

    # ========================================================
    # FUSION
    # ========================================================

    print(
        "[FUSION] Combining modalities..."
    )

    fusion = run_fusion(
        event
    )

    if fusion is not None:

        print(
            "[FUSION] "
            f"confidence="
            f"{safe_float(fusion.fusion_confidence):.3f} "
            f"dominant="
            f"{fusion.dominant_modality}"
        )

        if fusion.interpretation:

            print(
                "[FUSION] "
                f"{fusion.interpretation}"
            )

    print(
        "[FUSION] Modalities: "
        f"vision={event.modalities.vision}, "
        f"speech={event.modalities.speech}, "
        f"sentiment={event.modalities.sentiment}, "
        f"topics={event.modalities.topics}, "
        f"summary={event.modalities.summary}"
    )

    print(
        f"[DONE] Event "
        f"{start_time:.1f}s - {end_time:.1f}s"
    )

    return event


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_pipeline(
    video_path: Path,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
):

    video_path = video_path.resolve()

    if not video_path.exists():

        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    video_id = video_path.stem

    output_dir = (
        ensure_processed_directory(
            video_id
        )
    )

    # ========================================================
    # HEADER
    # ========================================================

    print()

    separator()

    print(
        "MULTIMODAL VIDEO INTELLIGENCE PIPELINE"
    )

    separator()

    print(
        f"Video: {video_path}"
    )

    print(
        f"Video ID: {video_id}"
    )

    print()

    # ========================================================
    # PHASE 1
    # ========================================================

    separator()

    print(
        "PHASE 1: VIDEO INGESTION"
    )

    separator()

    info = get_video_info(
        video_path
    )

    duration = info["duration"]
    fps = info["fps"]

    print(
        f"Original FPS: {fps:.3f}"
    )

    print(
        f"Frame count: {int(info['frame_count'])}"
    )

    frames = sample_frames(
        video_path,
        output_dir,
        sample_fps=sample_fps,
    )

    audio_path = extract_audio(
        video_path,
        output_dir,
    )

    # ========================================================
    # WHISPER
    # ========================================================

    whisper_path = try_generate_whisper(
        audio_path,
        output_dir,
    )

    speech_segments: List[
        SpeechResult
    ] = []

    if whisper_path is not None:

        try:

            speech_segments = (
                load_whisper_json(
                    str(whisper_path)
                )
            )

            print(
                f"[WHISPER] Loaded "
                f"{len(speech_segments)} "
                f"speech segments."
            )

            if speech_segments:

                valid = (
                    validate_word_alignment(
                        speech_segments
                    )
                )

                if not valid:

                    print(
                        "[WARNING] Word alignment "
                        "validation failed."
                    )

        except Exception as exc:

            print(
                f"[WARNING] Whisper JSON could "
                f"not be loaded: {exc}"
            )

            speech_segments = []

    else:

        print(
            "[WHISPER] Output unavailable."
        )

    # --------------------------------------------------------
    # Whisper statistics
    # --------------------------------------------------------

    if speech_segments:

        total_words = sum(
            len(segment.words)
            for segment in speech_segments
        )

        print(
            f"Whisper segments: "
            f"{len(speech_segments)}"
        )

        print(
            f"Whisper word timestamps: "
            f"{total_words}"
        )

        languages = [
            getattr(
                segment,
                "language",
                None,
            )

            for segment in speech_segments
            if getattr(
                segment,
                "language",
                None,
            )
        ]

        if languages:

            print(
                f"Whisper language: "
                f"{languages[0]}"
            )

    else:

        print(
            "Whisper output: NOT AVAILABLE"
        )

    # --------------------------------------------------------
    # Phase 1 summary
    # --------------------------------------------------------

    print(
        f"Ingestion output: {output_dir}"
    )

    print(
        f"Frames available: {len(frames)}"
    )

    print(
        f"Audio found: "
        f"{'YES' if audio_path else 'NO'}"
    )

    print(
        f"Video duration: {duration:.3f}s"
    )

    # ========================================================
    # PHASE 2
    # ========================================================

    print()

    separator()

    print(
        "PHASE 2: MULTIMODAL PROCESSING"
    )

    separator()

    events: List[
        MultimodalEvent
    ] = []

    event_id = 0
    start_time = 0.0

    while start_time < duration:

        end_time = min(
            start_time + EVENT_DURATION,
            duration,
        )

        # ----------------------------------------------------
        # Find nearest sampled frame
        # ----------------------------------------------------

        selected_frame = None
        selected_timestamp = None

        if frames:

            nearest = min(
                frames,
                key=lambda item:
                abs(
                    safe_float(
                        item.get(
                            "timestamp",
                            0.0,
                        )
                    )
                    - start_time
                ),
            )

            frame_path = Path(
                nearest["path"]
            )

            if frame_path.exists():

                selected_frame = cv2.imread(
                    str(frame_path)
                )

                selected_timestamp = (
                    safe_float(
                        nearest.get(
                            "timestamp",
                            start_time,
                        )
                    )
                )

        # ----------------------------------------------------
        # Direct video fallback
        # ----------------------------------------------------

        if selected_frame is None:

            cap = cv2.VideoCapture(
                str(video_path)
            )

            cap.set(
                cv2.CAP_PROP_POS_MSEC,
                start_time * 1000.0,
            )

            ok, frame = cap.read()

            cap.release()

            if ok:

                selected_frame = frame
                selected_timestamp = start_time

        # ----------------------------------------------------
        # Cache key
        # ----------------------------------------------------

        if selected_timestamp is None:
            selected_timestamp = start_time

        cache_key = (
            f"{video_id}:"
            f"{selected_timestamp:.3f}"
        )

        # ----------------------------------------------------
        # Process event
        # ----------------------------------------------------

        event = process_event(

            event_id=event_id,

            video_id=video_id,

            frame=selected_frame,

            start_time=start_time,

            end_time=end_time,

            speech_segments=speech_segments,

            cache_key=cache_key,
        )

        events.append(event)

        print(
            f"[EVENT {event_id + 1}] "
            f"{start_time:.1f}s - "
            f"{end_time:.1f}s processed."
        )

        event_id += 1

        start_time = end_time

    # ========================================================
    # SERIALIZE
    # ========================================================

    serialized_events = [
        serialize_event(event)
        for event in events
    ]

    events_path = (
        output_dir / "events.json"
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
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()

    separator()

    print(
        "PIPELINE COMPLETE"
    )

    separator()

    print(
        f"Video ID: {video_id}"
    )

    print(
        f"Duration: {duration:.3f}s"
    )

    print(
        f"Events generated: {len(events)}"
    )

    print(
        f"Events output: {events_path}"
    )

    # ========================================================
    # STATISTICS
    # ========================================================

    total_faces = sum(
        len(event.faces)
        for event in events
    )

    topic_events = sum(
        bool(event.topics)
        for event in events
    )

    speech_events = sum(
        (
            event.speech is not None
            and bool(
                getattr(
                    event.speech,
                    "text",
                    "",
                ).strip()
            )
        )

        for event in events
    )

    sentiment_events = sum(
        event.sentiment is not None
        for event in events
    )

    summary_events = sum(
        event.summary is not None
        for event in events
    )

    fusion_events = sum(
        event.fusion is not None
        for event in events
    )

    print()

    print(
        "OUTPUT SUMMARY"
    )

    print(
        f"Face detections: {total_faces}"
    )

    print(
        f"Speech events: {speech_events}"
    )

    print(
        f"Sentiment events: "
        f"{sentiment_events}"
    )

    print(
        f"Topic events: {topic_events}"
    )

    print(
        f"Summary events: "
        f"{summary_events}"
    )

    print(
        f"Fusion events: "
        f"{fusion_events}"
    )

    return events_path


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Multimodal Video Intelligence Pipeline"
        )
    )

    parser.add_argument(
        "input",
        help=(
            "Input video path, e.g. "
            "data/raw/IMG_3714.MOV"
        ),
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_SAMPLE_FPS,
        help=(
            "Frames sampled per second. "
            "Default: 1.0"
        ),
    )

    args = parser.parse_args()

    try:

        run_pipeline(
            video_path=Path(
                args.input
            ),
            sample_fps=args.fps,
        )

    except KeyboardInterrupt:

        print(
            "\n[STOPPED] Pipeline interrupted."
        )

        sys.exit(130)

    except Exception as exc:

        print()

        separator(
            "!",
            70,
        )

        print(
            "PIPELINE ERROR"
        )

        separator(
            "!",
            70,
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

        print()

        raise


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
