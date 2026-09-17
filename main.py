from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

# ============================================================
# PROJECT IMPORTS
# ============================================================

from schemas import (
    MultimodalEvent,
    SpeechResult,
    WordTimestamp,
    FusionResult,
)

from modules.face import detect_faces
from modules.sentiment import analyze_sentiment
from modules.topics import identify_topics
from modules.summary import summarize_text

try:
    from synchronizer import synchronize_event
except Exception:
    synchronize_event = None
try:
    from video_aggregator import aggregate_video
except Exception:
    aggregate_video = None    


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_SAMPLE_FPS = 1.0
EVENT_DURATION = 5.0

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_ROOT = PROJECT_ROOT / "data"
RAW_ROOT = DATA_ROOT / "raw"
PROCESSED_ROOT = DATA_ROOT / "processed"


# ============================================================
# PRINT HELPERS
# ============================================================

def separator(char: str = "=", length: int = 70):
    print(char * length)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


# ============================================================
# VIDEO INFORMATION
# ============================================================

def get_video_info(video_path: Path) -> Dict[str, float]:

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
# INGESTION
# ============================================================

def ensure_processed_directory(video_id: str) -> Path:

    output_dir = PROCESSED_ROOT / video_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return output_dir


def extract_audio(
    video_path: Path,
    output_dir: Path,
) -> Optional[Path]:

    audio_path = output_dir / "audio.wav"

    if (
        audio_path.exists()
        and audio_path.stat().st_size > 0
    ):
        return audio_path

    probe_command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(video_path),
    ]

    try:
        probe = subprocess.run(
            probe_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except OSError as exc:
        print(
            f"[WARNING] Could not inspect audio streams: {exc}"
        )
        return None

    if probe.returncode != 0 or not probe.stdout.strip():
        print("[AUDIO] No audio stream detected.")
        return None

    print("[AUDIO] Extracting audio with FFmpeg...")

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

    if not audio_path.exists():
        return None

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

    sample_fps = max(
        0.1,
        float(sample_fps),
    )

    # --------------------------------------------------------
    # Check whether an existing manifest is compatible
    # --------------------------------------------------------

    if manifest_path.exists():

        try:

            with open(
                manifest_path,
                "r",
                encoding="utf-8",
            ) as f:

                manifest_data = json.load(f)

            if isinstance(
                manifest_data,
                dict,
            ):

                stored_fps = safe_float(
                    manifest_data.get(
                        "sample_fps",
                        -1,
                    ),
                    -1,
                )

                stored_frames = manifest_data.get(
                    "frames",
                    [],
                )

                if (
                    abs(
                        stored_fps - sample_fps
                    ) < 1e-9
                    and isinstance(
                        stored_frames,
                        list,
                    )
                    and stored_frames
                ):
                    return stored_frames

            elif isinstance(
                manifest_data,
                list,
            ) and manifest_data:

                # Backward compatibility with old manifest format.
                valid = True

                for item in manifest_data:

                    if not isinstance(
                        item,
                        dict,
                    ):
                        valid = False
                        break

                    frame_path = Path(
                        item.get(
                            "path",
                            "",
                        )
                    )

                    if not frame_path.exists():
                        valid = False
                        break

                if valid:
                    return manifest_data

        except Exception:
            pass

    # --------------------------------------------------------
    # Generate new frames
    # --------------------------------------------------------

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

    interval = 1.0 / sample_fps

    manifest = []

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

        frame_path = (
            frames_dir / filename
        )

        success = cv2.imwrite(
            str(frame_path),
            frame,
        )

        if not success:
            current_time += interval
            continue

        manifest.append(
            {
                "frame_index": frame_index,
                "timestamp": float(
                    current_time
                ),
                "path": str(frame_path),
            }
        )

        frame_index += 1
        current_time += interval

    cap.release()

    # --------------------------------------------------------
    # Save manifest
    # --------------------------------------------------------

    manifest_payload = {
        "sample_fps": sample_fps,
        "frames": manifest,
    }

    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            manifest_payload,
            f,
            indent=2,
        )

    return manifest


# ============================================================
# WHISPER JSON
# ============================================================

def load_whisper_json(
    output_dir: Path,
) -> Optional[Dict[str, Any]]:

    whisper_path = (
        output_dir / "whisper.json"
    )

    if not whisper_path.exists():
        return None

    try:

        with open(
            whisper_path,
            "r",
            encoding="utf-8",
        ) as f:

            data = json.load(f)

        if not isinstance(
            data,
            dict,
        ):
            print(
                "[WARNING] whisper.json is not a JSON object."
            )
            return None

        return data

    except Exception as exc:

        print(
            f"[WARNING] Could not read whisper.json: {exc}"
        )

        return None


# ============================================================
# WHISPER NORMALIZATION
# ============================================================

def extract_whisper_segments(
    whisper_data: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    if not whisper_data:
        return []

    segments = whisper_data.get(
        "segments",
        [],
    )

    if not isinstance(
        segments,
        list,
    ):
        return []

    return [
        segment
        for segment in segments
        if isinstance(
            segment,
            dict,
        )
    ]


def extract_segment_words(
    segment: Dict[str, Any],
) -> List[WordTimestamp]:

    words = segment.get(
        "words",
        [],
    )

    if not isinstance(
        words,
        list,
    ):
        return []

    result = []

    for item in words:

        if not isinstance(
            item,
            dict,
        ):
            continue

        word = str(
            item.get(
                "word",
                "",
            )
        ).strip()

        if not word:
            continue

        start = safe_float(
            item.get(
                "start",
                item.get(
                    "start_time",
                    0.0,
                ),
            )
        )

        end = safe_float(
            item.get(
                "end",
                item.get(
                    "end_time",
                    start,
                ),
            )
        )

        result.append(
            WordTimestamp(
                word=word,
                start_time=start,
                end_time=end,
            )
        )

    return result


# ============================================================
# SPEECH FOR EVENT
# ============================================================

def speech_for_event(
    whisper_data: Optional[Dict[str, Any]],
    start_time: float,
    end_time: float,
) -> Optional[SpeechResult]:

    if not whisper_data:
        return None

    segments = extract_whisper_segments(
        whisper_data
    )

    selected_words: List[WordTimestamp] = []

    # --------------------------------------------------------
    # Prefer word timestamps.
    #
    # This prevents the same complete Whisper segment from
    # being copied into multiple 5-second events.
    # --------------------------------------------------------

    for segment in segments:

        words = extract_segment_words(
            segment
        )

        for word in words:

            if (
                word.end_time > start_time
                and word.start_time < end_time
            ):

                clipped_start = max(
                    start_time,
                    word.start_time,
                )

                clipped_end = min(
                    end_time,
                    word.end_time,
                )

                if clipped_end > clipped_start:

                    selected_words.append(
                        WordTimestamp(
                            word=word.word,
                            start_time=clipped_start,
                            end_time=clipped_end,
                        )
                    )

    # --------------------------------------------------------
    # Build text from words
    # --------------------------------------------------------

    if selected_words:

        text = " ".join(
            word.word
            for word in selected_words
        ).strip()

        if text:

            return SpeechResult(
                text=text,
                start_time=max(
                    start_time,
                    selected_words[0].start_time,
                ),
                end_time=min(
                    end_time,
                    selected_words[-1].end_time,
                ),
                words=selected_words,
            )

    # --------------------------------------------------------
    # Fallback to segment-level timestamps if word timestamps
    # are unavailable.
    # --------------------------------------------------------

    selected_segments = []

    for segment in segments:

        seg_start = safe_float(
            segment.get(
                "start",
                segment.get(
                    "start_time",
                    0.0,
                ),
            )
        )

        seg_end = safe_float(
            segment.get(
                "end",
                segment.get(
                    "end_time",
                    seg_start,
                ),
            )
        )

        if (
            seg_end > start_time
            and seg_start < end_time
        ):

            selected_segments.append(
                segment
            )

    if not selected_segments:
        return None

    texts = []

    speech_start = end_time
    speech_end = start_time

    for segment in selected_segments:

        text = str(
            segment.get(
                "text",
                "",
            )
        ).strip()

        if text:
            texts.append(text)

        seg_start = safe_float(
            segment.get(
                "start",
                segment.get(
                    "start_time",
                    start_time,
                ),
            )
        )

        seg_end = safe_float(
            segment.get(
                "end",
                segment.get(
                    "end_time",
                    end_time,
                ),
            )
        )

        speech_start = min(
            speech_start,
            max(
                start_time,
                seg_start,
            ),
        )

        speech_end = max(
            speech_end,
            min(
                end_time,
                seg_end,
            ),
        )

    combined_text = " ".join(
        texts
    ).strip()

    if not combined_text:
        return None

    speech_start = max(
        start_time,
        min(
            speech_start,
            end_time,
        ),
    )

    speech_end = min(
        end_time,
        max(
            speech_end,
            start_time,
        ),
    )

    return SpeechResult(
        text=combined_text,
        start_time=speech_start,
        end_time=speech_end,
        words=[],
    )


# ============================================================
# FACE SERIALIZATION
# ============================================================

def serialize_face(
    face: Any,
) -> Dict[str, Any]:

    if isinstance(
        face,
        dict,
    ):
        return dict(face)

    result = {}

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

        if hasattr(
            face,
            attribute,
        ):

            value = getattr(
                face,
                attribute,
            )

            if value is not None:

                if hasattr(
                    value,
                    "tolist",
                ):
                    value = value.tolist()

                result[attribute] = value

    return result


# ============================================================
# TOPIC SERIALIZATION
# ============================================================

def serialize_topic(
    topic: Any,
) -> Dict[str, Any]:

    if isinstance(
        topic,
        dict,
    ):
        return dict(topic)

    result = {}

    for attribute in [
        "topic",
        "confidence",
    ]:

        if hasattr(
            topic,
            attribute,
        ):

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

    if isinstance(
        sentiment,
        dict,
    ):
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

    if isinstance(
        summary,
        dict,
    ):
        return dict(summary)

    return {
        "text": getattr(
            summary,
            "text",
            "",
        )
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

    vision_available = bool(
        faces
    )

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

    topics_available = bool(
        topics
    )

    summary_available = (
        summary is not None
    )

    active_modalities = []

    if vision_available:
        active_modalities.append(
            "vision"
        )

    if speech_available:
        active_modalities.append(
            "speech"
        )

    if sentiment_available:
        active_modalities.append(
            "sentiment"
        )

    if topics_available:
        active_modalities.append(
            "topics"
        )

    if summary_available:
        active_modalities.append(
            "summary"
        )

    if not active_modalities:

        return FusionResult(
            fusion_confidence=0.0,
            dominant_modality="none",
            interpretation=(
                "No multimodal evidence available."
            ),
        )

    # --------------------------------------------------------
    # Evidence-based score
    # --------------------------------------------------------

    score = 0.0

    if vision_available:
        score += 0.10

    if speech_available:
        score += 0.20

    if sentiment_available:

        sentiment_confidence = safe_float(
            getattr(
                sentiment,
                "confidence",
                0.0,
            )
        )

        score += (
            0.25
            * sentiment_confidence
        )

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
                * max(
                    topic_confidences
                )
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
        round(
            score,
            4,
        ),
    )

    # --------------------------------------------------------
    # Dominant modality
    # --------------------------------------------------------

    candidates = {}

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

    # --------------------------------------------------------
    # Interpretation
    # --------------------------------------------------------

    parts = []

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
                + ", ".join(
                    topic_names
                )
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
        interpretation=" ".join(
            parts
        ),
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

            # ------------------------------------------------
            # synchronizer returns MultimodalEvent
            # ------------------------------------------------

            if isinstance(
                result,
                MultimodalEvent,
            ):

                if result.fusion is not None:

                    event.fusion = result.fusion

                    return result.fusion

            # ------------------------------------------------
            # synchronizer returns FusionResult
            # ------------------------------------------------

            if isinstance(
                result,
                FusionResult,
            ):

                event.fusion = result

                return result

            # ------------------------------------------------
            # synchronizer returns dictionary
            # ------------------------------------------------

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

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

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
# SERIALIZE EVENT
# ============================================================

def serialize_event(
    event: MultimodalEvent,
) -> Dict[str, Any]:

    faces = getattr(
        event,
        "faces",
        [],
    ) or []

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

    topics = getattr(
        event,
        "topics",
        [],
    ) or []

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

    serialized = {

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

            "face_count": len(
                faces
            ),
        },

        "speech": None,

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

    # ========================================================
    # SPEECH
    # ========================================================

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

    # ========================================================
    # MODALITIES
    # ========================================================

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

    # ========================================================
    # FUSION
    # ========================================================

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

                "fusion_confidence": safe_float(
                    getattr(
                        fusion,
                        "fusion_confidence",
                        0.0,
                    )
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
    whisper_data: Optional[Dict[str, Any]],
    cache_key: Optional[str] = None,
) -> MultimodalEvent:

    print(
        f"[PROCESS] "
        f"{start_time:.1f}s - "
        f"{end_time:.1f}s"
    )

    # ========================================================
    # VISION
    # ========================================================

    print("[FACE] Starting...")

    face_start = time.time()

    faces = []

    if frame is None:

        print(
            "[WARNING] No frame available for this event."
        )

    else:

        try:

            faces = detect_faces(
                frame,
                cache_key=cache_key,
            )

        except TypeError:

            # Compatibility with older detect_faces()
            try:

                faces = detect_faces(
                    frame
                )

            except Exception as exc:

                print(
                    f"[WARNING] Face detection failed: {exc}"
                )

                faces = []

        except Exception as exc:

            print(
                f"[WARNING] Face detection failed: {exc}"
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
        whisper_data,
        start_time,
        end_time,
    )

    if speech is not None:

        print(
            f"[SPEECH] {speech.text}"
        )

    else:

        print(
            "[SPEECH] No speech in this event."
        )

    # ========================================================
    # SENTIMENT
    # ========================================================

    print("[SENTIMENT] Starting...")

    sentiment = None

    if speech is not None:

        try:

            sentiment = analyze_sentiment(
                speech.text
            )

            print(
                "[SENTIMENT] "
                f"{getattr(sentiment, 'label', 'unknown')} "
                f"confidence="
                f"{safe_float(getattr(sentiment, 'confidence', 0.0)):.3f}"
            )

        except Exception as exc:

            print(
                f"[WARNING] Sentiment failed: {exc}"
            )

    else:

        print(
            "[SENTIMENT] No speech available."
        )

    # ========================================================
    # TOPICS
    # ========================================================

    print("[TOPICS] Starting...")

    topics = []

    if speech is not None:

        try:

            topics = identify_topics(
                speech.text
            )

            topics = topics or []

            print(
                "[TOPICS] "
                f"{topics}"
            )

        except Exception as exc:

            print(
                f"[WARNING] Topic detection failed: {exc}"
            )

    else:

        print(
            "[TOPICS] No speech available."
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("[SUMMARY] Starting...")

    summary = None

    if speech is not None:

        try:

            summary = summarize_text(
                speech.text
            )

            print(
                f"[SUMMARY] {summary}"
            )

        except Exception as exc:

            print(
                f"[WARNING] Summary failed: {exc}"
            )

    else:

        print(
            "[SUMMARY] No speech available."
        )

    # ========================================================
    # CREATE EVENT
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

        event.fusion = fusion

        print(
            "[FUSION] "
            f"confidence="
            f"{safe_float(event.fusion.fusion_confidence):.3f} "
            f"dominant="
            f"{event.fusion.dominant_modality}"
        )

        print(
            "[FUSION] "
            f"{event.fusion.interpretation}"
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
        f"{start_time:.1f}s - "
        f"{end_time:.1f}s"
    )

    return event


# ============================================================
# SELECT EVENT FRAME
# ============================================================

def select_event_frame(
    frames: List[Dict[str, Any]],
    video_path: Path,
    event_start: float,
    event_end: float,
):

    # --------------------------------------------------------
    # Prefer the center of the event.
    # --------------------------------------------------------

    target_time = (
        event_start + event_end
    ) / 2.0

    if frames:

        nearest = min(
            frames,
            key=lambda item: abs(
                safe_float(
                    item.get(
                        "timestamp",
                        0.0,
                    )
                )
                - target_time
            ),
        )

        frame_path = Path(
            nearest.get(
                "path",
                "",
            )
        )

        if frame_path.exists():

            frame = cv2.imread(
                str(frame_path)
            )

            if frame is not None:

                return (
                    frame,
                    safe_float(
                        nearest.get(
                            "timestamp",
                            target_time,
                        )
                    ),
                )

    # --------------------------------------------------------
    # Direct video fallback
    # --------------------------------------------------------

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        return (
            None,
            None,
        )

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        target_time * 1000.0,
    )

    ok, frame = cap.read()

    cap.release()

    if ok:

        return (
            frame,
            target_time,
        )

    return (
        None,
        None,
    )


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

    output_dir = ensure_processed_directory(
        video_id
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
    # WHISPER TRANSCRIPTION
    # ========================================================

    whisper_path = output_dir / "whisper.json"

    if audio_path is None:

        print(
            "[SPEECH] Skipping transcription."
        )

    elif not whisper_path.exists():

        print()
        separator()

        print(
            "PHASE 1B: SPEECH TRANSCRIPTION"
        )

        separator()

        whisper_worker = (
            PROJECT_ROOT / "whisper_worker.py"
        )

        if not whisper_worker.exists():
            raise FileNotFoundError(
                f"Whisper worker not found: {whisper_worker}"
            )

        command = [
            sys.executable,
            str(whisper_worker),
            str(audio_path),
            str(whisper_path),
        ]

        print(
            "Starting multilingual Whisper transcription..."
        )

        result = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Whisper transcription failed."
            )

    elif whisper_path.exists():

        print(
            f"Using existing Whisper output: "
            f"{whisper_path}"
        )

    whisper_data = load_whisper_json(output_dir)

    print(
        f"Ingestion output: {output_dir}"
    )

    print(
        f"Frames available: {len(frames)}"
    )

    if audio_path:

        print(
            f"Audio found: {audio_path}"
        )

    else:

        print(
            "Audio found: NO"
        )

    # ========================================================
    # WHISPER INFORMATION
    # ========================================================

    if whisper_data:

        language = whisper_data.get(
            "language",
            "unknown",
        )

        probability = safe_float(
            whisper_data.get(
                "language_probability",
                0.0,
            )
        )

        segments = extract_whisper_segments(
            whisper_data
        )

        word_count = sum(
            len(
                segment.get(
                    "words",
                    [],
                )
            )

            for segment in segments
        )

        print(
            f"Whisper language: {language}"
        )

        print(
            "Language probability: "
            f"{probability:.3f}"
        )

        print(
            f"Whisper segments loaded: "
            f"{len(segments)}"
        )

        print(
            f"Whisper word timestamps loaded: "
            f"{word_count}"
        )

    else:

        print(
            "Whisper output: NOT AVAILABLE"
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

    events = []

    event_id = 0

    start_time = 0.0

    while start_time < duration:

        end_time = min(
            start_time + EVENT_DURATION,
            duration,
        )

        # ----------------------------------------------------
        # Select frame
        # ----------------------------------------------------

        selected_frame, selected_timestamp = (
            select_event_frame(
                frames,
                video_path,
                start_time,
                end_time,
            )
        )

        cache_key = None

        if selected_timestamp is not None:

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

            whisper_data=whisper_data,

            cache_key=cache_key,
        )

        events.append(
            event
        )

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
        len(
            event.faces
        )
        for event in events
    )

    topic_events = sum(
        bool(
            event.topics
        )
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
        f"Sentiment events: {sentiment_events}"
    )

    print(
        f"Topic events: {topic_events}"
    )

    print(
        f"Summary events: {summary_events}"
    )

    print(
        f"Fusion events: {fusion_events}"
    )

    # ========================================================
    # METRICS
    # ========================================================

    print()
    separator()

    print(
        "PHASE 3: PIPELINE METRICS"
    )

    separator()

    metrics_script = (
        PROJECT_ROOT / "metrics.py"
    )

    metrics_path = (
        output_dir / "metrics.json"
    )

    if not metrics_script.exists():
        raise FileNotFoundError(
            f"Metrics module not found: {metrics_script}"
        )

    metrics_command = [
        sys.executable,
        str(metrics_script),
        str(events_path),
    ]

    print(
        "Generating metrics..."
    )

    metrics_result = subprocess.run(
        metrics_command,
        cwd=str(PROJECT_ROOT),
        text=True,
    )

    if metrics_result.returncode != 0:
        raise RuntimeError(
            "Metrics generation failed."
        )

    if not metrics_path.exists():
        raise RuntimeError(
            "Metrics script finished but "
            "metrics.json was not created."
        )

    print(
        f"Metrics output: {metrics_path}"
    )

    # ========================================================
    # VIDEO-LEVEL AGGREGATION
    # ========================================================

    print()
    separator()

    print(
        "PHASE 4: VIDEO-LEVEL AGGREGATION"
    )

    separator()

    summary_path = (
        output_dir / "video_summary.json"
    )

    if aggregate_video is None:
        raise RuntimeError(
            "video_aggregator.aggregate_video "
            "could not be imported."
        )

    print(
        "Generating video-level intelligence..."
    )

    aggregate_video(events_path)

    if not summary_path.exists():
        raise RuntimeError(
            "Video aggregation finished but "
            "video_summary.json was not created."
        )

    print(
        f"Video summary output: {summary_path}"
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