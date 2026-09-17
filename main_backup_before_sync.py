import argparse
import json
from pathlib import Path

import cv2
import soundfile as sf

from src.ingestion.video_reader import process_video
from modules.speech import get_speech_for_interval
from pipeline import process_video_chunk
from schemas import SpeechResult


# ============================================================
# LOAD FRAME MANIFEST
# ============================================================

def load_frame_manifest(manifest_path):
    """
    Load sampled-frame metadata.
    """

    with open(
        manifest_path,
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


# ============================================================
# LOAD AUDIO
# ============================================================

def load_audio(audio_path):
    """
    Load WAV audio using soundfile.
    """

    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
    )

    return audio, sample_rate


# ============================================================
# FIND CLOSEST FRAME
# ============================================================

def get_frame_for_timestamp(
    frames,
    timestamp,
):
    """
    Find the frame closest to the requested timestamp.
    """

    if not frames:
        return None

    best_frame = frames[0]

    best_difference = abs(
        float(frames[0]["timestamp_sec"])
        - timestamp
    )

    for frame in frames[1:]:

        difference = abs(
            float(frame["timestamp_sec"])
            - timestamp
        )

        if difference < best_difference:

            best_difference = difference
            best_frame = frame

    return best_frame


# ============================================================
# LOAD WHISPER JSON
# ============================================================

def load_whisper_json(whisper_path):
    """
    Load the existing Whisper transcription JSON.

    Expected structure:

    {
        "language": "en",
        "segments": [
            {
                "text": "...",
                "start_time": 0.0,
                "end_time": 6.8
            }
        ]
    }

    Returns:
        List[SpeechResult]
    """

    print(
        f"Loading Whisper JSON: {whisper_path}",
        flush=True,
    )

    if not whisper_path.exists():

        raise FileNotFoundError(
            f"Whisper JSON not found: {whisper_path}"
        )

    with open(
        whisper_path,
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    # --------------------------------------------------------
    # Read language
    # --------------------------------------------------------

    language = data.get(
        "language",
        "unknown",
    )

    print(
        f"Whisper language: {language}",
        flush=True,
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # whisper.json contains:
    #
    # {
    #     "language": "en",
    #     "segments": [...]
    # }
    #
    # Therefore we MUST read data["segments"].
    # --------------------------------------------------------

    segments = data.get(
        "segments",
        [],
    )

    if not isinstance(segments, list):

        raise ValueError(
            "Invalid whisper.json: "
            "'segments' must be a list."
        )

    results = []

    for segment in segments:

        if not isinstance(segment, dict):

            print(
                "[WARNING] Skipping invalid Whisper segment:",
                segment,
                flush=True,
            )

            continue

        text = str(
            segment.get(
                "text",
                "",
            )
        ).strip()

        if not text:
            continue

        start_time = float(
            segment.get(
                "start_time",
                0.0,
            )
        )

        end_time = float(
            segment.get(
                "end_time",
                start_time,
            )
        )

        results.append(
            SpeechResult(
                text=text,
                start_time=start_time,
                end_time=end_time,
            )
        )

    print(
        f"Whisper segments loaded: {len(results)}",
        flush=True,
    )

    for index, segment in enumerate(
        results,
        start=1,
    ):

        print(
            f"  [{index}] "
            f"{segment.start_time:.2f}s - "
            f"{segment.end_time:.2f}s: "
            f"{segment.text}",
            flush=True,
        )

    return results


# ============================================================
# GET SPEECH OVERLAPPING EVENT
# ============================================================

def get_speech_for_event(
    speech_segments,
    start_time,
    end_time,
):
    """
    Find Whisper speech that overlaps the current event.

    If multiple Whisper segments overlap the event,
    combine them into one SpeechResult.

    Example:

        Whisper:
            0.0 - 6.8

        Event:
            5.0 - 10.0

    The 0.0 - 6.8 speech overlaps the event and
    therefore contributes speech to this event.
    """

    overlapping = []

    for segment in speech_segments:

        segment_start = float(
            segment.start_time
        )

        segment_end = float(
            segment.end_time
        )

        # ----------------------------------------------------
        # Check temporal overlap.
        #
        # Two intervals overlap when:
        #
        # segment_end > event_start
        # AND
        # segment_start < event_end
        # ----------------------------------------------------

        if (
            segment_end > start_time
            and
            segment_start < end_time
        ):

            overlapping.append(
                segment
            )

    if not overlapping:

        return None

    # --------------------------------------------------------
    # One segment
    # --------------------------------------------------------

    if len(overlapping) == 1:

        return overlapping[0]

    # --------------------------------------------------------
    # Multiple segments
    # Combine their text.
    # --------------------------------------------------------

    combined_text = " ".join(
        segment.text.strip()
        for segment in overlapping
        if segment.text.strip()
    )

    combined_start = min(
        segment.start_time
        for segment in overlapping
    )

    combined_end = max(
        segment.end_time
        for segment in overlapping
    )

    return SpeechResult(
        text=combined_text,
        start_time=combined_start,
        end_time=combined_end,
    )


# ============================================================
# SERIALIZE EVENT
# ============================================================

def serialize_event(event):
    """
    Convert dataclass event objects into JSON-compatible
    dictionaries.
    """

    return {
        "video_id": event.video_id,

        "timestamp": event.timestamp,

        "faces": [
            {
                "person_id": face.person_id,
                "confidence": face.confidence,
            }
            for face in event.faces
        ],

        "speech": (
            {
                "text": event.speech.text,
                "start_time": event.speech.start_time,
                "end_time": event.speech.end_time,
            }
            if event.speech is not None
            else None
        ),

        "sentiment": (
            {
                "label": event.sentiment.label,
                "confidence": event.sentiment.confidence,
            }
            if event.sentiment is not None
            else None
        ),

        "topics": [
            {
                "topic": topic.topic,
                "confidence": topic.confidence,
            }
            for topic in event.topics
        ],

        "summary": (
            {
                "text": event.summary.text,
            }
            if event.summary is not None
            else None
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # ARGUMENTS
    # ========================================================

    parser = argparse.ArgumentParser(
        description=(
            "Multimodal Video Intelligence Pipeline"
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Path to input video, "
            "e.g. data/raw/test.mp4"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help=(
            "Directory for processed outputs"
        ),
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=0.25,
        help=(
            "Frames sampled per second"
        ),
    )

    args = parser.parse_args()

    input_path = Path(
        args.input
    )

    if not input_path.exists():

        raise FileNotFoundError(
            f"Video not found: {input_path}"
        )

    # ========================================================
    # PHASE 1
    # VIDEO INGESTION
    # ========================================================

    print()
    print(
        "=== PHASE 1: VIDEO INGESTION ==="
    )

    result = process_video(
        input_path=input_path,
        output_root=Path(
            args.output_dir
        ),
        sample_fps=args.fps,
    )

    video_id = result[
        "video_id"
    ]

    metadata = result[
        "metadata"
    ]

    output_dir = Path(
        result[
            "output_dir"
        ]
    )

    print(
        f"Video ID       : {video_id}"
    )

    print(
        f"Duration (sec) : "
        f"{metadata['duration_sec']:.2f}"
    )

    print(
        f"FPS            : "
        f"{metadata['fps']:.2f}"
    )

    print(
        f"Frames sampled : "
        f"{metadata['frames_sampled']}"
    )

    # ========================================================
    # LOAD FRAME MANIFEST
    # ========================================================

    manifest_path = (
        output_dir
        / "frame_manifest.json"
    )

    frames = load_frame_manifest(
        manifest_path
    )

    # ========================================================
    # LOAD AUDIO
    # ========================================================

    audio_path = (
        output_dir
        / "audio.wav"
    )

    audio, sample_rate = load_audio(
        audio_path
    )

    print()
    print(
        "=== AUDIO INFORMATION ==="
    )

    print(
        f"Audio sample rate: "
        f"{sample_rate} Hz"
    )

    audio_duration = (
        len(audio) / sample_rate
        if sample_rate > 0
        else 0.0
    )

    print(
        f"Audio duration   : "
        f"{audio_duration:.2f} sec"
    )

    # ========================================================
    # LOAD EXISTING WHISPER OUTPUT
    # ========================================================

    whisper_path = (
        output_dir
        / "whisper.json"
    )

    print()
    print(
        "=== LOADING WHISPER OUTPUT ==="
    )

    speech_segments = load_whisper_json(
        whisper_path
    )

    # ========================================================
    # PHASE 2
    # MULTIMODAL PROCESSING
    # ========================================================

    print()
    print(
        "=== PHASE 2: MULTIMODAL PROCESSING ==="
    )

    # ========================================================
    # EVENT CONFIGURATION
    # ========================================================

    # We use 5-second temporal events.
    #
    # Whisper runs ONLY once externally through
    # whisper_worker.py.
    #
    # NLP is performed only on speech assigned
    # to each event.
    # ========================================================

    chunk_duration = 5.0

    events = []

    start_time = 0.0

    event_number = 0

    # ========================================================
    # EVENT LOOP
    # ========================================================

    while start_time < audio_duration:

        event_number += 1

        end_time = min(
            start_time + chunk_duration,
            audio_duration,
        )

        print()
        print(
            f"[EVENT {event_number}] "
            f"{start_time:.1f}s - "
            f"{end_time:.1f}s",
            flush=True,
        )

        # ====================================================
        # FIND FRAME
        # ====================================================

        frame_info = get_frame_for_timestamp(
            frames,
            start_time,
        )

        frame = None

        if frame_info is not None:

            frame_path = (
                output_dir
                / frame_info["path"]
            )

            print(
                f"[FRAME] {frame_path}",
                flush=True,
            )

            frame = cv2.imread(
                str(frame_path)
            )

            if frame is None:

                print(
                    "[WARNING] Could not read frame.",
                    flush=True,
                )

        else:

            print(
                "[FRAME] No frame available.",
                flush=True,
            )

        # ====================================================
        # GET SPEECH
        # ====================================================

        speech = get_speech_for_event(
            speech_segments,
            start_time,
            end_time,
        )

        if speech is not None:

            print(
                f"[SPEECH] "
                f"{speech.start_time:.2f}s - "
                f"{speech.end_time:.2f}s",
                flush=True,
            )

            print(
                f"[SPEECH] {speech.text}",
                flush=True,
            )

        else:

            print(
                "[SPEECH] No speech in this event.",
                flush=True,
            )

        # ====================================================
        # PROCESS MULTIMODAL EVENT
        # ====================================================

        event = process_video_chunk(
            video_id=video_id,
            frame=frame,
            speech=speech,
            start_time=start_time,
            end_time=end_time,
            frame_key=(
                frame_info["path"]
                if frame_info is not None
                else None
            ),
        )

        events.append(
            event
        )

        # ====================================================
        # NEXT EVENT
        # ====================================================

        start_time = end_time

    # ========================================================
    # SAVE EVENTS
    # ========================================================

    events_path = (
        output_dir
        / "events.json"
    )

    serialized_events = [
        serialize_event(event)
        for event in events
    ]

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
    # COMPLETE
    # ========================================================

    print()
    print(
        "=== PIPELINE COMPLETE ==="
    )

    print(
        f"Events generated: "
        f"{len(events)}"
    )

    print(
        f"Events output   : "
        f"{events_path}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()