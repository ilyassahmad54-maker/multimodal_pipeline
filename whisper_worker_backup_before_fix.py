import os

# ============================================================
# INTEL MAC / OPENMP WORKAROUND
# ============================================================
# Your Mac previously produced:
# OMP: Error #15
# Initializing libiomp5.dylib...
#
# Keep this for now so Faster-Whisper can run.
# ============================================================

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import json
import subprocess
from pathlib import Path

from faster_whisper import WhisperModel


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_SIZE = "small"

DEVICE = "cpu"

COMPUTE_TYPE = "int8"

CPU_THREADS = 4

NUM_WORKERS = 1


# ============================================================
# WHISPER CONTEXT
# ============================================================
# Keep this SHORT.
# A very long prompt caused the previous run to merge many
# sentences into huge segments.
# ============================================================

INITIAL_PROMPT = (
    "Urdu and English interview. "
    "Medical and hospital terminology may be used. "
    "NICU, Neonatal Intensive Care Unit, Child Ward, "
    "Gynecology Ward, Oxygen, incubator, newborn, "
    "breathing difficulties, hospital and fire."
)


# ============================================================
# AUDIO EXTRACTION
# ============================================================

def extract_audio(video_path, audio_path):

    print("Extracting audio...")
    print(f"Video: {video_path}")
    print(f"Audio: {audio_path}")

    audio_path = Path(audio_path)

    audio_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    command = [
        "ffmpeg",
        "-y",

        "-i",
        str(video_path),

        # First audio stream
        "-map",
        "0:a:0",

        # Mono
        "-ac",
        "1",

        # 16 kHz
        "-ar",
        "16000",

        # PCM WAV
        "-c:a",
        "pcm_s16le",

        str(audio_path),
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    print(result.stdout)

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg failed to extract audio."
        )

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio was not created: {audio_path}"
        )

    print("Audio extraction complete.")
    print()


# ============================================================
# LOAD WHISPER
# ============================================================

def load_model():

    print("Loading Whisper model...")

    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,

        # Important for Intel Mac
        cpu_threads=CPU_THREADS,
        num_workers=NUM_WORKERS,
    )

    print("Whisper model loaded.")
    print()

    return model


# ============================================================
# TRANSCRIPTION
# ============================================================

def transcribe_audio(audio_path):

    print("=" * 70)
    print("WHISPER — URDU + ENGLISH TRANSCRIPTION")
    print("=" * 70)

    print(f"Audio:        {audio_path}")
    print(f"Model:        {MODEL_SIZE}")
    print(f"Device:       {DEVICE}")
    print(f"Compute:      {COMPUTE_TYPE}")
    print("Language:     AUTO")
    print("Task:         TRANSCRIBE")
    print("VAD:          ON")
    print("Words:        ON")
    print()

    model = load_model()

    print("Starting transcription...")
    print("This may take several minutes on Intel CPU.")
    print()

    # ========================================================
    # TRANSCRIPTION SETTINGS
    # ========================================================
    #
    # These settings are deliberately balanced:
    #
    # - beam_size=5
    # - temperature=0
    # - condition_on_previous_text=False
    #
    # The previous experimental version produced only
    # 3 giant segments. Disabling previous-text conditioning
    # helps prevent that behavior.
    # ========================================================

    segments_generator, info = model.transcribe(

        str(audio_path),

        # ----------------------------------------------------
        # Automatic language detection
        # ----------------------------------------------------
        language=None,

        # Speech-to-text
        task="transcribe",

        # ----------------------------------------------------
        # Decoding
        # ----------------------------------------------------
        beam_size=5,

        best_of=5,

        temperature=0.0,

        # Prevent excessive context accumulation
        condition_on_previous_text=False,

        # ----------------------------------------------------
        # Voice Activity Detection
        # ----------------------------------------------------
        vad_filter=True,

        vad_parameters={
            "min_silence_duration_ms": 500,
            "speech_pad_ms": 200,
        },

        # ----------------------------------------------------
        # Word timestamps
        # ----------------------------------------------------
        word_timestamps=True,

        # ----------------------------------------------------
        # Context prompt
        # ----------------------------------------------------
        initial_prompt=INITIAL_PROMPT,

        # ----------------------------------------------------
        # Hallucination controls
        # ----------------------------------------------------
        no_speech_threshold=0.6,

        log_prob_threshold=-1.0,

        compression_ratio_threshold=2.4,
    )

    print("Transcription started successfully.")
    print()

    # ========================================================
    # RESULT STORAGE
    # ========================================================

    segments = []

    all_words = []

    full_text = []

    # ========================================================
    # PROCESS SEGMENTS
    # ========================================================

    for segment in segments_generator:

        text = segment.text.strip()

        if not text:
            continue

        # ----------------------------------------------------
        # Print live transcription
        # ----------------------------------------------------

        print(
            f"[{segment.start:8.2f} -> "
            f"{segment.end:8.2f}] "
            f"{text}"
        )

        # ----------------------------------------------------
        # Segment object
        # ----------------------------------------------------

        segment_data = {
            "id": int(segment.id),

            "start": round(
                float(segment.start),
                3
            ),

            "end": round(
                float(segment.end),
                3
            ),

            "text": text,

            "words": [],
        }

        # ----------------------------------------------------
        # Segment confidence information
        # ----------------------------------------------------

        if hasattr(segment, "avg_logprob"):

            segment_data["avg_logprob"] = round(
                float(segment.avg_logprob),
                4
            )

        if hasattr(segment, "no_speech_prob"):

            segment_data["no_speech_prob"] = round(
                float(segment.no_speech_prob),
                4
            )

        if hasattr(segment, "compression_ratio"):

            segment_data["compression_ratio"] = round(
                float(segment.compression_ratio),
                4
            )

        # ----------------------------------------------------
        # WORD TIMESTAMPS
        # ----------------------------------------------------

        if segment.words:

            for word in segment.words:

                word_text = word.word.strip()

                if not word_text:
                    continue

                word_data = {
                    "word": word_text,

                    "start": round(
                        float(word.start),
                        3
                    ),

                    "end": round(
                        float(word.end),
                        3
                    ),
                }

                if hasattr(word, "probability"):

                    word_data["probability"] = round(
                        float(word.probability),
                        4
                    )

                segment_data["words"].append(
                    word_data
                )

                all_words.append(
                    word_data
                )

        # ----------------------------------------------------
        # Save segment
        # ----------------------------------------------------

        segments.append(
            segment_data
        )

        full_text.append(text)

    # ========================================================
    # WHISPER INFORMATION
    # ========================================================

    detected_language = getattr(
        info,
        "language",
        None
    )

    language_probability = getattr(
        info,
        "language_probability",
        None
    )

    duration = getattr(
        info,
        "duration",
        None
    )

    # ========================================================
    # FINAL JSON
    # ========================================================

    result = {

        "language": detected_language,

        "language_probability": (
            round(
                float(language_probability),
                4
            )
            if language_probability is not None
            else None
        ),

        "duration": (
            round(
                float(duration),
                3
            )
            if duration is not None
            else None
        ),

        "segments": segments,

        "words": all_words,

        "text": " ".join(
            full_text
        ).strip(),
    }

    return result


# ============================================================
# SAVE JSON
# ============================================================

def save_result(result, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            ensure_ascii=False,
            indent=2
        )

    print()
    print("=" * 70)
    print("TRANSCRIPTION COMPLETE")
    print("=" * 70)

    print(
        f"Detected language: "
        f"{result['language']}"
    )

    print(
        f"Language probability: "
        f"{result['language_probability']}"
    )

    print(
        f"Segments: "
        f"{len(result['segments'])}"
    )

    print(
        f"Words: "
        f"{len(result['words'])}"
    )

    print()
    print("Output saved to:")
    print(output_path)
    print()


# ============================================================
# INPUT VALIDATION
# ============================================================

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
}

AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
}


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Check arguments
    # --------------------------------------------------------

    if len(sys.argv) != 3:

        print()
        print("Usage:")
        print(
            "python whisper_worker.py "
            "<input_video_or_audio> "
            "<output_json>"
        )
        print()

        print("Example:")
        print(
            "python whisper_worker.py "
            "data/raw/urdu_test.mp4 "
            "data/processed/urdu_test/whisper.json"
        )

        sys.exit(1)

    input_path = Path(
        sys.argv[1]
    )

    output_path = Path(
        sys.argv[2]
    )

    # --------------------------------------------------------
    # Input exists?
    # --------------------------------------------------------

    if not input_path.exists():

        print()
        print(
            f"ERROR: Input file not found:\n"
            f"{input_path}"
        )

        sys.exit(1)

    extension = input_path.suffix.lower()

    # ========================================================
    # VIDEO
    # ========================================================

    if extension in VIDEO_EXTENSIONS:

        audio_path = (
            output_path.parent /
            "audio.wav"
        )

        extract_audio(
            input_path,
            audio_path
        )

    # ========================================================
    # AUDIO
    # ========================================================

    elif extension in AUDIO_EXTENSIONS:

        audio_path = input_path

        print(
            f"Using existing audio: "
            f"{audio_path}"
        )

        print()

    # ========================================================
    # UNKNOWN
    # ========================================================

    else:

        print()
        print(
            f"ERROR: Unsupported file type: "
            f"{extension}"
        )

        print()
        print(
            "Supported video:"
        )

        print(
            ", ".join(
                sorted(VIDEO_EXTENSIONS)
            )
        )

        print()

        print(
            "Supported audio:"
        )

        print(
            ", ".join(
                sorted(AUDIO_EXTENSIONS)
            )
        )

        sys.exit(1)

    # ========================================================
    # TRANSCRIBE
    # ========================================================

    try:

        result = transcribe_audio(
            audio_path
        )

    except KeyboardInterrupt:

        print()
        print(
            "Transcription cancelled."
        )

        sys.exit(1)

    except Exception as e:

        print()
        print("=" * 70)
        print("TRANSCRIPTION ERROR")
        print("=" * 70)

        print(
            f"{type(e).__name__}: {e}"
        )

        sys.exit(1)

    # ========================================================
    # SAVE
    # ========================================================

    save_result(
        result,
        output_path
    )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()