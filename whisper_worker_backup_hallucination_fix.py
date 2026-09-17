import os

# ============================================================
# INTEL MAC / OPENMP WORKAROUND
# ============================================================

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import json
import re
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
# AUDIO EXTENSIONS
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
# TEXT CLEANING
# ============================================================

def normalize_whisper_text(text):
    """
    Conservative Whisper cleanup.

    Removes obvious duplicated words and phrases while
    preserving the original meaning.
    """

    if not text:
        return ""

    text = str(text).strip()

    # --------------------------------------------------------
    # Technical spacing corrections
    # --------------------------------------------------------

    replacements = [
        (r"\bmulti\s*-\s*model\b", "multimodal"),
        (r"\bmulti\s*-\s*modeling\b", "multimodal modeling"),
        (r"\bmulti\s*-\s*modal\b", "multimodal"),
        (r"\bdeep\s*-\s*learning\b", "deep learning"),
        (r"\bmachine\s*-\s*learning\b", "machine learning"),
        (r"\bdata\s*-\s*science\b", "data science"),
    ]

    for pattern, replacement in replacements:
        text = re.sub(
            pattern,
            replacement,
            text,
            flags=re.IGNORECASE,
        )

    # --------------------------------------------------------
    # Remove immediate repeated words
    #
    # Example:
    # "I I am" -> "I am"
    # "very very important" -> "very important"
    #
    # Keep Urdu/Hindi text untouched here because tokenization
    # and punctuation rules differ.
    # --------------------------------------------------------

    english_word_pattern = re.compile(
        r"\b([A-Za-z]+)(?:\s+\1\b)+",
        flags=re.IGNORECASE,
    )

    previous = None

    while previous != text:

        previous = text

        text = english_word_pattern.sub(
            r"\1",
            text,
        )

    # --------------------------------------------------------
    # Remove immediate duplicated short phrases.
    #
    # Example:
    # "thank you for your time and thank you for your time"
    # becomes one occurrence.
    #
    # Conservative: maximum 12 words.
    # --------------------------------------------------------

    words = text.split()

    if len(words) >= 6:

        cleaned_words = []

        i = 0

        while i < len(words):

            found_duplicate = False

            max_phrase = min(
                12,
                (len(words) - i) // 2,
            )

            for phrase_len in range(
                max_phrase,
                2,
                -1,
            ):

                first = words[
                    i:i + phrase_len
                ]

                second = words[
                    i + phrase_len:
                    i + 2 * phrase_len
                ]

                if (
                    len(first) == phrase_len
                    and len(second) == phrase_len
                    and [
                        w.lower().strip(".,!?")
                        for w in first
                    ]
                    == [
                        w.lower().strip(".,!?")
                        for w in second
                    ]
                ):

                    cleaned_words.extend(first)

                    i += 2 * phrase_len

                    found_duplicate = True

                    break

            if not found_duplicate:

                cleaned_words.append(
                    words[i]
                )

                i += 1

        text = " ".join(
            cleaned_words
        )

    # --------------------------------------------------------
    # Whitespace
    # --------------------------------------------------------

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    return text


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
        exist_ok=True,
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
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
        cpu_threads=CPU_THREADS,
        num_workers=NUM_WORKERS,
    )

    print("Whisper model loaded.")
    print()

    return model


# ============================================================
# SINGLE TRANSCRIPTION PASS
# ============================================================

def _transcribe_pass(
    model,
    audio_path,
    use_vad=True,
):

    print(
        f"Transcription pass: "
        f"VAD={'ON' if use_vad else 'OFF'}"
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Do NOT force Urdu/English through initial_prompt.
    #
    # The project contains English, Urdu, Hindi and mixed
    # speech. Whisper should determine the language itself.
    # --------------------------------------------------------

    kwargs = {
        "language": None,
        "task": "transcribe",

        "beam_size": 5,

        "best_of": 5,

        "temperature": 0.0,

        "condition_on_previous_text": False,

        "word_timestamps": True,

        "no_speech_threshold": 0.6,

        "log_prob_threshold": -1.0,

        "compression_ratio_threshold": 2.4,
    }

    # --------------------------------------------------------
    # VAD
    # --------------------------------------------------------

    if use_vad:

        kwargs["vad_filter"] = True

        kwargs["vad_parameters"] = {
            "min_silence_duration_ms": 800,
            "speech_pad_ms": 400,
        }

    else:

        kwargs["vad_filter"] = False

    segments_generator, info = model.transcribe(
        str(audio_path),
        **kwargs,
    )

    segments = []

    all_words = []

    full_text = []

    for segment in segments_generator:

        text = str(
            segment.text or ""
        ).strip()

        if not text:
            continue

        start = float(
            getattr(
                segment,
                "start",
                0.0,
            )
        )

        end = float(
            getattr(
                segment,
                "end",
                0.0,
            )
        )

        # ----------------------------------------------------
        # Invalid zero-duration segment protection
        # ----------------------------------------------------

        if end <= start:

            print(
                "[WHISPER] WARNING: "
                f"Invalid segment timing "
                f"{start:.3f} -> {end:.3f}"
            )

            continue

        cleaned_text = normalize_whisper_text(
            text
        )

        print(
            f"[{start:8.2f} -> "
            f"{end:8.2f}] "
            f"{cleaned_text}"
        )

        segment_data = {
            "id": int(
                getattr(
                    segment,
                    "id",
                    len(segments),
                )
            ),
            "start": round(
                start,
                3,
            ),
            "end": round(
                end,
                3,
            ),
            "text": cleaned_text,
            "words": [],
        }

        # ----------------------------------------------------
        # Confidence information
        # ----------------------------------------------------

        for attribute in [
            "avg_logprob",
            "no_speech_prob",
            "compression_ratio",
        ]:

            value = getattr(
                segment,
                attribute,
                None,
            )

            if value is not None:

                segment_data[
                    attribute
                ] = round(
                    float(value),
                    4,
                )

        # ----------------------------------------------------
        # Word timestamps
        # ----------------------------------------------------

        raw_words = getattr(
            segment,
            "words",
            None,
        )

        if raw_words:

            for word in raw_words:

                word_text = str(
                    getattr(
                        word,
                        "word",
                        "",
                    )
                    or ""
                ).strip()

                if not word_text:
                    continue

                word_start = float(
                    getattr(
                        word,
                        "start",
                        0.0,
                    )
                )

                word_end = float(
                    getattr(
                        word,
                        "end",
                        0.0,
                    )
                )

                if word_end <= word_start:
                    continue

                word_data = {
                    "word": word_text,
                    "start": round(
                        word_start,
                        3,
                    ),
                    "end": round(
                        word_end,
                        3,
                    ),
                }

                probability = getattr(
                    word,
                    "probability",
                    None,
                )

                if probability is not None:

                    word_data[
                        "probability"
                    ] = round(
                        float(probability),
                        4,
                    )

                segment_data[
                    "words"
                ].append(
                    word_data
                )

                all_words.append(
                    word_data
                )

        segments.append(
            segment_data
        )

        full_text.append(
            cleaned_text
        )

    detected_language = getattr(
        info,
        "language",
        None,
    )

    language_probability = getattr(
        info,
        "language_probability",
        None,
    )

    duration = getattr(
        info,
        "duration",
        None,
    )

    result = {
        "language": detected_language,

        "language_probability": (
            round(
                float(language_probability),
                4,
            )
            if language_probability is not None
            else None
        ),

        "duration": (
            round(
                float(duration),
                3,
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
# RESULT QUALITY CHECK
# ============================================================

def _quality_score(result):

    segments = result.get(
        "segments",
        [],
    )

    words = result.get(
        "words",
        [],
    )

    text = str(
        result.get(
            "text",
            "",
        )
    ).strip()

    valid_segments = 0

    for segment in segments:

        try:

            start = float(
                segment.get(
                    "start",
                    0,
                )
            )

            end = float(
                segment.get(
                    "end",
                    0,
                )
            )

            if end > start:
                valid_segments += 1

        except Exception:
            pass

    # --------------------------------------------------------
    # Score components
    # --------------------------------------------------------

    score = 0

    if valid_segments > 0:
        score += 2

    if valid_segments >= 2:
        score += 2

    if len(words) >= 10:
        score += 2

    if len(words) >= 30:
        score += 2

    if len(text.split()) >= 10:
        score += 2

    return score


# ============================================================
# TRANSCRIPTION
# ============================================================

def transcribe_audio(audio_path):

    print("=" * 70)
    print("WHISPER — MULTILINGUAL TRANSCRIPTION")
    print("=" * 70)

    print(f"Audio:        {audio_path}")
    print(f"Model:        {MODEL_SIZE}")
    print(f"Device:       {DEVICE}")
    print(f"Compute:      {COMPUTE_TYPE}")
    print("Language:     AUTO")
    print("Task:         TRANSCRIBE")
    print("Words:        ON")
    print()

    model = load_model()

    print("Starting primary transcription...")
    print(
        "The worker will automatically retry "
        "without VAD if the first result is too short."
    )
    print()

    # ========================================================
    # PASS 1 — VAD ON
    # ========================================================

    first_result = _transcribe_pass(
        model,
        audio_path,
        use_vad=True,
    )

    first_score = _quality_score(
        first_result
    )

    print()
    print(
        f"Primary transcription quality score: "
        f"{first_score}/10"
    )

    # ========================================================
    # DETERMINE WHETHER RETRY IS NEEDED
    # ========================================================

    segments = first_result.get(
        "segments",
        [],
    )

    words = first_result.get(
        "words",
        [],
    )

    text = str(
        first_result.get(
            "text",
            "",
        )
    ).strip()

    retry = False

    if len(segments) <= 1:
        retry = True

    if len(words) < 10:
        retry = True

    if len(text.split()) < 10:
        retry = True

    # ========================================================
    # PASS 2 — VAD OFF
    # ========================================================

    if retry:

        print()
        print("=" * 70)
        print("PRIMARY RESULT TOO SHORT")
        print("RETRYING WHISPER WITHOUT VAD")
        print("=" * 70)
        print()

        second_result = _transcribe_pass(
            model,
            audio_path,
            use_vad=False,
        )

        second_score = _quality_score(
            second_result
        )

        print()
        print(
            f"Fallback transcription quality score: "
            f"{second_score}/10"
        )

        if second_score > first_score:

            print(
                "Using fallback transcription."
            )

            return second_result

        print(
            "Primary transcription retained."
        )

    return first_result


# ============================================================
# SAVE JSON
# ============================================================

def save_result(
    result,
    output_path,
):

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            result,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 70)
    print("TRANSCRIPTION COMPLETE")
    print("=" * 70)

    print(
        f"Detected language: "
        f"{result.get('language')}"
    )

    print(
        f"Language probability: "
        f"{result.get('language_probability')}"
    )

    print(
        f"Duration: "
        f"{result.get('duration')}"
    )

    print(
        f"Segments: "
        f"{len(result.get('segments', []))}"
    )

    print(
        f"Words: "
        f"{len(result.get('words', []))}"
    )

    print()
    print("Output saved to:")
    print(output_path)
    print()


# ============================================================
# MAIN
# ============================================================

def main():

    if len(sys.argv) != 3:

        print()
        print(
            "Usage:"
        )
        print(
            "python whisper_worker.py "
            "<input_video_or_audio> "
            "<output_json>"
        )
        print()

        print(
            "Example:"
        )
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

    if not input_path.exists():

        print()
        print(
            f"ERROR: Input file not found:\n"
            f"{input_path}"
        )

        sys.exit(1)

    extension = (
        input_path.suffix.lower()
    )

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
            audio_path,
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
                sorted(
                    VIDEO_EXTENSIONS
                )
            )
        )

        print()

        print(
            "Supported audio:"
        )

        print(
            ", ".join(
                sorted(
                    AUDIO_EXTENSIONS
                )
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
        output_path,
    )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()
