import os

# macOS OpenMP compatibility
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import sys
from pathlib import Path

from faster_whisper import WhisperModel


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_SIZE = "small"

# We deliberately use CPU because this machine has
# Apple Silicon MPS available through PyTorch, but
# faster-whisper uses CTranslate2 and does not use
# PyTorch MPS in the same way.
DEVICE = "cpu"

COMPUTE_TYPE = "int8"


# ============================================================
# MAIN
# ============================================================

def main():

    if len(sys.argv) != 3:

        print(
            "Usage: python whisper_worker.py "
            "<audio.wav> <output.json>"
        )

        sys.exit(1)

    audio_path = Path(
        sys.argv[1]
    )

    output_path = Path(
        sys.argv[2]
    )

    if not audio_path.exists():

        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    print()
    print("=== WHISPER TRANSCRIPTION ===")
    print(
        f"Audio : {audio_path}"
    )
    print(
        f"Output: {output_path}"
    )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    print()
    print(
        f"[WHISPER] Loading multilingual "
        f"Whisper model: {MODEL_SIZE}"
    )

    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
    )

    print(
        "[WHISPER] Model loaded."
    )

    print(
        "[WHISPER] Multilingual mode enabled."
    )

    print(
        "[WHISPER] English + Urdu supported."
    )

    # ========================================================
    # TRANSCRIBE
    # ========================================================

    print()
    print(
        "[WHISPER] Transcribing..."
    )

    print(
        "[WHISPER] Automatic language detection enabled."
    )

    print(
        "[WHISPER] Requesting word-level timestamps..."
    )

    segments, info = model.transcribe(

        str(audio_path),

        # ----------------------------------------------------
        # IMPORTANT
        # ----------------------------------------------------
        #
        # Do NOT set language="en".
        #
        # language=None tells Whisper to automatically
        # detect the spoken language.
        #
        language=None,

        # Word timestamps are required for temporal
        # synchronization with the 5-second video events.
        word_timestamps=True,

        # Voice activity detection.
        vad_filter=True,
    )

    detected_language = (
        info.language
        if info.language
        else "unknown"
    )

    language_probability = float(
        info.language_probability
        if info.language_probability is not None
        else 0.0
    )

    print()
    print(
        "=================================================="
    )

    print(
        "[WHISPER] DETECTED LANGUAGE"
    )

    print(
        f"Language code       : {detected_language}"
    )

    print(
        f"Language probability: "
        f"{language_probability:.4f}"
    )

    if detected_language == "ur":

        print(
            "[WHISPER] ✓ Urdu detected."
        )

    elif detected_language == "en":

        print(
            "[WHISPER] ✓ English detected."
        )

    else:

        print(
            f"[WHISPER] Other language detected: "
            f"{detected_language}"
        )

    print(
        "=================================================="
    )

    results = []

    # ========================================================
    # PROCESS SEGMENTS
    # ========================================================

    for index, segment in enumerate(
        segments,
        start=1,
    ):

        text = segment.text.strip()

        if not text:
            continue

        words = []

        # ----------------------------------------------------
        # WORD TIMESTAMPS
        # ----------------------------------------------------

        if segment.words:

            for word in segment.words:

                word_text = word.word.strip()

                if not word_text:
                    continue

                if word.start is None:
                    continue

                if word.end is None:
                    continue

                words.append(
                    {
                        "word": word_text,
                        "start_time": float(
                            word.start
                        ),
                        "end_time": float(
                            word.end
                        ),
                    }
                )

        # ----------------------------------------------------
        # SEGMENT
        # ----------------------------------------------------

        segment_data = {

            "text": text,

            "start_time": float(
                segment.start
            ),

            "end_time": float(
                segment.end
            ),

            "language": detected_language,

            "language_probability": (
                language_probability
            ),

            "words": words,
        }

        results.append(
            segment_data
        )

        print(
            f"[{index}] "
            f"{segment.start:.2f}s - "
            f"{segment.end:.2f}s "
            f"[{detected_language}] "
            f"{text}",
            flush=True,
        )

        if words:

            print(
                f"    words: {len(words)}",
                flush=True,
            )

    # ========================================================
    # OUTPUT
    # ========================================================

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {

        "language": detected_language,

        "language_probability": (
            language_probability
        ),

        "language_name": (
            {
                "en": "English",
                "ur": "Urdu",
            }.get(
                detected_language,
                detected_language,
            )
        ),

        "model": MODEL_SIZE,

        "multilingual": True,

        "segments": results,
    }

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    total_words = sum(
        len(
            segment["words"]
        )
        for segment in results
    )

    print()
    print(
        "=== WHISPER COMPLETE ==="
    )

    print(
        f"Language       : "
        f"{detected_language}"
    )

    print(
        f"Language name  : "
        f"{output['language_name']}"
    )

    print(
        f"Probability    : "
        f"{language_probability:.4f}"
    )

    print(
        f"Segments       : "
        f"{len(results)}"
    )

    print(
        f"Word timestamps: "
        f"{total_words}"
    )

    print(
        f"Output         : "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()