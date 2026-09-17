import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import json
import re
import subprocess
from pathlib import Path
from collections import Counter

from faster_whisper import WhisperModel


MODEL_SIZE = "large-v3-turbo"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
CPU_THREADS = 8
NUM_WORKERS = 1


# Keep this generic.
# Do NOT bias general videos toward medical vocabulary.
INITIAL_PROMPT = (
    "Natural Hindi, Urdu, and English speech. "
    "Keep the original spoken wording. "
    "Do not repeat words or sounds unless they were actually spoken."
)


def normalize_whisper_text(text):
    """
    Clean obvious Whisper formatting/repetition artifacts while preserving
    meaningful Hindi/Urdu/English speech.
    """
    if not text:
        return ""

    text = str(text).strip()

    # Technical phrase normalization
    replacements = [
        (r"\bmulti\s*-\s*model\b", "multimodal"),
        (r"\bmulti\s*-\s*modeling\b", "multimodal modeling"),
        (r"\bmulti\s*-\s*modal\b", "multimodal"),
        (r"\bdeep\s*-\s*learning\b", "deep learning"),
        (r"\bmachine\s*-\s*learning\b", "machine learning"),
        (r"\bdata\s*-\s*science\b", "data science"),
    ]

    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Remove obvious replacement-character noise.
    text = text.replace("�", " ")

    # Collapse excessive repeated Latin punctuation/noise.
    text = re.sub(r"([!?.,])\1{2,}", r"\1", text)

    # Remove repeated identical WORDS only when they occur many times
    # consecutively. This avoids deleting natural phrases such as
    # "very very good".
    tokens = text.split()

    cleaned = []
    i = 0

    while i < len(tokens):
        token = tokens[i]

        # Look ahead for the same token repeated many times.
        j = i + 1
        while j < len(tokens) and tokens[j] == token:
            j += 1

        run_length = j - i

        if run_length >= 4:
            # Keep at most two copies.
            cleaned.extend([token, token])
        else:
            cleaned.extend(tokens[i:j])

        i = j

    text = " ".join(cleaned)

    # Remove pathological repeated single Unicode characters inside words.
    # Example: "हुँँँँँँँ" -> "हुँ"
    #
    # This intentionally only targets 3+ repetitions of the same character.
    text = re.sub(
        r"([\u0900-\u097F\u0600-\u06FF])\1{2,}",
        r"\1",
        text,
    )

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def repetition_ratio(text):
    """
    Estimate how much of the text consists of repeated tokens.
    Higher = more likely hallucination.
    """
    if not text:
        return 1.0

    tokens = text.split()

    if len(tokens) < 4:
        return 0.0

    counts = Counter(tokens)

    repeated = sum(
        count
        for count in counts.values()
        if count >= 4
    )

    return repeated / len(tokens)


def character_hallucination_ratio(text):
    """
    Detect pathological repeated characters such as:
    च्च्च्च्च्च
    हुँँँँँँ
    """
    if not text:
        return 0.0

    matches = re.findall(
        r"([\u0900-\u097F\u0600-\u06FF])\1{2,}",
        text,
    )

    if not matches:
        return 0.0

    return min(1.0, len(matches) / max(1, len(text.split())))


def is_bad_segment(text):
    """
    Reject obvious Whisper hallucination segments.
    """
    if not text:
        return True

    text = text.strip()
    tokens = text.split()

    if len(tokens) < 2:
        return False

    # Extremely repetitive token sequence.
    counts = Counter(tokens)
    most_common_count = counts.most_common(1)[0][1]

    if len(tokens) >= 8 and most_common_count / len(tokens) >= 0.55:
        return True

    # Character-level hallucination.
    if character_hallucination_ratio(text) >= 0.20:
        return True

    return False


def extract_audio(video_path, audio_path):
    print("Extracting audio...")
    print(f"Video: {video_path}")
    print(f"Audio: {audio_path}")

    audio_path.parent.mkdir(parents=True, exist_ok=True)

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

    subprocess.run(command, check=True)

    print("\nAudio extraction complete.\n")


def load_model():
    print("Loading Whisper model...")

    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        cpu_threads=CPU_THREADS,
        num_workers=NUM_WORKERS,
    )

    print("Whisper model loaded.\n")
    return model


def _transcribe_pass(model, audio_path, use_vad=True):
    print(f"Transcription pass: VAD={'ON' if use_vad else 'OFF'}")

    kwargs = {
        "language": None,
        "task": "transcribe",
        "beam_size": 5,
        "best_of": 5,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "word_timestamps": True,
        "initial_prompt": INITIAL_PROMPT,
        "no_speech_threshold": 0.6,
        "log_prob_threshold": -1.0,
        "compression_ratio_threshold": 2.4,
    }

    if use_vad:
        kwargs["vad_filter"] = True
        kwargs["vad_parameters"] = {
            "min_silence_duration_ms": 700,
            "speech_pad_ms": 300,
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
        start = float(segment.start)
        end = float(segment.end)

        # Never keep invalid timing.
        if end <= start:
            continue

        raw_text = (segment.text or "").strip()

        if not raw_text:
            continue

        clean_text = normalize_whisper_text(raw_text)

        # Reject only clearly pathological segments.
        if is_bad_segment(clean_text):
            print(
                f"  [REJECTED HALLUCINATION] "
                f"[{start:8.2f} -> {end:8.2f}] {raw_text}"
            )
            continue

        word_data = []

        if segment.words:
            for word in segment.words:
                word_text = (word.word or "").strip()

                if not word_text:
                    continue

                word_start = (
                    float(word.start)
                    if word.start is not None
                    else start
                )

                word_end = (
                    float(word.end)
                    if word.end is not None
                    else end
                )

                if word_end <= word_start:
                    continue

                word_data.append(
                    {
                        "word": word_text,
                        "start": round(word_start, 3),
                        "end": round(word_end, 3),
                    }
                )

                all_words.append(
                    {
                        "word": word_text,
                        "start": round(word_start, 3),
                        "end": round(word_end, 3),
                    }
                )

        segment_data = {
            "id": len(segments),
            "start": round(start, 3),
            "end": round(end, 3),
            "text": clean_text,
            "words": word_data,
        }

        segments.append(segment_data)
        full_text.append(clean_text)

        print(
            f"[{start:8.2f} -> {end:8.2f}] "
            f"{clean_text}"
        )

    final_text = normalize_whisper_text(" ".join(full_text))

    return {
        "language": info.language,
        "language_probability": round(
            float(info.language_probability), 4
        ),
        "duration": round(float(info.duration), 3),
        "segments": segments,
        "words": all_words,
        "text": final_text,
    }


def _quality_score(result):
    """
    Quality score designed to reject Whisper hallucinations.

    Higher is better.
    """
    segments = result.get("segments", [])
    words = result.get("words", [])
    text = result.get("text", "")

    if not segments or not text:
        return -100.0

    token_count = len(text.split())

    if token_count == 0:
        return -100.0

    rep_ratio = repetition_ratio(text)
    char_ratio = character_hallucination_ratio(text)

    # Basic useful-content score.
    score = 0.0

    score += min(len(segments), 10) * 1.0
    score += min(len(words), 100) * 0.03
    score += min(token_count, 150) * 0.05

    # Strong penalties for hallucination.
    score -= rep_ratio * 25.0
    score -= char_ratio * 30.0

    # Penalize extremely suspicious text.
    if token_count >= 10:
        counts = Counter(text.split())
        _, most_common_count = counts.most_common(1)[0]

        if most_common_count / token_count >= 0.40:
            score -= 15.0

    return round(score, 3)


def transcribe_audio(model, audio_path):
    print("Starting primary transcription...")
    print(
        "The worker will automatically retry without VAD "
        "if the first result is too short or suspicious.\n"
    )

    primary = _transcribe_pass(
        model,
        audio_path,
        use_vad=True,
    )

    primary_score = _quality_score(primary)

    print(
        f"\nPrimary transcription quality score: "
        f"{primary_score}"
    )

    primary_words = len(primary.get("words", []))
    primary_text_words = len(
        primary.get("text", "").split()
    )

    suspicious = (
        len(primary.get("segments", [])) <= 1
        or primary_words < 10
        or primary_text_words < 10
        or repetition_ratio(primary.get("text", "")) > 0.30
        or character_hallucination_ratio(
            primary.get("text", "")
        ) > 0.10
    )

    if suspicious:
        print(
            "\nPrimary result is too short or suspicious."
        )
        print(
            "Retrying transcription with VAD=OFF...\n"
        )

        fallback = _transcribe_pass(
            model,
            audio_path,
            use_vad=False,
        )

        fallback_score = _quality_score(fallback)

        print(
            f"\nFallback transcription quality score: "
            f"{fallback_score}"
        )

        if fallback_score > primary_score:
            print(
                "\nUsing FALLBACK transcription "
                "(higher quality score)."
            )
            return fallback

        print(
            "\nKeeping PRIMARY transcription "
            "(higher quality score)."
        )

    return primary


def save_result(result, output_path):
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

    print("\n" + "=" * 70)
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

    print("\nFinal transcript:")
    print(result.get("text", ""))

    print("\nOutput saved to:")
    print(output_path)


def main():
    if len(sys.argv) < 3:
        print(
            "Usage:\n"
            "python whisper_worker.py "
            "<audio_or_video> <output_json>"
        )
        sys.exit(1)

    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    if not input_path.exists():
        print(f"ERROR: Input not found: {input_path}")
        sys.exit(1)

    if input_path.suffix.lower() in {
        ".mp4",
        ".mov",
        ".mkv",
        ".avi",
        ".m4v",
    }:
        audio_path = (
            output_path.parent / "audio.wav"
        )

        if not audio_path.exists():
            extract_audio(
                input_path,
                audio_path,
            )
        else:
            print(
                f"Using existing audio: "
                f"{audio_path}\n"
            )
    else:
        audio_path = input_path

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

    result = transcribe_audio(
        model,
        audio_path,
    )

    save_result(
        result,
        output_path,
    )


if __name__ == "__main__":
    main()
