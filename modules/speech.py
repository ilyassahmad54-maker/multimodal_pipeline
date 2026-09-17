import json
from typing import Any, Dict, List, Optional

from schemas import SpeechResult, WordTimestamp


# ============================================================
# LANGUAGE HELPERS
# ============================================================

LANGUAGE_NAMES = {
    "en": "English",
    "ur": "Urdu",
    "hi": "Hindi",
    "ar": "Arabic",
    "fa": "Persian",
    "pa": "Punjabi",
    "ps": "Pashto",
    "sd": "Sindhi",
    "tr": "Turkish",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
}


def language_name(language_code: str) -> str:
    """
    Convert Whisper language code to human-readable name.
    """

    code = str(language_code or "unknown").lower().strip()

    return LANGUAGE_NAMES.get(
        code,
        code.upper() if code != "unknown" else "Unknown",
    )


# ============================================================
# WHISPER JSON LOADER
# ============================================================

def _extract_segments(data: Any) -> List[Dict[str, Any]]:
    """
    Extract Whisper segments from different possible JSON layouts.
    """

    if isinstance(data, list):

        return [
            item
            for item in data
            if isinstance(item, dict)
        ]

    if not isinstance(data, dict):

        raise ValueError(
            "Invalid Whisper JSON format. "
            f"Expected list or dictionary, got "
            f"{type(data).__name__}."
        )

    segments = data.get("segments")

    if isinstance(segments, list):

        return [
            item
            for item in segments
            if isinstance(item, dict)
        ]

    result = data.get("result")

    if isinstance(result, dict):

        segments = result.get("segments")

        if isinstance(segments, list):

            return [
                item
                for item in segments
                if isinstance(item, dict)
            ]

    nested_data = data.get("data")

    if isinstance(nested_data, dict):

        segments = nested_data.get("segments")

        if isinstance(segments, list):

            return [
                item
                for item in segments
                if isinstance(item, dict)
            ]

    if (
        "text" in data
        and (
            "start_time" in data
            or "start" in data
        )
    ):

        return [data]

    raise ValueError(
        "Could not find Whisper segments in JSON. "
        f"Top-level keys: {list(data.keys())}"
    )


# ============================================================
# SAFE FLOAT
# ============================================================

def _safe_float(
    value: Any,
    default: Optional[float] = None,
) -> Optional[float]:

    try:

        if value is None:
            return default

        return float(value)

    except (
        TypeError,
        ValueError,
    ):

        return default


# ============================================================
# TIMESTAMPS
# ============================================================

def _get_start_time(
    segment: Dict[str, Any],
) -> Optional[float]:

    return _safe_float(
        segment.get(
            "start_time",
            segment.get("start"),
        )
    )


def _get_end_time(
    segment: Dict[str, Any],
) -> Optional[float]:

    return _safe_float(
        segment.get(
            "end_time",
            segment.get("end"),
        )
    )


# ============================================================
# LOAD WHISPER JSON
# ============================================================

def load_whisper_json(
    path: str,
) -> List[SpeechResult]:

    print(
        f"[WHISPER] Loading: {path}",
        flush=True,
    )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    # --------------------------------------------------------
    # Detect global language
    # --------------------------------------------------------

    global_language = str(
        data.get(
            "language",
            "unknown",
        )
        if isinstance(data, dict)
        else "unknown"
    ).lower().strip()

    global_language_probability = 0.0

    if isinstance(data, dict):

        global_language_probability = _safe_float(
            data.get(
                "language_probability",
                0.0,
            ),
            0.0,
        ) or 0.0

    print(
        f"[WHISPER] Detected language: "
        f"{language_name(global_language)} "
        f"({global_language})",
        flush=True,
    )

    print(
        f"[WHISPER] Language probability: "
        f"{global_language_probability:.3f}",
        flush=True,
    )

    segments = _extract_segments(data)

    results: List[SpeechResult] = []

    total_words = 0

    for index, segment in enumerate(segments):

        text = str(
            segment.get(
                "text",
                "",
            )
        ).strip()

        start_time = _get_start_time(
            segment
        )

        end_time = _get_end_time(
            segment
        )

        if start_time is None:

            print(
                f"[WHISPER] WARNING: "
                f"Segment {index} has no start time. "
                f"Skipping.",
                flush=True,
            )

            continue

        if end_time is None:

            print(
                f"[WHISPER] WARNING: "
                f"Segment {index} has no end time. "
                f"Skipping.",
                flush=True,
            )

            continue

        if end_time < start_time:

            print(
                f"[WHISPER] WARNING: "
                f"Segment {index} has invalid timestamps "
                f"{start_time:.3f} - {end_time:.3f}. "
                f"Skipping.",
                flush=True,
            )

            continue

        # ----------------------------------------------------
        # Segment-specific language if available
        # ----------------------------------------------------

        segment_language = str(
            segment.get(
                "language",
                global_language,
            )
            or global_language
        ).lower().strip()

        segment_language_probability = _safe_float(
            segment.get(
                "language_probability",
                global_language_probability,
            ),
            global_language_probability,
        ) or 0.0

        # ----------------------------------------------------
        # Word timestamps
        # ----------------------------------------------------

        words: List[WordTimestamp] = []

        raw_words = segment.get(
            "words",
            [],
        )

        if not isinstance(
            raw_words,
            list,
        ):

            raw_words = []

        for raw_word in raw_words:

            if not isinstance(
                raw_word,
                dict,
            ):
                continue

            word = str(
                raw_word.get(
                    "word",
                    "",
                )
            ).strip()

            if not word:
                continue

            word_start = _safe_float(
                raw_word.get(
                    "start_time",
                    raw_word.get("start"),
                )
            )

            word_end = _safe_float(
                raw_word.get(
                    "end_time",
                    raw_word.get("end"),
                )
            )

            if word_start is None:
                continue

            if word_end is None:
                continue

            if word_end < word_start:
                continue

            words.append(
                WordTimestamp(
                    word=word,
                    start_time=word_start,
                    end_time=word_end,
                )
            )

        # ----------------------------------------------------
        # Reconstruct text from words
        # ----------------------------------------------------

        if not text and words:

            text = " ".join(
                word.word
                for word in words
            ).strip()

        if not text:
            continue

        total_words += len(words)

        results.append(
            SpeechResult(
                text=text,
                start_time=start_time,
                end_time=end_time,
                language=segment_language,
                language_probability=segment_language_probability,
                words=words,
            )
        )

    print(
        f"[WHISPER] Loaded "
        f"{len(results)} segments and "
        f"{total_words} word timestamps from JSON",
        flush=True,
    )

    return results


# ============================================================
# WORD-LEVEL TEMPORAL ALIGNMENT
# ============================================================

def get_speech_for_interval(
    speech_segments: List[SpeechResult],
    start_time: float,
    end_time: float,
) -> Optional[SpeechResult]:

    start_time = float(start_time)
    end_time = float(end_time)

    if end_time <= start_time:
        return None

    selected_words: List[WordTimestamp] = []

    language_candidates = []

    # --------------------------------------------------------
    # Collect words
    # --------------------------------------------------------

    for segment in speech_segments:

        for word in segment.words:

            word_start = float(
                word.start_time
            )

            word_end = float(
                word.end_time
            )

            if word_end <= word_start:
                continue

            midpoint = (
                word_start + word_end
            ) / 2.0

            if (
                midpoint >= start_time
                and midpoint < end_time
            ):

                selected_words.append(word)

                language_candidates.append(
                    (
                        segment.language,
                        segment.language_probability,
                    )
                )

    # --------------------------------------------------------
    # Sort words
    # --------------------------------------------------------

    selected_words.sort(
        key=lambda word: (
            float(word.start_time),
            float(word.end_time),
        )
    )

    # --------------------------------------------------------
    # Remove duplicates
    # --------------------------------------------------------

    unique_words: List[WordTimestamp] = []

    seen = set()

    for word in selected_words:

        key = (
            word.word.strip().lower(),
            round(
                float(word.start_time),
                3,
            ),
            round(
                float(word.end_time),
                3,
            ),
        )

        if key in seen:
            continue

        seen.add(key)

        unique_words.append(word)

    selected_words = unique_words

    # --------------------------------------------------------
    # No word timestamps
    # --------------------------------------------------------

    if not selected_words:

        return _fallback_segment_alignment(
            speech_segments,
            start_time,
            end_time,
        )

    # --------------------------------------------------------
    # Build text
    # --------------------------------------------------------

    text = " ".join(
        word.word.strip()
        for word in selected_words
        if word.word.strip()
    ).strip()

    if not text:
        return None

    # --------------------------------------------------------
    # Determine event language
    # --------------------------------------------------------

    language = "unknown"
    language_probability = 0.0

    if language_candidates:

        language_scores: Dict[str, float] = {}

        for lang, probability in language_candidates:

            lang = str(
                lang or "unknown"
            ).lower()

            language_scores[lang] = (
                language_scores.get(lang, 0.0)
                + max(
                    0.0,
                    float(probability),
                )
            )

        language = max(
            language_scores,
            key=language_scores.get,
        )

        matching_probabilities = [
            probability
            for lang, probability
            in language_candidates
            if lang == language
        ]

        if matching_probabilities:

            language_probability = (
                sum(matching_probabilities)
                / len(matching_probabilities)
            )

    # --------------------------------------------------------
    # Actual speech timing
    # --------------------------------------------------------

    speech_start = min(
        float(word.start_time)
        for word in selected_words
    )

    speech_end = max(
        float(word.end_time)
        for word in selected_words
    )

    return SpeechResult(
        text=text,
        start_time=speech_start,
        end_time=speech_end,
        language=language,
        language_probability=language_probability,
        words=selected_words,
    )


# ============================================================
# FALLBACK SEGMENT ALIGNMENT
# ============================================================

def _fallback_segment_alignment(
    speech_segments: List[SpeechResult],
    start_time: float,
    end_time: float,
) -> Optional[SpeechResult]:

    best_segment = None
    best_overlap = 0.0

    for segment in speech_segments:

        segment_start = float(
            segment.start_time
        )

        segment_end = float(
            segment.end_time
        )

        overlap_start = max(
            start_time,
            segment_start,
        )

        overlap_end = min(
            end_time,
            segment_end,
        )

        overlap = max(
            0.0,
            overlap_end - overlap_start,
        )

        if overlap > best_overlap:

            best_overlap = overlap
            best_segment = segment

    if best_segment is None:
        return None

    return SpeechResult(
        text=best_segment.text.strip(),
        start_time=max(
            start_time,
            float(best_segment.start_time),
        ),
        end_time=min(
            end_time,
            float(best_segment.end_time),
        ),
        language=best_segment.language,
        language_probability=best_segment.language_probability,
        words=list(
            best_segment.words
        ),
    )


# ============================================================
# LANGUAGE STATISTICS
# ============================================================

def get_language_statistics(
    speech_segments: List[SpeechResult],
) -> Dict[str, Any]:
    """
    Calculate language statistics across the transcription.
    """

    statistics: Dict[str, Any] = {
        "languages": {},
        "primary_language": "unknown",
        "primary_language_name": "Unknown",
    }

    if not speech_segments:
        return statistics

    duration_by_language: Dict[str, float] = {}

    for segment in speech_segments:

        language = str(
            segment.language or "unknown"
        ).lower()

        duration = max(
            0.0,
            float(segment.end_time)
            - float(segment.start_time),
        )

        duration_by_language[language] = (
            duration_by_language.get(
                language,
                0.0,
            )
            + duration
        )

    statistics["languages"] = {
        language: {
            "name": language_name(language),
            "duration_seconds": round(
                duration,
                3,
            ),
        }
        for language, duration
        in duration_by_language.items()
    }

    primary_language = max(
        duration_by_language,
        key=duration_by_language.get,
    )

    statistics["primary_language"] = (
        primary_language
    )

    statistics["primary_language_name"] = (
        language_name(primary_language)
    )

    return statistics


# ============================================================
# VALIDATE WORD ALIGNMENT
# ============================================================

def validate_word_alignment(
    speech_segments: List[SpeechResult],
) -> bool:

    total_words = 0

    for segment_index, segment in enumerate(
        speech_segments
    ):

        previous_word_start = -1.0

        for word_index, word in enumerate(
            segment.words
        ):

            start = float(
                word.start_time
            )

            end = float(
                word.end_time
            )

            if start < 0:

                print(
                    "[WHISPER] ERROR: "
                    f"Negative timestamp in "
                    f"segment {segment_index}, "
                    f"word {word_index}: "
                    f"{word.word}",
                    flush=True,
                )

                return False

            if end < start:

                print(
                    "[WHISPER] ERROR: "
                    f"Invalid timestamp in "
                    f"segment {segment_index}, "
                    f"word {word_index}: "
                    f"{word.word} "
                    f"{start:.3f}-{end:.3f}",
                    flush=True,
                )

                return False

            if start < previous_word_start:

                print(
                    "[WHISPER] ERROR: "
                    f"Words are not chronological in "
                    f"segment {segment_index}.",
                    flush=True,
                )

                return False

            previous_word_start = start

            total_words += 1

    print(
        f"[WHISPER] Word alignment validated: "
        f"{total_words} words",
        flush=True,
    )

    return True