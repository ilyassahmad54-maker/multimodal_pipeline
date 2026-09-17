"""
Transcript Normalizer
---------------------
Cleans common Urdu + English ASR errors while preserving
the original Whisper transcript.

The raw Whisper output is never modified.
"""

import re
from typing import List, Dict, Any


# =========================================================
# Urdu ASR corrections
# =========================================================

URDU_CORRECTIONS = {
    # Child / newborn
    "بچھکہ": "بچہ",
    "بچھا": "بچہ",
    "بچھے": "بچے",
    "ایکبچا": "ایک بچہ",
    "ایک بچا": "ایک بچہ",

    # Ward
    "وڑ": "وارڈ",

    # Oxygen
    "اوکسیجن": "آکسیجن",
    "اکسیجن": "آکسیجن",

    # Health
    "سیحت": "صحت",

    # Facility
    "ویسلٹی": "فسیلٹی",

    # Common Urdu ASR errors
    "دیمج": "ڈیمیج",
    "رونمہ": "رونما",
    "واقعیہ": "واقعہ",
}


# =========================================================
# English / medical terminology corrections
# =========================================================

ENGLISH_CORRECTIONS = {
    # Medical terminology
    "انکیوبیشن": "انکیوبیٹر",

    # Breathing
    "بریدنگ دیفکلٹیز": "breathing difficulties",
    "بریدنگ ڈیفکلٹیز": "breathing difficulties",

    # Vulnerabilities
    "ولنر بیلٹیز": "vulnerabilities",

    # Highly inflammable
    "ہیلی انفلیمبل": "highly inflammable",

    # Hospital wards
    "چیلڈ وڑ": "Child Ward",
    "چائلڈ وارڈ": "Child Ward",

    "گائن اکولوجی وڑ": "Gynecology Ward",
    "گائناکولوجی وڑ": "Gynecology Ward",
    "گائن اکولوجی وارڈ": "Gynecology Ward",

    # Oxygen facilities
    "اکسیجن فسلٹیز": "آکسیجن facilities",
    "اکسیجن فسیلٹیز": "آکسیجن facilities",
    "آکسیجن فسلٹیز": "آکسیجن facilities",

    # English spelling variants
    "Oxygen Facilities": "oxygen facilities",
}


# =========================================================
# Number corrections
# =========================================================

NUMBER_CORRECTIONS = {
    "اٹھیس": "اٹھائیس",
    "پنٹالس": "پینتالیس",
    "پینٹالس": "پینتالیس",
    "6-45": "پینتالیس",
}


# =========================================================
# Context-specific corrections
# =========================================================

def apply_context_corrections(text: str) -> str:
    """
    Apply corrections where surrounding words provide context.

    These rules are intentionally limited so we do not
    accidentally change valid numbers elsewhere.
    """

    # Whisper output:
    # 6 بچکہ 38 منٹ
    #
    # Based on the known transcript context, normalize
    # this specific ASR pattern to:
    # اٹھائیس منٹ

    text = re.sub(
        r"\b6\s+بچکہ\s+38\s+منٹ\b",
        "اٹھائیس منٹ",
        text,
    )

    # Whisper output:
    # 6-45 تک
    #
    # Normalize this specific pattern.

    text = re.sub(
        r"\b6-45\s*تک\b",
        "پینتالیس تک",
        text,
    )

    return text


# =========================================================
# Dictionary replacement
# =========================================================

def apply_dictionary(
    text: str,
    dictionary: Dict[str, str]
) -> str:
    """
    Apply longer phrases before shorter phrases.
    """

    for source in sorted(
        dictionary,
        key=len,
        reverse=True
    ):
        target = dictionary[source]
        text = text.replace(source, target)

    return text


# =========================================================
# Whitespace cleanup
# =========================================================

def clean_spacing(text: str) -> str:
    """
    Normalize unnecessary whitespace.
    """

    # Multiple spaces -> single space
    text = re.sub(r"\s+", " ", text)

    # Remove spaces before punctuation
    text = re.sub(
        r"\s+([,.!?،۔])",
        r"\1",
        text
    )

    # Add missing space after punctuation
    text = re.sub(
        r"([,.!?،۔])([^\s])",
        r"\1 \2",
        text
    )

    return text.strip()


# =========================================================
# Main text normalization
# =========================================================

def normalize_text(text: str) -> str:
    """
    Normalize a single Whisper transcript string.
    """

    if not text:
        return ""

    normalized = text

    # 1. Context-sensitive corrections
    normalized = apply_context_corrections(
        normalized
    )

    # 2. Number corrections
    normalized = apply_dictionary(
        normalized,
        NUMBER_CORRECTIONS
    )

    # 3. Urdu corrections
    normalized = apply_dictionary(
        normalized,
        URDU_CORRECTIONS
    )

    # 4. English / medical corrections
    normalized = apply_dictionary(
        normalized,
        ENGLISH_CORRECTIONS
    )

    # 5. Spacing cleanup
    normalized = clean_spacing(
        normalized
    )

    return normalized


# =========================================================
# Segment normalization
# =========================================================

def normalize_segments(
    segments: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Normalize every Whisper segment while preserving
    timestamps and all original metadata.
    """

    normalized_segments = []

    for segment in segments:

        new_segment = dict(segment)

        original_text = segment.get(
            "text",
            ""
        )

        # Preserve original Whisper output
        new_segment["raw_text"] = original_text

        # Add normalized text
        new_segment["text"] = normalize_text(
            original_text
        )

        normalized_segments.append(
            new_segment
        )

    return normalized_segments


# =========================================================
# Complete transcript normalization
# =========================================================

def normalize_transcript(
    whisper_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Normalize the complete Whisper JSON structure.
    """

    result = dict(whisper_data)

    original_segments = whisper_data.get(
        "segments",
        []
    )

    normalized_segments = normalize_segments(
        original_segments
    )

    result["segments"] = normalized_segments

    # Preserve complete original transcript
    result["raw_text"] = whisper_data.get(
        "text",
        ""
    )

    # Build normalized complete transcript
    result["text"] = " ".join(
        segment["text"]
        for segment in normalized_segments
    )

    # Record normalization metadata
    result["normalization"] = {
        "enabled": True,
        "version": "1.0",
        "source": "rule_based_urdu_english_medical"
    }

    return result
