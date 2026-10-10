# modules/sentiment.py

from __future__ import annotations

import re
from typing import Optional

from schemas import SentimentResult


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"

# Model confidence thresholds
HIGH_CONFIDENCE = 0.75
MEDIUM_CONFIDENCE = 0.55

# If semantic prediction is weak and there is no strong evidence,
# treat the sentence as neutral.
NEUTRAL_FALLBACK_CONFIDENCE = 0.55


# ============================================================
# LAZY MODEL LOADING
# ============================================================

_classifier = None


def _load_classifier():
    """
    Load the multilingual sentiment model only when required.

    Lazy loading prevents the model from being loaded when the
    module is imported but sentiment inference is not yet needed.
    """
    global _classifier

    if _classifier is not None:
        return _classifier

    try:
        from transformers import pipeline

        _classifier = pipeline(
            "sentiment-analysis",
            model=MODEL_NAME,
            tokenizer=MODEL_NAME,
            truncation=True,
        )

        return _classifier

    except Exception as exc:
        print(f"[Sentiment] Model loading failed: {exc}")
        _classifier = False
        return None


# ============================================================
# TEXT PREPROCESSING
# ============================================================

def _clean_text(text: str) -> str:
    """
    General-purpose cleanup.

    Important:
    This intentionally does NOT contain corrections for any
    particular video, person, sentence, hospital, location, etc.
    """

    if not text:
        return ""

    text = str(text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def _remove_repeated_tokens(text: str) -> str:
    """
    Reduce obvious ASR repetition without changing the meaning.

    Example:
        "very very very good good good"
        ->
        "very good"

    This is deliberately conservative.
    """

    words = text.split()

    if len(words) < 4:
        return text

    cleaned = []
    previous = None
    repeat_count = 0

    for word in words:
        normalized = word.lower().strip(".,!?;:")

        if normalized == previous:
            repeat_count += 1

            # Keep at most two consecutive copies.
            if repeat_count <= 2:
                cleaned.append(word)

        else:
            previous = normalized
            repeat_count = 1
            cleaned.append(word)

    return " ".join(cleaned)


# ============================================================
# TEXT CHARACTERISTICS
# ============================================================

def _is_very_short(text: str) -> bool:
    """
    Detect text that is too short for reliable sentiment analysis.
    """

    words = text.split()

    return len(words) <= 2


def _looks_factual(text: str) -> bool:
    """
    Detect statements that are more likely to be purely factual/descriptive
    than emotionally expressive.

    Examples of factual patterns:
        "The hospital has three floors."
        "The meeting starts at five."
        "The child is on the third floor."

    Emotional sentences (e.g. 'terrible accident', 'wonderful news')
    must not be treated as factual even if they contain numbers or verbs.
    """

    lower = text.lower()

    # Never treat explicitly emotional statements as neutral factual descriptions.
    if _contains_strong_emotional_language(lower):
        return False

    factual_patterns = [
        r"\bthere is\b",
        r"\bthere are\b",
        r"\bconsists of\b",
        r"\bis located\b",
        r"\bwas located\b",
        r"\bis on the\b",
        r"\bwas on the\b",
        r"\bare on the\b",
        r"\bwere on the\b",
        r"\bstarts at\b",
        r"\bends at\b",
        r"\bat \d+\b",
        r"\b\d+\s*(floor|floors|people|rooms|years|minutes|hours)\b",
        r"\bپر مشتمل ہے\b",
        r"\bواقع ہے\b",
    ]

    matches = sum(
        bool(re.search(pattern, lower))
        for pattern in factual_patterns
    )

    return matches >= 1


# ============================================================
# SEMANTIC SIGNALS
# ============================================================

def _contains_strong_emotional_language(text: str) -> bool:
    """
    Detect obvious emotional language.

    These words are only supporting evidence.

    They do NOT override the model by themselves.
    """

    lower = text.lower()

    positive_terms = [
        # English
        "excellent",
        "amazing",
        "wonderful",
        "fantastic",
        "great",
        "happy",
        "glad",
        "love",
        "beautiful",
        "success",
        "successful",
        "congratulations",
        "thank",
        "thanks",
        "grateful",
        "excited",
        "best",
        "perfect",

        # Urdu
        "بہت اچھا",
        "اچھا",
        "زبردست",
        "بہترین",
        "خوش",
        "خوشی",
        "کامیابی",
        "کامیاب",
        "شکریہ",
        "پسند",
        "خوبصورت",
    ]

    negative_terms = [
        # English
        "terrible",
        "horrible",
        "awful",
        "sad",
        "angry",
        "hate",
        "disaster",
        "tragic",
        "tragically",
        "unfortunately",
        "loss",
        "damage",
        "dangerous",
        "death",
        "died",
        "pain",
        "fear",
        "worst",

        # Urdu
        "افسوسناک",
        "افسوس",
        "نقصان",
        "خطرناک",
        "موت",
        "مرگ",
        "درد",
        "غم",
        "بدترین",
        "تباہی",
        "حادثہ",
    ]

    positive = any(term in lower for term in positive_terms)
    negative = any(term in lower for term in negative_terms)

    if positive and not negative:
        return True

    if negative and not positive:
        return True

    return False


def _keyword_direction(text: str) -> Optional[str]:
    """
    Return supporting sentiment direction if there is clear
    emotional evidence.

    Returns:
        "positive"
        "negative"
        None
    """

    lower = text.lower()

    positive_terms = [
        "excellent",
        "amazing",
        "wonderful",
        "fantastic",
        "great",
        "happy",
        "glad",
        "love",
        "beautiful",
        "success",
        "successful",
        "congratulations",
        "grateful",
        "excited",
        "perfect",
        "بہت اچھا",
        "زبردست",
        "بہترین",
        "خوش",
        "خوشی",
        "کامیابی",
        "کامیاب",
        "شکریہ",
        "خوبصورت",
    ]

    negative_terms = [
        "terrible",
        "horrible",
        "awful",
        "sad",
        "angry",
        "hate",
        "disaster",
        "tragic",
        "unfortunately",
        "loss",
        "damage",
        "dangerous",
        "death",
        "died",
        "pain",
        "fear",
        "worst",
        "افسوسناک",
        "افسوس",
        "نقصان",
        "خطرناک",
        "موت",
        "درد",
        "غم",
        "بدترین",
        "تباہی",
        "حادثہ",
    ]

    positive_score = sum(term in lower for term in positive_terms)
    negative_score = sum(term in lower for term in negative_terms)

    if positive_score > negative_score:
        return "positive"

    if negative_score > positive_score:
        return "negative"

    return None


# ============================================================
# MODEL OUTPUT NORMALIZATION
# ============================================================

def _normalize_label(label: str) -> str:
    """
    Normalize model-specific labels to our standard labels.
    """

    label = str(label).lower().strip()

    if label in {
        "positive",
        "pos",
        "label_2",
    }:
        return "positive"

    if label in {
        "negative",
        "neg",
        "label_0",
    }:
        return "negative"

    if label in {
        "neutral",
        "neu",
        "label_1",
    }:
        return "neutral"

    return "neutral"


def _run_model(text: str):
    """
    Run the multilingual sentiment model.

    Returns:
        (label, confidence)
    """

    classifier = _load_classifier()

    if classifier is None:
        return "neutral", 0.0

    try:
        result = classifier(text)

        if not result:
            return "neutral", 0.0

        prediction = result[0]

        label = _normalize_label(
            prediction.get("label", "neutral")
        )

        confidence = float(
            prediction.get("score", 0.0)
        )

        confidence = max(
            0.0,
            min(1.0, confidence)
        )

        return label, confidence

    except Exception as exc:
        print(f"[Sentiment] Inference failed: {exc}")
        return "neutral", 0.0


# ============================================================
# ADAPTIVE DECISION ENGINE
# ============================================================

def _adaptive_decision(
    text: str,
    model_label: str,
    model_confidence: float,
) -> SentimentResult:
    """
    Convert raw model output into a more reliable sentiment result.

    Main philosophy:

        Strong semantic prediction
            -> trust model

        Medium prediction
            -> compare model with textual evidence

        Weak prediction
            -> neutral unless strong emotional evidence exists

    This prevents factual sentences from being incorrectly labeled
    positive/negative simply because the model has a weak preference.
    """

    keyword_direction = _keyword_direction(text)

    factual = _looks_factual(text)

    # --------------------------------------------------------
    # CASE 1: High-confidence semantic prediction
    # --------------------------------------------------------

    if model_confidence >= HIGH_CONFIDENCE:

        # If the model is highly confident and there is no
        # contradictory evidence, trust it.
        if keyword_direction is None:
            return SentimentResult(
                label=model_label,
                confidence=round(model_confidence, 3),
            )

        # If supporting evidence agrees with the model.
        if keyword_direction == model_label:
            return SentimentResult(
                label=model_label,
                confidence=round(model_confidence, 3),
            )

        # Strong factual language should not normally override
        # a genuinely emotional sentence.
        return SentimentResult(
            label=model_label,
            confidence=round(model_confidence, 3),
        )

    # --------------------------------------------------------
    # CASE 2: Medium-confidence prediction
    # --------------------------------------------------------

    if model_confidence >= MEDIUM_CONFIDENCE:

        # Clear textual evidence agrees with model.
        if keyword_direction == model_label:
            confidence = min(
                0.95,
                model_confidence + 0.08
            )

            return SentimentResult(
                label=model_label,
                confidence=round(confidence, 3),
            )

        # Clear emotional evidence contradicts weak model output.
        if keyword_direction is not None:

            return SentimentResult(
                label=keyword_direction,
                confidence=round(
                    max(0.60, model_confidence),
                    3,
                ),
            )

        # Medium-confidence factual statement:
        # reduce confidence and prefer neutral.
        if factual:

            neutral_confidence = max(
                0.55,
                1.0 - model_confidence
            )

            return SentimentResult(
                label="neutral",
                confidence=round(
                    min(0.75, neutral_confidence),
                    3,
                ),
            )

        # Otherwise keep the model prediction, but lower certainty.
        return SentimentResult(
            label=model_label,
            confidence=round(
                model_confidence * 0.90,
                3,
            ),
        )

    # --------------------------------------------------------
    # CASE 3: Weak prediction
    # --------------------------------------------------------

    if keyword_direction is not None:

        # Strong explicit emotional evidence can rescue
        # a weak semantic prediction.
        return SentimentResult(
            label=keyword_direction,
            confidence=round(
                max(0.60, model_confidence),
                3,
            ),
        )

    # Weak factual statements should be neutral.
    if factual:

        return SentimentResult(
            label="neutral",
            confidence=0.60,
        )

    # Weak predictions without supporting evidence:
    # neutral is safer than hallucinating sentiment.
    return SentimentResult(
        label="neutral",
        confidence=round(
            max(
                NEUTRAL_FALLBACK_CONFIDENCE,
                1.0 - model_confidence,
            ),
            3,
        ),
    )


# ============================================================
# PUBLIC API
# ============================================================

def analyze_sentiment(text: str) -> SentimentResult:
    """
    Analyze sentiment of English, Urdu, or mixed-language text.

    This is the main function used by the pipeline.
    """

    text = _clean_text(text)

    if not text:
        return SentimentResult(
            label="neutral",
            confidence=0.0,
        )

    # Conservative cleanup of obvious ASR repetitions.
    processed_text = _remove_repeated_tokens(text)

    # Short text: if it has explicit emotional language, evaluate it; otherwise default to neutral.
    if _is_very_short(processed_text):
        direction = _keyword_direction(processed_text)
        if not direction:
            return SentimentResult(
                label="neutral",
                confidence=0.60,
            )

    # Run multilingual semantic model.
    model_label, model_confidence = _run_model(
        processed_text
    )

    # Adaptive decision layer.
    result = _adaptive_decision(
        processed_text,
        model_label,
        model_confidence,
    )

    return result


# ============================================================
# COMPATIBILITY ALIAS
# ============================================================

def get_sentiment(text: str) -> SentimentResult:
    """
    Backward-compatible alias.

    If your existing pipeline calls get_sentiment(),
    it will continue to work.
    """

    return analyze_sentiment(text)


# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":

    test_sentences = [
        # English positive
        "This is an excellent achievement and I am very happy with the results.",

        # Urdu negative
        "یہ واقعہ بہت افسوسناک تھا اور بہت نقصان ہوا۔",

        # Factual / neutral
        "یہ NICU یعنی Neonatal Intensive Care Unit ہے۔",

        # Mixed positive
        "یہ result honestly بہت اچھا تھا۔",

        # Factual English
        "The hospital has three floors and the child ward is on the third floor.",

        # Strong negative
        "The accident was terrible and caused serious damage.",

        # Strong positive
        "We are extremely grateful for this wonderful opportunity.",

        # Neutral factual
        "The meeting starts at five and ends at seven.",

        # Mixed factual
        "یہ hospital تین floors پر مشتمل ہے۔",

        # Neutral
        "The patient is in the room.",

        # Short
        "Okay.",

        # Repetition/noisy ASR
        "بہت بہت بہت اچھا اچھا اچھا result تھا۔",
    ]

    print("\n" + "=" * 70)
    print("ADAPTIVE SENTIMENT TEST")
    print("=" * 70)

    for i, sentence in enumerate(test_sentences, 1):

        result = analyze_sentiment(sentence)

        print(f"\n{i}. {sentence}")
        print(f"   → {result.label} ({result.confidence:.3f})")

    print("\n" + "=" * 70)