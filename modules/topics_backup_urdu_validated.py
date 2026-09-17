"""
Multilingual deterministic topic detection for the multimodal pipeline.

Supports:
- English
- Urdu
- Roman Urdu / Hindi
- English + Roman Urdu code-switching

The detector is intentionally deterministic so topic results are:
- reproducible
- explainable
- fast
- CPU friendly
"""

from __future__ import annotations

import re
import sys
import unicodedata
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------
# Topic definitions
# ---------------------------------------------------------------------
#
# Each topic has:
#   strong  -> highly specific phrases/keywords
#   support -> weaker contextual evidence
#
# Strong matches start the topic.
# Support matches strengthen an already relevant topic.
#
# The detector does NOT simply search every generic word because that
# creates false positives in short 5-second speech windows.
# ---------------------------------------------------------------------

TOPIC_RULES: Dict[str, Dict[str, List[str]]] = {

    # ================================================================
    # CURRENT VIDEO / MEDIA TOPICS
    # ================================================================

    "Film & Cinema": {
        "strong": [
            "film",
            "films",
            "movie",
            "movies",
            "cinema",
            "screening",
            "screenings",
            "actor",
            "actors",
            "actress",
            "acting",
            "role",
            "roles",
            "character",
            "characters",
            "kirdar",
            "kirdaar",
            "film industry",
            "movie industry",
            "intimate scenes",
            "intimate scene",
            "loved film",
            "what a film",
        ],
        "support": [
            "scene",
            "scenes",
            "story",
            "shot",
            "performance",
            "cast",
            "audience",
            "theatre",
            "theater",
            "release",
            "screen",
            "directing",
            "director",
            "career",
            "karir",
            "career",
            "kirdar",
        ],
    },

    "Interviews & Conversations": {
        "strong": [
            "i want to ask you",
            "want to ask",
            "what was the feedback",
            "feedback back home",
            "can you tell",
            "tell me",
            "my question",
            "your question",
            "interview",
            "interviews",
            "conversation",
            "conversations",
            "talk about",
            "we will ask",
            "i want to know",
        ],
        "support": [
            "ask",
            "question",
            "questions",
            "feedback",
            "answer",
            "answers",
            "talk",
            "speaking",
            "discussion",
            "discuss",
            "respond",
        ],
    },

    "Public Opinion & Audience Reception": {
        "strong": [
            "audience feedback",
            "audience reaction",
            "audience reactions",
            "public reaction",
            "public reactions",
            "what will the reaction be",
            "what will people think",
            "people have loved",
            "people loved",
            "loved it",
            "loved film",
            "negative about it",
            "talked negatively",
            "feedback back home",
            "everyone has loved",
            "unanimously",
        ],
        "support": [
            "feedback",
            "reaction",
            "reactions",
            "audience",
            "people",
            "public",
            "opinion",
            "opinions",
            "loved",
            "love",
            "liked",
            "likes",
            "negative",
            "positively",
            "negatively",
            "reception",
        ],
    },

    "Relationships & Family": {
        "strong": [
            "people love each other",
            "love each other",
            "part of a family",
            "in a family",
            "another person in a family",
            "family",
            "families",
            "relationship",
            "relationships",
            "husband",
            "wife",
            "mother",
            "father",
            "brother",
            "sister",
            "parents",
            "couple",
        ],
        "support": [
            "love",
            "loved",
            "person",
            "people",
            "together",
            "home",
            "marriage",
            "married",
            "children",
            "child",
            "relative",
        ],
    },

    "Social Issues & Inclusion": {
        "strong": [
            "intolerant",
            "intolerance",
            "tolerance",
            "inclusive",
            "inclusion",
            "acceptance",
            "accepted",
            "people are entitled to their opinion",
            "everyone is entitled",
            "entitled to their opinion",
            "getting used to it",
            "started getting used to",
            "uncomfortable",
            "social issue",
            "social issues",
        ],
        "support": [
            "opinion",
            "opinions",
            "reaction",
            "reactions",
            "people",
            "society",
            "comfortable",
            "uncomfortable",
            "discussion",
            "discussion",
            "change",
            "changed",
            "trust",
        ],
    },

    "Acting & Performance": {
        "strong": [
            "great performance",
            "performance",
            "performing",
            "acting",
            "actor",
            "actress",
            "played the role",
            "play a role",
            "played a character",
            "character",
            "kirdar",
            "kirdaar",
            "kirdar nibhaya",
            "kirdaar nibhaya",
            "kirdar nibhaane",
            "kirdaar nibhaane",
            "sensitive role",
            "sensitive character",
        ],
        "support": [
            "role",
            "roles",
            "character",
            "characters",
            "talent",
            "career",
            "career",
            "craft",
            "scene",
            "scenes",
            "performance",
        ],
    },

    "Emotions & Personal Experience": {
        "strong": [
            "made me angry",
            "i feel",
            "i felt",
            "i was surprised",
            "i was never intolerant",
            "i am not saying",
            "taught me a lot",
            "taught me",
            "i came to the resolution",
            "my experience",
            "personal experience",
            "ghabrahat",
            "ghabrahat thi",
            "jazba",
            "jazba hai",
            "khushi",
            "gham",
            "darr",
            "dar",
            "surprise",
            "surprised",
            "angry",
        ],
        "support": [
            "feel",
            "felt",
            "think",
            "thought",
            "believe",
            "believed",
            "trust",
            "trusted",
            "wonderful",
            "happy",
            "sad",
            "angry",
            "afraid",
            "fear",
            "emotion",
            "emotional",
        ],
    },

    # ================================================================
    # EXISTING DATA / AI TOPICS
    # ================================================================

    "Artificial Intelligence": {
        "strong": [
            "artificial intelligence",
            "artificial intelligence",
            "ai",
            "generative ai",
            "gen ai",
            "large language model",
            "large language models",
            "llm",
            "llms",
            "intelligent systems",
            "مصنوعی ذہانت",
            "ذہین نظام",
            "artificial intelligence",
        ],
        "support": [
            "intelligent",
            "automation",
            "model",
            "مصنوعی",
            "ذہانت",
            "ذہین",
            "خودکار",
            "آٹومیشن",
            "ٹیکنالوجی",
            "technology",
            "models",
            "prediction",
            "computer",
            "technology",
            "technology",
        ],
    },

    "Machine Learning": {
        "strong": [
            "machine learning",
            "machine-learning",
            "ml model",
            "ml models",
            "supervised learning",
            "unsupervised learning",
            "reinforcement learning",
            "classification",
            "regression",
            "clustering",
            "training data",
            "training model",
            "مشین لرننگ",
            "machine learning",
            "machine-learning",
        ],
        "support": [
            "model",
            "models",
            "train",
            "مشین",
            "سیکھنے",
            "سیکھنا",
            "ٹریننگ",
            "ڈیٹا",
            "ماڈل",
            "پیش گوئی",
            "درجہ بندی",
            "کلسٹرنگ",
            "training",
            "prediction",
            "predict",
            "feature",
            "features",
            "dataset",
            "datasets",
            "algorithm",
            "algorithms",
        ],
    },

    "Deep Learning": {
        "strong": [
            "deep learning",
            "deep-learning",
            "neural network",
            "neural networks",
            "cnn",
            "rnn",
            "lstm",
            "transformer",
            "transformers",
            "resnet",
            "vit",
            "vision transformer",
        ],
        "support": [
            "neural",
            "network",
            "networks",
            "embedding",
            "embeddings",
            "layer",
            "layers",
            "attention",
            "backpropagation",
        ],
    },

    "Multimodal AI": {
        "strong": [
            "multimodal",
            "multi modal",
            "multi-modal",
            "multimodal ai",
            "multimodal model",
            "multimodal models",
            "vision language model",
            "vision-language model",
            "audio visual",
            "audio-visual",
        ],
        "support": [
            "text and image",
            "image and text",
            "audio and video",
            "video and audio",
            "speech and vision",
            "vision and language",
            "multiple modalities",
            "modality",
            "modalities",
        ],
    },

    "Computer Vision": {
        "strong": [
            "computer vision",
            "image recognition",
            "image classification",
            "object detection",
            "face recognition",
            "facial recognition",
            "face detection",
            "yolo",
            "resnet",
            "image processing",
            "کمپیوٹر وژن",
            "کمپیوٹر ویژن",
            "چہرے کی شناخت",
            "چہرہ شناخت",
            "چہرے کی پہچان",
            "computer vision",
            "face recognition",
            "facial recognition",
        ],
        "support": [
            "image",
            "images",
            "video",
            "تصویر",
            "تصاویر",
            "ویڈیو",
            "ویڈیوز",
            "فریم",
            "چہرہ",
            "چہرے",
            "شناخت",
            "پہچان",
            "دریافت",
            "videos",
            "frame",
            "frames",
            "face",
            "faces",
            "visual",
            "vision",
            "detection",
            "recognition",
        ],
    },

    "Natural Language Processing": {
        "strong": [
            "natural language processing",
            "natural language",
            "nlp",
            "speech recognition",
            "speech to text",
            "text classification",
            "sentiment analysis",
            "language model",
            "language models",
            "whisper",
            "tokenization",
            "tokenizer",
            "قدرتی زبان کی پروسیسنگ",
            "قدرتی زبان",
            "بولی کی شناخت",
            "آواز سے متن",
            "قدرتی زبان کا تجزیہ",
            "natural language processing",
            "speech recognition",
            "speech to text",
        ],
        "support": [
            "text",
            "texts",
            "language",
            "زبان",
            "زبانیں",
            "متن",
            "تحریر",
            "الفاظ",
            "جملہ",
            "جملے",
            "آواز",
            "بولنا",
            "ٹرانسکرپٹ",
            "transcript",
            "languages",
            "transcript",
            "transcription",
            "sentence",
            "sentences",
            "word",
            "words",
            "speech",
            "spoken",
        ],
    },

    "Data Science": {
        "strong": [
            "data science",
            "data scientist",
            "data analysis",
            "data analytics",
            "data analyst",
            "exploratory data analysis",
            "eda",
            "data visualization",
            "data cleaning",
            "data preprocessing",
        ],
        "support": [
            "data",
            "dataset",
            "datasets",
            "analysis",
            "analytics",
            "visualization",
            "statistics",
            "statistical",
            "insight",
            "insights",
        ],
    },

    "Python Programming": {
        "strong": [
            "python programming",
            "python",
            "pandas",
            "numpy",
            "scikit-learn",
            "sklearn",
            "jupyter",
            "streamlit",
            "matplotlib",
        ],
        "support": [
            "code",
            "coding",
            "programming",
            "script",
            "library",
            "libraries",
            "function",
            "functions",
            "package",
            "packages",
        ],
    },

    "Video Analysis": {
        "strong": [
            "video analysis",
            "video processing",
            "video analytics",
            "video intelligence",
            "video understanding",
            "video classification",
            "video summarization",
            "frame analysis",
            "temporal analysis",
        ],
        "support": [
            "video",
            "videos",
            "frame",
            "frames",
            "timestamp",
            "timestamps",
            "scene",
            "scenes",
            "clip",
            "clips",
        ],
    },

    "Healthcare": {
        "strong": [
            "healthcare",
            "health care",
            "hospital",
            "hospitals",
            "patient",
            "patients",
            "medical",
            "medicine",
            "doctor",
            "doctors",
            "nurse",
            "nurses",
            "diagnosis",
            "diagnostic",
            "disease",
            "diseases",
            "clinical",
            "clinic",
            "nicU",
            "nicu",
            "ہسپتال",
            "اسپتال",
            "اسپطال",
            "ہسپتالوں",
            "مریض",
            "مریضوں",
            "ڈاکٹر",
            "ڈاکٹرز",
            "نرس",
            "نرسیں",
            "طبی",
            "طب",
            "علاج",
            "بیماری",
            "بیماریاں",
            "صحت",
            "آکسیجن",
            "نوزائیدہ",
            "انکیوبیٹر",
            "انکیوبیشن",
            "وارڈ",
            "وارڈز",
            "چائلڈ وارڈ",
            "گائنی",
            "گائناکالوجی",
            "گائنیکالوجی",
            "سانس",
            "سانس لینے",
            "سلنڈر",
            "سلنڈرز",
            "آکسیجن سلنڈر",
            "آکسیجن سلنڈرز",
            "aspataal",
            "asptaal",
            "hospital",
            "mareez",
            "mareezon",
            "doctor",
            "doctors",
            "nurse",
            "nurses",
            "tibbi",
            "tibb",
            "ilaaj",
            "bimari",
            "bimariyan",
            "sehat",
            "oxygen",
            "nauzaida",
            "nauzayda",
            "incubator",
            "incubation",
            "ward",
            "wards",
            "child ward",
            "gynecology",
            "gynaecology",
            "saans",
            "saans lena",
            "cylinder",
            "cylinders",
            "oxygen cylinder",
            "oxygen cylinders",
        ],
        "support": [
            "health",
            "treatment",
            "treatments",
            "symptom",
            "symptoms",
            "care",
            "room",
            "rooms",
            "ward",
            "wards",
            "بچہ",
            "بچے",
            "بچوں",
            "پیدائش",
            "پیدا",
            "فسیلٹی",
            "فسیلٹیز",
            "سہولت",
            "سہولیات",
            "سانس کی دشواری",
            "سانس کی مشکلات",
            "کمزور",
            "صحت مند",
            "bacha",
            "bachay",
            "bachon",
            "paidaish",
            "paida",
            "facility",
            "facilities",
            "sahulat",
            "sahuliyat",
            "saans ki mushkil",
            "saans ki mushkilat",
            "treatments",
            "symptom",
            "symptoms",
            "care",
            "room",
            "rooms",
            "ward",
            "wards",
        ],
    },
}


# ---------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """
    Normalize Whisper output without destroying Urdu/Arabic characters.
    """

    if not text:
        return ""

    text = unicodedata.normalize("NFKC", str(text))

    # Whisper occasionally produces replacement characters.
    text = text.replace("\ufffd", " ")

    # Normalize common Whisper hyphen/spacing problems.
    replacements = {
        "multi - model": "multimodal",
        "multi- model": "multimodal",
        "multi -model": "multimodal",
        "multi modal": "multimodal",
        "multi-modal": "multimodal",
        "deep - learning": "deep learning",
        "machine - learning": "machine learning",
        "data - science": "data science",
        "computer - vision": "computer vision",
        "natural - language": "natural language",
    }

    lowered = text.lower()

    for old, new in replacements.items():
        lowered = lowered.replace(old, new)

    # Collapse whitespace.
    lowered = re.sub(r"\s+", " ", lowered).strip()

    return lowered


# ---------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------

def _is_non_ascii_phrase(phrase: str) -> bool:
    return any(ord(ch) > 127 for ch in phrase)


def _phrase_match(text: str, phrase: str) -> bool:
    """
    Match phrases safely.

    English/Roman Urdu:
        use word boundaries

    Urdu/Arabic:
        use Unicode substring matching because Python word boundaries
        are less useful for mixed-script speech.
    """

    phrase = phrase.lower().strip()

    if not phrase:
        return False

    if _is_non_ascii_phrase(phrase):
        return phrase in text

    escaped = re.escape(phrase)

    # For very short terms, boundaries are essential.
    return bool(re.search(rf"(?<!\w){escaped}(?!\w)", text))


def _count_matches(text: str, phrases: List[str]) -> Tuple[int, List[str]]:
    count = 0
    matched = []

    for phrase in phrases:
        if _phrase_match(text, phrase):
            count += 1
            matched.append(phrase)

    return count, matched


# ---------------------------------------------------------------------
# Topic scoring
# ---------------------------------------------------------------------

def _score_topic(
    text: str,
    strong: List[str],
    support: List[str],
) -> Tuple[float, List[str], List[str]]:
    """
    Calculate deterministic topic confidence.

    Strong evidence:
        first strong match = 0.75
        additional strong matches = +0.07 each

    Support evidence:
        first support = +0.05
        additional support = +0.025

    Confidence capped at 0.99.
    """

    strong_count, strong_matches = _count_matches(text, strong)
    support_count, support_matches = _count_matches(text, support)

    if strong_count == 0:
        # Support-only detection requires multiple independent signals.
        if support_count < 2:
            return 0.0, [], []

        confidence = 0.35 + min(0.20, (support_count - 1) * 0.05)

    else:
        confidence = 0.75
        confidence += min(0.21, (strong_count - 1) * 0.07)

        if support_count:
            confidence += min(0.15, support_count * 0.025)

    confidence = min(0.99, round(confidence, 2))

    return confidence, strong_matches, support_matches


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def identify_topics(text: str, max_topics: int = 3) -> List[Dict]:
    """
    Identify the most relevant topics in a text segment.

    Returns:
        [
            {
                "topic": "...",
                "confidence": 0.XX
            }
        ]
    """

    normalized = normalize_text(text)

    if not normalized:
        return []

    candidates = []

    for topic, rules in TOPIC_RULES.items():

        confidence, strong_matches, support_matches = _score_topic(
            normalized,
            rules.get("strong", []),
            rules.get("support", []),
        )

        if confidence <= 0:
            continue

        candidates.append(
            {
                "topic": topic,
                "confidence": confidence,
                "_strong": strong_matches,
                "_support": support_matches,
            }
        )

    # ---------------------------------------------------------------
    # Contextual boosts
    # ---------------------------------------------------------------
    #
    # Some concepts are particularly meaningful together.
    # These boosts help short 5-second windows without changing the
    # deterministic nature of the detector.
    # ---------------------------------------------------------------

    topic_names = {item["topic"] for item in candidates}

    # Film + audience reception
    if (
        "Film & Cinema" in topic_names
        and "Public Opinion & Audience Reception" in topic_names
    ):
        for item in candidates:
            if item["topic"] == "Public Opinion & Audience Reception":
                item["confidence"] = min(0.99, round(item["confidence"] + 0.03, 2))

    # Film + acting
    if (
        "Film & Cinema" in topic_names
        and "Acting & Performance" in topic_names
    ):
        for item in candidates:
            if item["topic"] == "Acting & Performance":
                item["confidence"] = min(0.99, round(item["confidence"] + 0.03, 2))

    # Interview + audience feedback
    if (
        "Interviews & Conversations" in topic_names
        and "Public Opinion & Audience Reception" in topic_names
    ):
        for item in candidates:
            if item["topic"] == "Public Opinion & Audience Reception":
                item["confidence"] = min(0.99, round(item["confidence"] + 0.03, 2))

    # Relationships + social inclusion
    if (
        "Relationships & Family" in topic_names
        and "Social Issues & Inclusion" in topic_names
    ):
        for item in candidates:
            if item["topic"] == "Social Issues & Inclusion":
                item["confidence"] = min(0.99, round(item["confidence"] + 0.03, 2))

    # ---------------------------------------------------------------
    # Sort
    # ---------------------------------------------------------------

    candidates.sort(
        key=lambda x: (
            x["confidence"],
            len(x["_strong"]),
            len(x["_support"]),
        ),
        reverse=True,
    )

    # ---------------------------------------------------------------
    # Remove internal debugging fields
    # ---------------------------------------------------------------

    results = []

    for item in candidates[:max_topics]:
        results.append(
            {
                "topic": item["topic"],
                "confidence": round(float(item["confidence"]), 2),
            }
        )

    return results


# ---------------------------------------------------------------------
# Compatibility aliases
# ---------------------------------------------------------------------

def detect_topics(text: str, max_topics: int = 3) -> List[Dict]:
    """
    Backward-compatible alias.
    """
    return identify_topics(text, max_topics=max_topics)


def get_topics(text: str, max_topics: int = 3) -> List[Dict]:
    """
    Backward-compatible alias.
    """
    return identify_topics(text, max_topics=max_topics)


# ---------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------

def _cli_test() -> None:
    examples = [
        # Current video
        (
            "Fawad, actually I want to ask you, what was the feedback "
            "back home?"
        ),
        (
            "It's been great feedback. Unanimously, it's been a loved film."
        ),
        (
            "Fawad aap se ek dawaal, bohat achcha kirdar apne nibhaya "
            "aur karir ke is makam pe sensitive way mein kirdar nibhaane "
            "ka jo aapka jazba hai."
        ),
        (
            "What will the reaction be, what will people think and all of that."
        ),
        (
            "Some of the reactions kind of made me angry that everyone "
            "is entitled to their opinion."
        ),
        (
            "People love each other so that being a part of it I think "
            "towards the end."
        ),
        (
            "There is nothing shocking about it and the way they have "
            "dealt with it is wonderful."
        ),
        (
            "When there were intimate scenes in films, people were very "
            "uncomfortable."
        ),
        (
            "People have started getting used to it as well. It's a very "
            "welcoming note."
        ),

        # Data science / AI compatibility
        (
            "Artificial intelligence and machine learning are changing "
            "data science."
        ),
        (
            "This multimodal model combines computer vision with speech "
            "and natural language processing."
        ),
        (
            "We use Python, pandas and machine learning for data analysis."
        ),
        (
            "The hospital uses artificial intelligence for healthcare "
            "and patient diagnosis."
        ),
    ]

    print("=" * 70)
    print("TOPIC DETECTOR TEST")
    print("=" * 70)

    for i, text in enumerate(examples, 1):
        print(f"\n[{i}] {text}")
        print(" ->", identify_topics(text))


if __name__ == "__main__":
    _cli_test()
