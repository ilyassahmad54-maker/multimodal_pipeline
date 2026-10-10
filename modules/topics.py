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
import unicodedata
from typing import Dict, List, Tuple

from schemas import TopicResult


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
            "multimodal modeling",
            "multimodal modelling",
            "multi-modal modeling",
            "multi modal modeling",
            "multimodal system",
            "multimodal systems",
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
            "combine modalities",
            "multiple types of information",
            "different data information",
            "different types of data",
            "single source",
            "multiple sources",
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
            "mareez",
            "mareezon",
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
        ],
    },
}


# ---------------------------------------------------------------------
# Contextual semantic patterns
# ---------------------------------------------------------------------
#
# These capture meaningful concepts even when the exact topic keyword
# is absent from a short transcript.
#
# They are deliberately deterministic rather than model-based.
# ---------------------------------------------------------------------

CONTEXT_PATTERNS: Dict[str, List[str]] = {
       "Fire & Emergency": [
        "fire incident",
        "fire broke out",
        "fire started",
        "fire erupted",
        "caught fire",
        "fire accident",
        "fire emergency",
        "blaze",
        "smoke",
        "burning",
        "آگ لگنے",
        "آگ لگ گئی",
        "آگ لگتا",
        "آگ کا واقعہ",
        "آتشزدگی",
        "آگ",
        "aag lagne",
        "aag lag gai",
        "aag ka waqia",
        "aag",
    ],

    "Damage & Destruction": [
        "property damage",
        "building damage",
        "severe damage",
        "heavy damage",
        "damaged",
        "damage occurred",
        "damage was caused",
        "destroyed",
        "destruction",
        "نقصان",
        "شدید نقصان",
        "عمارت کو نقصان",
        "مالی نقصان",
        "تباہی",
        "damage",
        "nuksan",
        "shadeed nuksan",
    ],

    "Public Safety & Emergency": [
        "emergency",
        "emergency situation",
        "emergency response",
        "rescue",
        "rescue operation",
        "evacuation",
        "evacuated",
        "safety",
        "danger",
        "dangerous",
        "خطرہ",
        "ہنگامی صورتحال",
        "ہنگامی",
        "ریسکیو",
        "بچاؤ",
        "محفوظ",
        "خطرناک",
        "khatra",
        "hungami",
        "rescue",
    ],

    "Hospital & Medical Facilities": [
        "neonatal intensive care",
        "neonatal intensive care unit",
        "intensive care unit",
        "child ward",
        "children ward",
        "gynecology ward",
        "medical ward",
        "hospital ward",
        "hospital building",
        "hospital floor",
        "icu",
        "nicu",
        "نوزائیدہ بچوں",
        "بچوں کا وارڈ",
        "چائلڈ وارڈ",
        "گائنی وارڈ",
        "ہسپتال کا وارڈ",
        "ہسپتال کی عمارت",
        "ہسپتال کی منزل",
        "nauzaida bachon",
        "bachon ka ward",
        "hospital ward",
    ],

    "Artificial Intelligence": [
        "learn from data",
        "learns from data",
        "learning from data",
        "make predictions",
        "make prediction",
        "make decisions",
        "make a decision",
        "intelligent systems",
        "intelligent system",
        "automated decision",
        "automated decisions",
    ],

    "Machine Learning": [
        "learn from data",
        "learns from data",
        "learning from data",
        "trained on data",
        "training on data",
        "training data",
        "make predictions",
        "make prediction",
        "predict outcomes",
        "predict outcome",
        "patterns in data",
    
        "data se train",
        "data se seekh",
        "data se sikh",
        "machine ko data se train",
        "model ko data se train",
        "prediction kar",
        "predictions kar",
    ],

    "Data Science": [
        "analyze data",
        "analyse data",
        "analyzing data",
        "analysing data",
        "data-driven decisions",
        "data driven decisions",
        "find insights from data",
        "extract insights from data",
    ],

    "Natural Language Processing": [
        "understand human language",
        "understanding human language",
        "process human language",
        "process natural language",
        "understand language",
        "convert speech to text",
        "speech into text",
    ],

    "Computer Vision": [
        "understand images",
        "understand video",
        "analyze images",
        "analyse images",
        "detect objects",
        "detect faces",
        "recognize faces",
        "recognise faces",
    ],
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

    replacements = {
        "multi - modeling": "multimodal modeling",
        "multi- modeling": "multimodal modeling",
        "multi -modeling": "multimodal modeling",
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

        # Common Urdu Whisper spelling variant.
        "معایدہ": "معاہدہ",
    }

    lowered = text.lower()

    for old, new in replacements.items():
        lowered = lowered.replace(old, new)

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
        use Unicode substring matching.
    """

    phrase = phrase.lower().strip()

    if not phrase:
        return False

    # Use Unicode-aware token boundaries for every language.
    #
    # Python's \w is Unicode-aware, so this prevents short Urdu
    # words from matching inside unrelated longer words.
    #
    # Example:
    #     آگ   must NOT match   آگے
    #
    # Multi-word Urdu phrases still match normally.
    escaped = re.escape(phrase)

    return bool(
        re.search(
            rf"(?<!\w){escaped}(?!\w)",
            text,
        )
    )


def _count_matches(
    text: str,
    phrases: List[str],
) -> Tuple[int, List[str]]:
    """
    Count unique matching phrases.

    Duplicate phrases must not artificially increase confidence.
    """

    matched = []

    # Remove duplicates while preserving original order.
    unique_phrases = list(dict.fromkeys(phrases))

    for phrase in unique_phrases:
        if _phrase_match(text, phrase):
            matched.append(phrase)

    return len(matched), matched


# ---------------------------------------------------------------------
# Topic scoring
# ---------------------------------------------------------------------

def _score_topic(
    text: str,
    strong: List[str],
    support: List[str],
    context: List[str] | None = None,
) -> Tuple[float, List[str], List[str]]:
    """
    Calculate deterministic topic confidence.

    Evidence levels:
        1. Strong explicit topic terms
        2. Contextual semantic patterns
        3. Multiple supporting terms

    Returns:
        confidence,
        strong_matches,
        support/context matches
    """

    strong_count, strong_matches = _count_matches(
        text,
        strong,
    )

    support_count, support_matches = _count_matches(
        text,
        support,
    )

    context_matches = []

    if context:
        _, context_matches = _count_matches(
            text,
            context,
        )

    context_count = len(context_matches)

    # ---------------------------------------------------------------
    # Strong evidence
    # ---------------------------------------------------------------

    if strong_count > 0:

        confidence = 0.75

        # Multiple strong terms increase confidence.
        confidence += min(
            0.21,
            (strong_count - 1) * 0.07,
        )

        # Supporting terms provide additional evidence.
        confidence += min(
            0.15,
            support_count * 0.025,
        )

        # Contextual patterns provide additional evidence.
        confidence += min(
            0.10,
            context_count * 0.04,
        )

    # ---------------------------------------------------------------
    # Contextual semantic evidence
    # ---------------------------------------------------------------

    elif context_count > 0:

        confidence = 0.55

        confidence += min(
            0.20,
            (context_count - 1) * 0.06,
        )

        confidence += min(
            0.15,
            support_count * 0.025,
        )

    # ---------------------------------------------------------------
    # Support-only evidence
    # ---------------------------------------------------------------

    elif support_count >= 2:

        confidence = 0.40

        confidence += min(
            0.20,
            (support_count - 2) * 0.05,
        )

    else:
        return 0.0, [], []

    confidence = min(
        0.99,
        round(confidence, 2),
    )

    # Keep context evidence together with support evidence
    # for the caller's internal ranking.
    combined_support = list(
        dict.fromkeys(
            support_matches + context_matches
        )
    )

    return (
        confidence,
        strong_matches,
        combined_support,
    )


# ---------------------------------------------------------------------
# Semantic topic embeddings & hybrid detection
# ---------------------------------------------------------------------

SEMANTIC_TOPIC_PROTOTYPES: Dict[str, str] = {
    "Artificial Intelligence": (
        "artificial intelligence intelligent systems autonomous cognitive agents reasoning and AI capabilities"
    ),
    "Machine Learning": (
        "machine learning algorithms training predictive models patterns in data supervised learning predictions"
    ),
    "Deep Learning": (
        "deep learning neural networks training convolutional architecture layers backpropagation representations"
    ),
    "Multimodal AI": (
        "multimodal AI combining vision speech audio text video processing multiple sensory modalities"
    ),
    "Computer Vision": (
        "computer vision image recognition object detection model learns representations from images and video"
    ),
    "Natural Language Processing": (
        "natural language processing understanding human language text processing speech to text translation"
    ),
    "Data Science": (
        "data science analyzing data statistics insights data-driven decisions metrics and datasets"
    ),
    "Python Programming": (
        "python programming language coding scripts software development libraries numpy pandas"
    ),
    "Video Analysis": (
        "video analysis processing video frames temporal streaming clips multimedia video understanding"
    ),
    "Healthcare": (
        "healthcare medical hospital patient diagnosis clinical care doctor nurse disease treatment incubator وارڈ مریض ہسپتال"
    ),
    "Fire & Emergency": (
        "fire incident emergency smoke flames blaze burning disaster rescue response آگ کا واقعہ آتشزدگی"
    ),
    "Damage & Destruction": (
        "property damage severe damage building destroyed destruction heavy loss collapse شدید نقصان تباہی"
    ),
    "Public Safety & Emergency": (
        "public safety emergency rescue operation evacuation hazard danger warning ہنگامی صورتحال ریسکیو بچاؤ"
    ),
    "Hospital & Medical Facilities": (
        "hospital building medical ward neonatal intensive care unit icu nicu child ward clinic طبی سہولیات وارڈ"
    ),
    "Film & Cinema": (
        "film cinema movie screening actor actress film industry feature film directing cinematic فلم مووی"
    ),
    "Interviews & Conversations": (
        "interview conversation asking questions discussion feedback dialogue talking press interview بات چیت سوالات"
    ),
    "Public Opinion & Audience Reception": (
        "public opinion audience feedback viewers reaction people loved or criticized response عوامی ردعمل لوگوں کی رائے"
    ),
    "Relationships & Family": (
        "relationships family love marriage husband wife parents relatives domestic couple خاندان رشتہ داری"
    ),
    "Social Issues & Inclusion": (
        "social issues inclusion tolerance acceptance diversity entitled to opinion progressive social change رواداری معاشرہ"
    ),
    "Acting & Performance": (
        "acting performance playing character role talent dramatic portrayal screen performance کردار نبھایا اداکاری"
    ),
    "Emotions & Personal Experience": (
        "emotions personal feelings psychological experience feeling happy sad angry surprised journey جذبات احساسات"
    ),
}


# ---------------------------------------------------------------------
# Broad geopolitical / international-affairs taxonomy
# ---------------------------------------------------------------------
#
# These categories are intentionally broad. Country names alone are not
# treated as topic evidence; the detector requires political, military,
# conflict, sovereignty, policy, or agreement context.

TOPIC_RULES.update({

    "Geopolitics & International Relations": {
        "strong": [
            "geopolitics",
            "geopolitical",
            "international relations",
            "foreign policy",
            "state sovereignty",
            "national sovereignty",
            "nato",
            "نیٹو",
            "بین الاقوامی تعلقات",
            "خارجہ پالیسی",
            "خودمختاری",
        ],
        "support": [
            "sovereignty",
            "states",
            "state",
            "alliance",
            "alliances",
            "international",
            "foreign",
            "ریاست",
            "ریاستیں",
            "ملک",
            "ممالک",
            "اتحاد",
            "سوبرینٹی",
        ],
    },

    "Military & Defense": {
        "strong": [
            "military",
            "military force",
            "joint military force",
            "armed forces",
            "defense",
            "defence",
            "defense agreement",
            "defence agreement",
            "military alliance",
            "army",
            "ملٹری",
            "ملٹری فورس",
            "آرمی",
            "فوج",
            "فوجی اتحاد",
            "دفاع",
            "دفاعی معاہدہ",
        ],
        "support": [
            "security",
            "border security",
            "defensive",
            "defence pact",
            "defense pact",
            "دفاعی",
            "تحفظ",
            "سرحد",
            "باؤنڈری",
        ],
    },

    "Conflict & Warfare": {
        "strong": [
            "war",
            "warfare",
            "armed conflict",
            "military attack",
            "bombing",
            "bombardment",
            "invasion",
            "جنگ",
            "مسلح تنازع",
            "فوجی حملہ",
            "بمباری",
            "بومبارڈ",
            "حملہ",
        ],
        "support": [
            "bombed",
            "bombard",
            "bombarded",
            "attack",
            "attacked",
            "invade",
            "invaded",
            "destruction",
            "بومبارڈ",
            "تباہ",
            "دراندازی",
        ],
    },

    "Diplomacy & Agreements": {
        "strong": [
            "diplomacy",
            "diplomatic agreement",
            "bilateral agreement",
            "defense agreement",
            "defence agreement",
            "peace agreement",
            "treaty",
            "سفارتکاری",
            "سفارتی معاہدہ",
            "دفاعی معاہدہ",
            "معاہدہ",
        ],
        "support": [
            "agreement",
            "agreements",
            "parties",
            "bilateral",
            "treaty",
            "signing",
            "signed",
            "پارٹیز",
            "فریق",
            "فریقین",
            "اگریمنٹ",
            "معایدہ",
        ],
    },
})


CONTEXT_PATTERNS.update({

    "Geopolitics & International Relations": [
        "foreign policy",
        "international relations",
        "state sovereignty",
        "national sovereignty",
        "military alliance",
        "political alliance",
        "بین الاقوامی تعلقات",
        "خارجہ پالیسی",
        "ریاستی خودمختاری",
        "فوجی اتحاد",
    ],

    "Military & Defense": [
        "joint military force",
        "military alliance",
        "armed forces",
        "defense agreement",
        "defence agreement",
        "defense pact",
        "دفاعی معاہدہ",
        "فوجی اتحاد",
        "مشترکہ فوج",
        "ملٹری فورس",
    ],

    "Conflict & Warfare": [
        "armed conflict",
        "military attack",
        "countries were bombed",
        "countries were bombarded",
        "فوجی حملہ",
        "مسلح تنازع",
        "بمباری کی",
    ],

    "Diplomacy & Agreements": [
        "agreement between",
        "agreement among",
        "signed an agreement",
        "bilateral agreement",
        "defense agreement",
        "defence agreement",
        "معاہدہ ہوا",
        "معاہدہ طے",
        "دفاعی معاہدہ",
    ],
})


SEMANTIC_TOPIC_PROTOTYPES.update({

    "Geopolitics & International Relations": (
        "geopolitics international relations foreign policy state sovereignty "
        "international alliances relations between countries political power "
        "NATO geopolitical strategy بین الاقوامی تعلقات خارجہ پالیسی "
        "خودمختاری ریاستیں ممالک نیٹو"
    ),

    "Military & Defense": (
        "military defense armed forces army national security military alliance "
        "joint military force defense agreement protection of borders "
        "فوج دفاع فوجی اتحاد دفاعی معاہدہ ملٹری فورس آرمی"
    ),

    "Conflict & Warfare": (
        "war warfare armed conflict military attack invasion bombing bombardment "
        "countries attacked destruction conflict جنگ فوجی حملہ بمباری "
        "دراندازی بومبارڈ"
    ),

    "Diplomacy & Agreements": (
        "diplomacy international agreements treaties bilateral relations "
        "agreement between states diplomatic negotiations defense agreement "
        "سفارتکاری معاہدہ فریقین دفاعی معاہدہ"
    ),
})


_semantic_matcher = None


class SemanticTopicMatcher:
    """
    Lightweight CPU-friendly semantic topic matcher using MiniLM.
    Computes cosine similarity between input speech and topic concept prototypes.
    """

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.topic_names: List[str] = []
        self.prototype_embeddings = None
        self._initialized = False

    def initialize(self) -> bool:
        if self._initialized:
            return True

        try:
            import torch
            import torch.nn.functional as F
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.eval()

            self.topic_names = list(SEMANTIC_TOPIC_PROTOTYPES.keys())
            prototype_texts = [
                SEMANTIC_TOPIC_PROTOTYPES[name]
                for name in self.topic_names
            ]

            inp = self.tokenizer(
                prototype_texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                out = self.model(**inp)
                mask = (
                    inp["attention_mask"]
                    .unsqueeze(-1)
                    .expand(out.last_hidden_state.size())
                    .float()
                )
                sum_emb = torch.sum(out.last_hidden_state * mask, 1)
                sum_mask = torch.clamp(mask.sum(1), min=1e-9)
                self.prototype_embeddings = F.normalize(
                    sum_emb / sum_mask, p=2, dim=1
                )

            self._initialized = True
            return True

        except Exception as exc:
            print(f"[TOPICS] Semantic matcher initialization skipped: {exc}")
            self._initialized = False
            return False

    def match(self, text: str) -> Dict[str, float]:
        """
        Compute similarity scores for text against all topic prototypes.
        """
        if not self.initialize() or self.prototype_embeddings is None:
            return {}

        import torch
        import torch.nn.functional as F

        try:
            inp = self.tokenizer(
                [text],
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                out = self.model(**inp)
                mask = (
                    inp["attention_mask"]
                    .unsqueeze(-1)
                    .expand(out.last_hidden_state.size())
                    .float()
                )
                sum_emb = torch.sum(out.last_hidden_state * mask, 1)
                sum_mask = torch.clamp(mask.sum(1), min=1e-9)
                text_emb = F.normalize(sum_emb / sum_mask, p=2, dim=1)

                sims = torch.mm(text_emb, self.prototype_embeddings.T)[0]

            return {
                topic: round(float(sims[idx].item()), 4)
                for idx, topic in enumerate(self.topic_names)
            }
        except Exception as exc:
            print(f"[TOPICS] Semantic inference error: {exc}")
            return {}


def get_semantic_matcher() -> SemanticTopicMatcher:
    global _semantic_matcher
    if _semantic_matcher is None:
        _semantic_matcher = SemanticTopicMatcher()
    return _semantic_matcher


# Public API
# ---------------------------------------------------------------------

def identify_topics(
    text: str,
    max_topics: int = 3,
) -> List[Dict]:
    """
    Identify the most relevant topics in a text segment using hybrid
    keyword rules + semantic embedding similarity.

    Detection uses:
        1. Strong explicit topic evidence
        2. Contextual semantic patterns
        3. Support keyword evidence
        4. Sentence embedding semantic similarity
    """

    normalized = normalize_text(text)

    if not normalized:
        return []

    tokens = normalized.split()
    is_informative_length = len(tokens) >= 3

    candidates = []

    # ---------------------------------------------------------------
    # 1. Deterministic Rule Matching
    # ---------------------------------------------------------------

    all_topic_names = list(
        dict.fromkeys(
            list(TOPIC_RULES.keys())
            + list(CONTEXT_PATTERNS.keys())
            + list(SEMANTIC_TOPIC_PROTOTYPES.keys())
        )
    )

    rule_candidates: Dict[str, Dict] = {}

    for topic in all_topic_names:
        rules = TOPIC_RULES.get(topic, {})
        confidence, strong_matches, support_matches = _score_topic(
            normalized,
            rules.get("strong", []),
            rules.get("support", []),
        )

        context_phrases = CONTEXT_PATTERNS.get(topic, [])
        context_count, context_matches = _count_matches(
            normalized,
            context_phrases,
        )

        if context_count > 0:
            contextual_confidence = (
                0.68 + min(0.12, (context_count - 1) * 0.04)
            )
            contextual_confidence = min(
                0.80, round(contextual_confidence, 2)
            )

            if confidence <= 0:
                confidence = contextual_confidence
            else:
                confidence = max(confidence, contextual_confidence)

        if confidence > 0:
            rule_candidates[topic] = {
                "topic": topic,
                "confidence": confidence,
                "_strong": strong_matches,
                "_support": support_matches,
                "_context": context_matches,
                "_source": "rules",
            }

    # ---------------------------------------------------------------
    # 2. Semantic Similarity Matching
    # ---------------------------------------------------------------

    semantic_scores: Dict[str, float] = {}

    if is_informative_length:
        try:
            matcher = get_semantic_matcher()
            semantic_scores = matcher.match(normalized)
        except Exception:
            semantic_scores = {}

    # ---------------------------------------------------------------
    # 3. Hybrid Merge (Rules + Semantic Similarity)
    # ---------------------------------------------------------------

    # ---------------------------------------------------------------
    # Semantic decision policy
    # ---------------------------------------------------------------
    #
    # The multilingual MiniLM similarities are semantic-ranking
    # evidence, not calibrated probabilities.
    #
    # A topic can be introduced by semantic evidence only when:
    #
    #   1. its similarity clears an absolute minimum, and
    #   2. it remains close to the strongest semantic topic.
    #
    # The relative margin prevents weak but broadly related topics
    # from being emitted simply because their similarity is positive.
    #
    # These are prototype heuristics and must later be validated
    # against labelled topic ground truth.

    SEMANTIC_DIRECT_THRESHOLD = 0.40
    SEMANTIC_TOP_MARGIN = 0.11
    SEMANTIC_RULE_SUPPORT_THRESHOLD = 0.30

    # Event-specific topics describe concrete incidents rather than
    # broad subject similarity. They therefore require explicit
    # rule/context evidence and cannot be introduced by embeddings alone.
    SEMANTIC_RULE_REQUIRED_TOPICS = {
        "Conflict & Warfare",
        "Geopolitics & International Relations",
    }

    best_semantic_score = max(
        semantic_scores.values(),
        default=0.0,
    )

    for topic in all_topic_names:

        rule_data = rule_candidates.get(topic)
        sem_sim = semantic_scores.get(topic, 0.0)

        rule_conf = (
            rule_data["confidence"]
            if rule_data
            else 0.0
        )

        strong_matches = (
            rule_data["_strong"]
            if rule_data
            else []
        )

        support_matches = (
            rule_data["_support"]
            if rule_data
            else []
        )

        context_matches = (
            rule_data["_context"]
            if rule_data
            else []
        )

        semantic_is_relevant = (
            is_informative_length
            and sem_sim >= SEMANTIC_DIRECT_THRESHOLD
            and (
                best_semantic_score - sem_sim
                <= SEMANTIC_TOP_MARGIN
            )
        )

        # -----------------------------------------------------------
        # Case A: deterministic rule evidence exists
        # -----------------------------------------------------------
        #
        # Rules remain authoritative because they are explicit and
        # explainable. Semantic agreement can provide only a small
        # supporting boost.

        if rule_conf > 0:

            combined_conf = rule_conf

            if (
                semantic_is_relevant
                and sem_sim
                >= SEMANTIC_RULE_SUPPORT_THRESHOLD
            ):
                # Convert semantic similarity into the same bounded
                # heuristic scale used for semantic-only candidates.
                #
                # When deterministic and semantic evidence agree,
                # keep the stronger evidence instead of applying only
                # a tiny fixed bonus.
                semantic_conf = (
                    0.55
                    + (
                        sem_sim
                        - SEMANTIC_DIRECT_THRESHOLD
                    )
                    * 0.75
                )

                semantic_conf = round(
                    min(
                        0.82,
                        max(
                            0.55,
                            semantic_conf,
                        ),
                    ),
                    2,
                )

                combined_conf = max(
                    rule_conf,
                    semantic_conf,
                )

                # Strong or contextual deterministic evidence adds
                # a small corroboration bonus.
                if strong_matches or context_matches:
                    combined_conf = min(
                        0.99,
                        round(
                            combined_conf + 0.03,
                            2,
                        ),
                    )

            candidates.append({
                "topic": topic,
                "confidence": combined_conf,
                "_strong": strong_matches,
                "_support": support_matches,
                "_context": context_matches,
                "_semantic_sim": sem_sim,
            })

        # -----------------------------------------------------------
        # Case B: semantic-only conceptual detection
        # -----------------------------------------------------------

        elif (
            semantic_is_relevant
            and topic not in SEMANTIC_RULE_REQUIRED_TOPICS
        ):

            # Convert semantic ranking evidence into a bounded
            # heuristic topic confidence.
            #
            # This is NOT a calibrated probability.

            sem_conf = (
                0.55
                + (
                    sem_sim
                    - SEMANTIC_DIRECT_THRESHOLD
                )
                * 0.75
            )

            sem_conf = round(
                min(
                    0.82,
                    max(
                        0.55,
                        sem_conf,
                    ),
                ),
                2,
            )

            candidates.append({
                "topic": topic,
                "confidence": sem_conf,
                "_strong": [],
                "_support": [
                    f"semantic_similarity:{sem_sim:.2f}"
                ],
                "_context": [],
                "_semantic_sim": sem_sim,
            })

    # ---------------------------------------------------------------
    # Contextual boosts
    # ---------------------------------------------------------------

    topic_names = {
        item["topic"]
        for item in candidates
    }

    # Film + audience reception
    if (
        "Film & Cinema" in topic_names
        and "Public Opinion & Audience Reception" in topic_names
    ):
        for item in candidates:
            if item["topic"] == "Public Opinion & Audience Reception":
                item["confidence"] = min(
                    0.99,
                    round(item["confidence"] + 0.03, 2),
                )

    # Film + acting
    if (
        "Film & Cinema" in topic_names
        and "Acting & Performance" in topic_names
    ):
        for item in candidates:
            if item["topic"] == "Acting & Performance":
                item["confidence"] = min(
                    0.99,
                    round(item["confidence"] + 0.03, 2),
                )

    # Interview + audience feedback
    if (
        "Interviews & Conversations" in topic_names
        and "Public Opinion & Audience Reception" in topic_names
    ):
        for item in candidates:
            if item["topic"] == "Public Opinion & Audience Reception":
                item["confidence"] = min(
                    0.99,
                    round(item["confidence"] + 0.03, 2),
                )

    # Relationships + social inclusion
    if (
        "Relationships & Family" in topic_names
        and "Social Issues & Inclusion" in topic_names
    ):
        for item in candidates:
            if item["topic"] == "Social Issues & Inclusion":
                item["confidence"] = min(
                    0.99,
                    round(item["confidence"] + 0.03, 2),
                )

    # ---------------------------------------------------------------
    # Sort candidates
    # ---------------------------------------------------------------

    candidates.sort(
        key=lambda x: (
            x["confidence"],
            len(x["_strong"]),
            x.get("_semantic_sim", 0.0),
            len(x["_context"]),
            len(x["_support"]),
        ),
        reverse=True,
    )

    # ---------------------------------------------------------------
    # Public output
    # ---------------------------------------------------------------

    results = []
    seen = set()

    for item in candidates:
        name = item["topic"]
        if name in seen:
            continue
        seen.add(name)

        results.append(
            TopicResult(
                topic=name,
                confidence=round(float(item["confidence"]), 2),
            )
        )
        if len(results) >= max_topics:
            break

    return results


# ---------------------------------------------------------------------
# Compatibility aliases
# ---------------------------------------------------------------------

def detect_topics(
    text: str,
    max_topics: int = 3,
) -> List[Dict]:
    """
    Backward-compatible alias.
    """

    return identify_topics(
        text,
        max_topics=max_topics,
    )


def get_topics(
    text: str,
    max_topics: int = 3,
) -> List[Dict]:
    """
    Backward-compatible alias.
    """

    return identify_topics(
        text,
        max_topics=max_topics,
    )


# ---------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------

def _cli_test() -> None:

    examples = [

        # ============================================================
        # CURRENT VIDEO / MEDIA
        # ============================================================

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
            "What will the reaction be, what will people think and all "
            "of that."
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

        # ============================================================
        # DATA / AI
        # ============================================================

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

        # ============================================================
        # CONTEXTUAL SEMANTIC TESTS
        # ============================================================

        (
            "intelligence it allows computer to learn from data and "
            "make predictions"
        ),

        (
            "Artificial intelligence is becoming very important in "
            "today's world."
        ),

        (
            "why it is important, and how machine learning is related "
            "to artificial intelligence."
        ),

        (
            "it allows computers to learn from data and make decisions"
        ),

        (
            "the system was trained on data to predict outcomes"
        ),

        (
            "we analyze data and find insights from data"
        ),

        (
            "the system can detect faces and recognize faces"
        ),

        (
            "the model can convert speech to text"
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
