from dataclasses import dataclass, field
from typing import List, Optional


# ============================================================
# FACE RESULT
# ============================================================

@dataclass
class FaceResult:
    """
    Result of face detection / recognition.

    person_id:
        Identifier returned by the face-recognition system.
        Use "unknown" when the person cannot be identified.

    confidence:
        Recognition/detection confidence in the range [0, 1].
    """

    person_id: str
    confidence: float


# ============================================================
# WORD TIMESTAMP
# ============================================================

@dataclass
class WordTimestamp:
    """
    Word-level speech timing.
    """

    word: str
    start_time: float
    end_time: float


# ============================================================
# SPEECH RESULT
# ============================================================

@dataclass
class SpeechResult:
    """
    Speech/transcription belonging to one temporal event.

    language:
        ISO language code detected by Whisper.
        Examples:
            "en" = English
            "ur" = Urdu

    language_probability:
        Whisper's confidence in the detected language.
    """

    text: str
    start_time: float
    end_time: float

    language: str = "unknown"

    language_probability: float = 0.0

    words: List[WordTimestamp] = field(
        default_factory=list
    )


# ============================================================
# SENTIMENT RESULT
# ============================================================

@dataclass
class SentimentResult:
    """
    Sentiment prediction.
    """

    label: str
    confidence: float


# ============================================================
# TOPIC RESULT
# ============================================================

@dataclass
class TopicResult:
    """
    Detected topic and confidence.
    """

    topic: str
    confidence: float

    def __getitem__(self, key):
        if key == "topic":
            return self.topic
        elif key == "confidence":
            return self.confidence
        raise KeyError(key)

    def get(self, key, default=None):
        if key == "topic":
            return self.topic
        elif key == "confidence":
            return self.confidence
        return default


# ============================================================
# SUMMARY RESULT
# ============================================================

@dataclass
class SummaryResult:
    """
    Extractive event-level summary.
    """

    text: str


# ============================================================
# MODALITY STATUS
# ============================================================

@dataclass
class ModalityStatus:
    """
    Indicates which modalities contain usable information.
    """

    vision: bool = False
    speech: bool = False
    sentiment: bool = False
    topics: bool = False
    summary: bool = False


# ============================================================
# FUSION RESULT
# ============================================================

@dataclass
class FusionResult:
    """
    Final multimodal fusion result.
    """

    fusion_confidence: float
    dominant_modality: str
    interpretation: str


# ============================================================
# MULTIMODAL EVENT
# ============================================================

@dataclass
class MultimodalEvent:
    """
    Complete multimodal representation of one temporal event.
    """

    event_id: int
    video_id: str

    timestamp: float = 0.0
    start_time: float = 0.0
    end_time: float = 0.0

    faces: List[FaceResult] = field(
        default_factory=list
    )

    speech: Optional[SpeechResult] = None

    sentiment: Optional[SentimentResult] = None

    topics: List[TopicResult] = field(
        default_factory=list
    )

    summary: Optional[SummaryResult] = None

    modalities: ModalityStatus = field(
        default_factory=ModalityStatus
    )

    fusion: Optional[FusionResult] = None