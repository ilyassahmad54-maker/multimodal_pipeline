from typing import List, Optional

from schemas import (
    FaceResult,
    SpeechResult,
    SentimentResult,
    TopicResult,
    SummaryResult,
    ModalityStatus,
    FusionResult,
    MultimodalEvent,
)


# ============================================================
# SAFE HELPERS
# ============================================================

def _safe_confidence(value, default=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default

    return max(0.0, min(1.0, value))


# ============================================================
# SYNCHRONIZE EVENT
# ============================================================

def synchronize_event(
    event_id: int,
    video_id: str,
    start_time: float,
    end_time: float,
    faces: List[FaceResult],
    speech: Optional[SpeechResult] = None,
    sentiment: Optional[SentimentResult] = None,
    topics: Optional[List[TopicResult]] = None,
    summary: Optional[SummaryResult] = None,
):
    """
    Construct one synchronized multimodal event.

    All modalities belong to the same temporal interval.
    """

    faces = faces or []
    topics = topics or []

    modalities = ModalityStatus(
        vision=len(faces) > 0,

        speech=(
            speech is not None
            and bool(
                (speech.text or "").strip()
            )
        ),

        sentiment=sentiment is not None,

        topics=len(topics) > 0,

        summary=(
            summary is not None
            and bool(
                (summary.text or "").strip()
            )
        ),
    )

    fusion = build_fusion(
        faces=faces,
        speech=speech,
        sentiment=sentiment,
        topics=topics,
        summary=summary,
        modalities=modalities,
    )

    return MultimodalEvent(
        event_id=event_id,
        video_id=video_id,
        timestamp=start_time,
        start_time=start_time,
        end_time=end_time,
        faces=faces,
        speech=speech,
        sentiment=sentiment,
        topics=topics,
        summary=summary,
        modalities=modalities,
        fusion=fusion,
    )


# ============================================================
# FUSION
# ============================================================

def build_fusion(
    faces,
    speech,
    sentiment,
    topics,
    summary,
    modalities,
):
    """
    Deterministic and explainable multimodal fusion.

    This is a rule-based fusion layer, not a learned
    neural multimodal model.

    The fusion score represents the strength of the
    available evidence, not a calibrated probability.
    """

    # ========================================================
    # EVIDENCE
    # ========================================================

    evidence = {}

    # --------------------------------------------------------
    # Vision
    # --------------------------------------------------------

    if modalities.vision and faces:

        face_confidences = [
            _safe_confidence(
                getattr(
                    face,
                    "confidence",
                    0.0,
                )
            )
            for face in faces
        ]

        if face_confidences:
            evidence["vision"] = max(
                face_confidences
            )

    # --------------------------------------------------------
    # Speech
    # --------------------------------------------------------

    if modalities.speech and speech is not None:

        speech_text = (
            getattr(
                speech,
                "text",
                "",
            )
            or ""
        ).strip()

        if speech_text:

            # Speech availability is strong evidence,
            # but it is not treated as a model confidence.
            #
            # A slightly lower value than 1.0 prevents
            # speech presence from falsely implying certainty.
            evidence["speech"] = 0.90

    # --------------------------------------------------------
    # Sentiment
    # --------------------------------------------------------

    if modalities.sentiment and sentiment is not None:

        evidence["sentiment"] = _safe_confidence(
            getattr(
                sentiment,
                "confidence",
                0.0,
            )
        )

    # --------------------------------------------------------
    # Topics
    # --------------------------------------------------------

    if modalities.topics and topics:

        topic_scores = [
            _safe_confidence(
                topic.get("confidence", 0.0)
                if isinstance(topic, dict)
                else getattr(
                    topic,
                    "confidence",
                    0.0,
                )
            )
            for topic in topics
        ]

        if topic_scores:

            evidence["topics"] = max(
                topic_scores
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    if modalities.summary and summary is not None:

        summary_text = (
            getattr(
                summary,
                "text",
                "",
            )
            or ""
        ).strip()

        if summary_text:

            # Summary is supporting evidence.
            # It does not have an independent model confidence
            # in the current implementation.
            evidence["summary"] = 0.70

    # ========================================================
    # NO EVIDENCE
    # ========================================================

    if not evidence:

        return FusionResult(
            fusion_confidence=0.0,
            dominant_modality="none",
            interpretation=(
                "No usable multimodal evidence "
                "was available for this event."
            ),
        )

    # ========================================================
    # DOMINANT MODALITY
    # ========================================================

    # Speech, topics and sentiment contain semantic information.
    # Vision mainly provides contextual evidence that a person
    # is present. Therefore semantic modalities receive priority
    # when their evidence is comparable to vision.

    semantic_modalities = {
        "speech",
        "sentiment",
        "topics",
        "summary",
    }

    semantic_candidates = {
        name: score
        for name, score in evidence.items()
        if name in semantic_modalities
    }

    if semantic_candidates:

        dominant_modality = max(
            semantic_candidates,
            key=semantic_candidates.get,
        )

        # Speech is the primary semantic source.
        # If speech is close to the strongest semantic modality,
        # prefer speech rather than allowing a secondary classifier
        # to dominate the event.
        if "speech" in semantic_candidates:

            speech_score = semantic_candidates["speech"]

            strongest_score = max(
                semantic_candidates.values()
            )

            if strongest_score - speech_score <= 0.08:
                dominant_modality = "speech"

    else:

        dominant_modality = max(
            evidence,
            key=evidence.get,
        )

    # ========================================================
    # WEIGHTED FUSION
    # ========================================================

    # These weights describe the role of each modality in the
    # current rule-based system.
    #
    # Speech:
    #   Main source of semantic content.
    #
    # Sentiment:
    #   Model confidence about emotional polarity.
    #
    # Topics:
    #   Model confidence about semantic topic.
    #
    # Vision:
    #   Contextual visual evidence.
    #
    # Summary:
    #   Supporting textual evidence.

    weights = {
        "vision": 0.10,
        "speech": 0.35,
        "sentiment": 0.20,
        "topics": 0.30,
        "summary": 0.05,
    }

    weighted_sum = 0.0
    total_weight = 0.0

    for modality, confidence in evidence.items():

        weight = weights.get(
            modality,
            0.0,
        )

        weighted_sum += (
            confidence * weight
        )

        total_weight += weight

    if total_weight > 0:

        fusion_confidence = (
            weighted_sum
            / total_weight
        )

    else:

        fusion_confidence = 0.0

    # --------------------------------------------------------
    # Small multimodal coverage bonus
    # --------------------------------------------------------

    # This rewards having several independent modalities,
    # but cannot increase the score by more than 0.05.

    if len(evidence) >= 4:

        coverage_bonus = 0.05

    elif len(evidence) == 3:

        coverage_bonus = 0.03

    elif len(evidence) == 2:

        coverage_bonus = 0.01

    else:

        coverage_bonus = 0.0

    fusion_confidence = min(
        1.0,
        fusion_confidence + coverage_bonus,
    )

    # ========================================================
    # INTERPRETATION
    # ========================================================

    parts = []

    # --------------------------------------------------------
    # Vision
    # --------------------------------------------------------

    if modalities.vision:

        if len(faces) == 1:

            face_confidence = _safe_confidence(
                getattr(
                    faces[0],
                    "confidence",
                    0.0,
                )
            )

            parts.append(
                "One face is present "
                f"(detection confidence "
                f"{face_confidence:.2f})."
            )

        else:

            parts.append(
                f"{len(faces)} faces are present."
            )

    # --------------------------------------------------------
    # Speech
    # --------------------------------------------------------

    if modalities.speech and speech is not None:

        text = (
            getattr(
                speech,
                "text",
                "",
            )
            or ""
        ).strip()

        if text:

            parts.append(
                f'Speech: "{text}"'
            )

    # --------------------------------------------------------
    # Sentiment
    # --------------------------------------------------------

    if modalities.sentiment and sentiment is not None:

        label = getattr(
            sentiment,
            "label",
            "unknown",
        )

        confidence = _safe_confidence(
            getattr(
                sentiment,
                "confidence",
                0.0,
            )
        )

        parts.append(
            f"Sentiment: {label} "
            f"({confidence:.2f} model confidence)."
        )

    # --------------------------------------------------------
    # Topics
    # --------------------------------------------------------

    if modalities.topics:

        topic_names = [
            str(
                getattr(
                    topic,
                    "topic",
                    "",
                )
            )
            for topic in topics
            if getattr(
                topic,
                "topic",
                None,
            )
        ]

        if topic_names:

            parts.append(
                "Topics: "
                + ", ".join(topic_names)
                + "."
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    if modalities.summary and summary is not None:

        summary_text = (
            getattr(
                summary,
                "text",
                "",
            )
            or ""
        ).strip()

        if summary_text:

            parts.append(
                f"Summary: {summary_text}"
            )

    # --------------------------------------------------------
    # Fusion explanation
    # --------------------------------------------------------

    parts.append(
        f"Dominant modality: "
        f"{dominant_modality}."
    )

    interpretation = " ".join(parts)

    return FusionResult(
        fusion_confidence=round(
            fusion_confidence,
            4,
        ),
        dominant_modality=dominant_modality,
        interpretation=interpretation,
    )