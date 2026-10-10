import json
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict


MAX_SUMMARY_SENTENCES = 6


# ============================================================
# BASIC HELPERS
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def normalize_token(token):
    token = token.lower().strip()
    token = re.sub(
        r"^[^\w\u0600-\u06FF\u0900-\u097F]+",
        "",
        token,
    )
    token = re.sub(
        r"[^\w\u0600-\u06FF\u0900-\u097F]+$",
        "",
        token,
    )
    return token


# ============================================================
# TRANSCRIPT CLEANING
# ============================================================

def clean_segment_text(text):
    text = normalize_whitespace(text)

    replacements = {
        "multi -model": "multimodal",
        "multi - model": "multimodal",
        "multi model": "multimodal",
    }

    for old, new in replacements.items():
        text = re.sub(
            re.escape(old),
            new,
            text,
            flags=re.IGNORECASE,
        )

    return text


def remove_obvious_internal_duplicates(text):
    """
    Conservative cleanup.

    Removes:
        in in Lahore
        almost almost

    Preserves punctuation-separated repetition:
        What was the feedback? What was the feedback?
        what a film, what a film.
    """

    words = text.split()

    if len(words) < 2:
        return text

    result = []
    i = 0

    while i < len(words):
        current = words[i]

        if i + 1 < len(words):
            next_word = words[i + 1]

            a = normalize_token(current)
            b = normalize_token(next_word)

            if (
                a
                and b
                and a == b
                and not re.search(
                    r"[.!?,;:!?]$",
                    current,
                )
            ):
                result.append(current)
                i += 2
                continue

        result.append(current)
        i += 1

    return normalize_whitespace(" ".join(result))


def repair_segment_boundary(left, right):
    """
    Joins adjacent Whisper segments while preserving natural
    punctuation and removing accidental boundary duplication.
    """

    left = normalize_whitespace(left)
    right = normalize_whitespace(right)

    if not left:
        return right

    if not right:
        return left

    # Whisper occasionally gives:
    # "towards the end"
    # "I came..."
    #
    # Avoid:
    # "endI came"

    if (
        left[-1].isalnum()
        and right[0].isalnum()
    ):
        return left + " " + right

    return left + right


def remove_cross_boundary_duplicate(text):
    """
    Conservative final duplicate cleanup.
    """

    words = text.split()

    if len(words) < 2:
        return text

    result = []

    for word in words:
        if result:
            previous = result[-1]

            # Never remove punctuation-separated repetition.
            if re.search(
                r"[.!?,;:!?]$",
                previous,
            ):
                result.append(word)
                continue

            if (
                normalize_token(previous)
                == normalize_token(word)
            ):
                continue

        result.append(word)

    return normalize_whitespace(" ".join(result))


def build_canonical_transcript(whisper_data):
    segments = whisper_data.get("segments", [])

    if not isinstance(segments, list):
        segments = []

    ordered = []

    for segment in segments:
        if not isinstance(segment, dict):
            continue

        text = clean_segment_text(
            segment.get("text", "")
        )

        if not text:
            continue

        try:
            start = float(
                segment.get(
                    "start",
                    segment.get("start_time", 0.0),
                )
            )
        except (TypeError, ValueError):
            start = 0.0

        try:
            end = float(
                segment.get(
                    "end",
                    segment.get("end_time", start),
                )
            )
        except (TypeError, ValueError):
            end = start

        ordered.append(
            {
                "start": start,
                "end": end,
                "text": text,
            }
        )

    ordered.sort(
        key=lambda x: (
            x["start"],
            x["end"],
        )
    )

    # Clean obvious duplicates inside each Whisper segment.
    for item in ordered:
        item["text"] = remove_obvious_internal_duplicates(
            item["text"]
        )

    # Join segments carefully.
    parts = []

    for item in ordered:
        if not item["text"]:
            continue

        if not parts:
            parts.append(item["text"])
        else:
            parts.append(
                repair_segment_boundary(
                    parts[-1],
                    item["text"],
                )
            )

            # The previous item is already incorporated.
            parts = parts[-1:]

    transcript = (
        parts[0]
        if parts
        else ""
    )

    transcript = remove_cross_boundary_duplicate(
        transcript
    )

    transcript = normalize_whitespace(
        transcript
    )

    # Repair common Whisper concatenation artifacts.
    transcript = re.sub(
        r"([a-zA-Z])([A-Z][a-zA-Z])",
        r"\1 \2",
        transcript,
    )

    return transcript, ordered


# ============================================================
# SENTENCE / SUMMARY HELPERS
# ============================================================

def split_sentences(text):
    text = normalize_whitespace(text)

    if not text:
        return []

    # Whisper punctuation is imperfect, so use punctuation
    # plus a few common conversational boundaries.
    sentences = re.split(
        r"(?<=[.!?])\s+",
        text,
    )

    return [
        normalize_whitespace(x)
        for x in sentences
        if normalize_whitespace(x)
    ]


def score_sentence(sentence):
    lower = sentence.lower()
    words = sentence.split()

    if len(words) < 5:
        return -1.0

    score = min(len(words), 25) * 0.04

    important = [
        "feedback",
        "film",
        "loved",
        "screening",
        "audience",
        "reaction",
        "people",
        "character",
        "role",
        "career",
        "sensitive",
        "team",
        "trust",
        "opinion",
        "story",
        "love",
        "family",
        "intimate",
        "uncomfortable",
        "comfortable",
        "used to",
        "welcoming",
        "wonderful",
        "angry",
        "resolution",
    ]

    for term in important:
        if term in lower:
            score += 0.35

    # Prefer sentences that communicate an actual thought.
    if "?" in sentence:
        score += 0.10

    return score


def build_content_summary(
    transcript,
    events=None,
    topics=None,
    people=None,
    sentiment=None,
):
    """
    Build a coherent video-level summary combining canonical transcript
    salience with multimodal event context.
    """

    sentences = split_sentences(transcript)

    if not sentences:
        # Fallback to event-level visual summary if no speech was present
        if events:
            face_events = sum(bool(e.get("vision", {}).get("faces")) for e in events)
            unique_people = list(people.keys()) if people else []
            if face_events > 0:
                people_str = f" featuring {len(unique_people)} identity ({', '.join(unique_people[:3])})" if unique_people else ""
                return f"Silent video with {face_events}/{len(events)} visual face events{people_str}. No spoken dialogue detected."
            return f"Video of {len(events)} temporal events without detected speech or facial activity."
        return ""

    # If speech exists, score sentences for salience
    scored = []

    for index, sentence in enumerate(sentences):
        score = score_sentence(sentence)

        # Introductory context is useful.
        if index == 0:
            score += 0.30

        scored.append(
            {
                "index": index,
                "sentence": sentence,
                "score": score,
            }
        )

    valid = [
        item
        for item in scored
        if item["score"] >= 0
    ]

    if not valid:
        return " ".join(
            sentences[:MAX_SUMMARY_SENTENCES]
        )

    selected = sorted(
        valid,
        key=lambda x: x["score"],
        reverse=True,
    )[:MAX_SUMMARY_SENTENCES]

    selected.sort(
        key=lambda x: x["index"]
    )

    core_summary = normalize_whitespace(
        " ".join(
            item["sentence"]
            for item in selected
        )
    )

    return core_summary


# ============================================================
# PEOPLE
# ============================================================

def extract_people(events):
    identities = Counter()
    confidences = []

    for event in events:
        vision = event.get("vision", {})

        if not isinstance(vision, dict):
            continue

        faces = vision.get("faces", [])

        if not isinstance(faces, list):
            continue

        for face in faces:
            if not isinstance(face, dict):
                continue

            # Correct events.json schema:
            # person_id
            person_id = face.get("person_id")

            if person_id:
                identities[person_id] += 1

            confidence = face.get(
                "confidence"
            )

            if confidence is not None:
                try:
                    confidences.append(
                        float(confidence)
                    )
                except (
                    TypeError,
                    ValueError,
                ):
                    pass

    average_confidence = (
        sum(confidences)
        / len(confidences)
        if confidences
        else 0.0
    )

    return identities, average_confidence


# ============================================================
# SENTIMENT
# ============================================================

def extract_sentiment(events):
    counter = Counter()

    for event in events:
        sentiment = event.get(
            "sentiment",
            {},
        )

        if not isinstance(sentiment, dict):
            continue

        label = sentiment.get("label")

        if label:
            counter[label] += 1

    total = sum(counter.values())

    distribution = []

    for label, count in counter.most_common():
        percentage = (
            count / total * 100
            if total
            else 0.0
        )

        distribution.append(
            {
                "label": label,
                "count": count,
                "percentage": round(
                    percentage,
                    2,
                ),
            }
        )

    overall = (
        counter.most_common(1)[0][0]
        if counter
        else "unknown"
    )

    return overall, distribution


# ============================================================
# TOPICS
# ============================================================

def extract_event_topics(events):
    topic_data = defaultdict(list)

    for event in events:
        topics = event.get(
            "topics",
            [],
        )

        if not isinstance(topics, list):
            continue

        seen = set()

        for item in topics:
            if not isinstance(item, dict):
                continue

            topic = item.get("topic")

            if not topic or topic in seen:
                continue

            seen.add(topic)

            try:
                confidence = float(
                    item.get(
                        "confidence",
                        0.0,
                    )
                )
            except (
                TypeError,
                ValueError,
            ):
                confidence = 0.0

            topic_data[topic].append(
                confidence
            )

    result = []

    for topic, values in topic_data.items():
        result.append(
            {
                "topic": topic,
                "event_count": len(values),
                "average_confidence": round(
                    sum(values) / len(values),
                    3,
                ),
            }
        )

    result.sort(
        key=lambda x: (
            x["event_count"],
            x["average_confidence"],
        ),
        reverse=True,
    )

    return result


# ============================================================
# FUSION
# ============================================================

def extract_fusion(events):
    confidences = []
    modalities = Counter()

    for event in events:
        fusion = event.get(
            "fusion",
            {},
        )

        if not isinstance(fusion, dict):
            continue

        # Correct events.json schema:
        # fusion_confidence
        confidence = fusion.get(
            "fusion_confidence"
        )

        if confidence is not None:
            try:
                confidences.append(
                    float(confidence)
                )
            except (
                TypeError,
                ValueError,
            ):
                pass

        dominant = fusion.get(
            "dominant_modality"
        )

        if dominant:
            modalities[dominant] += 1

    average_confidence = (
        sum(confidences)
        / len(confidences)
        if confidences
        else 0.0
    )

    dominant = (
        modalities.most_common(1)[0][0]
        if modalities
        else "unknown"
    )

    return average_confidence, dominant


# ============================================================
# MAIN
# ============================================================

def aggregate_video(events_path):
    events_path = Path(events_path)

    events = load_json(events_path)

    if not isinstance(events, list):
        raise ValueError(
            "events.json must contain a list."
        )

    video_id = events_path.parent.name

    # --------------------------------------------------------
    # Canonical Whisper transcript
    # --------------------------------------------------------

    whisper_path = (
        events_path.parent
        / "whisper.json"
    )

    transcript = ""
    whisper_segments = []
    whisper_data = {}

    if whisper_path.exists():
        whisper_data = load_json(
            whisper_path
        )

        (
            transcript,
            whisper_segments,
        ) = build_canonical_transcript(
            whisper_data
        )

    # Fallback if Whisper file doesn't exist.
    if not transcript:
        parts = []

        for event in events:
            speech = event.get(
                "speech",
                {},
            )

            if isinstance(speech, dict):
                text = speech.get(
                    "text",
                    "",
                )

                if text:
                    parts.append(text)

        transcript = normalize_whitespace(
            " ".join(parts)
        )

    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    duration = 0.0

    if events:
        try:
            duration = max(
                float(
                    event.get(
                        "end_time",
                        0.0,
                    )
                )
                for event in events
            )
        except (
            TypeError,
            ValueError,
        ):
            duration = 0.0

    # --------------------------------------------------------
    # People
    # --------------------------------------------------------

    identities, average_face_confidence = (
        extract_people(events)
    )

    # --------------------------------------------------------
    # Sentiment
    # --------------------------------------------------------

    overall_sentiment, sentiment_distribution = (
        extract_sentiment(events)
    )

    # --------------------------------------------------------
    # Topics
    # --------------------------------------------------------

    topic_summary = extract_event_topics(
        events
    )

    # --------------------------------------------------------
    # Fusion
    # --------------------------------------------------------

    (
        average_fusion_confidence,
        dominant_modality,
    ) = extract_fusion(events)

    # --------------------------------------------------------
    # Content summary
    # --------------------------------------------------------

    content_summary = build_content_summary(
        transcript,
        events=events,
        topics=topic_summary,
        people=identities,
        sentiment=overall_sentiment,
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    output = {
        "video_id": video_id,

        "duration_seconds": round(
            duration,
            3,
        ),

        "event_count": len(events),

        "people": {
            "unique_identities": len(
                identities
            ),
            "identity_event_counts": dict(
                identities.most_common()
            ),
            "average_face_confidence": round(
                average_face_confidence,
                3,
            ),
        },

        "transcript": {
            "source": (
                "whisper.json"
                if whisper_path.exists()
                else "events.json"
            ),
            "language": whisper_data.get(
                "language"
            ),
            "language_probability": whisper_data.get(
                "language_probability"
            ),
            "segment_count": len(
                whisper_segments
            ),
            "word_count": len(
                transcript.split()
            ),
            "text": transcript,
        },

        "sentiment": {
            "overall": overall_sentiment,
            "distribution": sentiment_distribution,
        },

        "topics": topic_summary,

        "fusion": {
            "average_confidence": round(
                average_fusion_confidence,
                3,
            ),
            "dominant_modality": dominant_modality,
        },

        "summary": {
            "type": "content_based_extractive",
            "text": content_summary,
        },

        "video_summary": content_summary,
    }

    output_path = (
        events_path.parent
        / "video_summary.json"
    )

    save_json(
        output_path,
        output,
    )

    # ========================================================
    # CONSOLE
    # ========================================================

    print()
    print("=" * 70)
    print("VIDEO-LEVEL MULTIMODAL INTELLIGENCE")
    print("=" * 70)
    print(f"Video ID: {video_id}")
    print(f"Duration: {duration:.3f}s")
    print(f"Events: {len(events)}")

    print()
    print("-" * 70)
    print("PEOPLE")
    print("-" * 70)
    print(
        f"Unique identities: "
        f"{len(identities)}"
    )

    for identity, count in (
        identities.most_common()
    ):
        print(
            f"  {identity}: "
            f"{count} events"
        )

    print(
        f"Average face confidence: "
        f"{average_face_confidence:.3f}"
    )

    print()
    print("-" * 70)
    print("CANONICAL WHISPER TRANSCRIPT")
    print("-" * 70)

    print(
        f"Source: "
        f"{'whisper.json' if whisper_path.exists() else 'events.json'}"
    )

    print(
        f"Whisper segments: "
        f"{len(whisper_segments)}"
    )

    print(
        f"Words: "
        f"{len(transcript.split())}"
    )

    print(transcript)

    print()
    print("-" * 70)
    print("SENTIMENT")
    print("-" * 70)
    print(
        f"Overall sentiment: "
        f"{overall_sentiment}"
    )

    for item in sentiment_distribution:
        print(
            f"  {item['label']:<12} "
            f"{item['count']:>3} "
            f"({item['percentage']:.2f}%)"
        )

    print()
    print("-" * 70)
    print("TOPICS")
    print("-" * 70)

    for item in topic_summary:
        print(
            f"  {item['topic']:<38} "
            f"{item['event_count']:>2} events | "
            f"confidence="
            f"{item['average_confidence']:.3f}"
        )

    print()
    print("-" * 70)
    print("FUSION")
    print("-" * 70)

    print(
        f"Average confidence: "
        f"{average_fusion_confidence:.3f}"
    )

    print(
        f"Dominant modality: "
        f"{dominant_modality}"
    )

    print()
    print("-" * 70)
    print("CONTENT-BASED VIDEO SUMMARY")
    print("-" * 70)

    print(content_summary)

    print()
    print("=" * 70)
    print()
    print(
        f"Output: {output_path}"
    )

    return output


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 2:
        print(
            "Usage:\n"
            "  python video_aggregator.py "
            "<events.json>"
        )
        sys.exit(1)

    events_path = sys.argv[1]

    if not Path(events_path).exists():
        print(
            f"ERROR: File not found: "
            f"{events_path}"
        )
        sys.exit(1)

    aggregate_video(events_path)
