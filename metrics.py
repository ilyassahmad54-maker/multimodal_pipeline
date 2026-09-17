import json
import sys
from pathlib import Path
from collections import Counter


def pct(value, total):
    return round((value / total) * 100, 2) if total else 0.0


def analyze_events(events):
    total = len(events)

    # Event-level modality coverage.
    # These indicate whether a modality produced usable output
    # for an event. They are NOT supervised model accuracy.

    vision = sum(
        bool(e.get("vision", {}).get("faces"))
        for e in events
    )

    speech = sum(
        bool(e.get("speech"))
        for e in events
    )

    sentiment = sum(
        bool(e.get("sentiment"))
        for e in events
    )

    topics = sum(
        bool(e.get("topics"))
        for e in events
    )

    summaries = sum(
        bool(
            isinstance(e.get("summary"), dict)
            and str(e.get("summary", {}).get("text", "")).strip()
        )
        for e in events
    )

    fusion = sum(
        bool(e.get("fusion"))
        for e in events
    )

    sentiment_labels = Counter()
    topic_labels = Counter()
    dominant_modalities = Counter()

    fusion_confidences = []
    face_counts = []

    for event in events:

        # Sentiment distribution
        sentiment_data = event.get("sentiment") or {}
        label = sentiment_data.get("label")

        if label:
            sentiment_labels[label] += 1

        # Topic distribution
        for topic in event.get("topics", []):
            topic_name = topic.get("topic")

            if topic_name:
                topic_labels[topic_name] += 1

        # Fusion information
        fusion_data = event.get("fusion") or {}

        confidence = fusion_data.get("fusion_confidence")

        if isinstance(confidence, (int, float)):
            fusion_confidences.append(float(confidence))

        dominant = fusion_data.get("dominant_modality")

        if dominant:
            dominant_modalities[dominant] += 1

        # Face count
        faces = event.get("vision", {}).get("faces", [])
        face_counts.append(len(faces))

    end_times = [
        float(e.get("end_time", 0))
        for e in events
    ]

    duration = max(end_times) if end_times else 0.0

    coverage = {
        "vision": {
            "events": vision,
            "percentage": pct(vision, total),
        },
        "speech": {
            "events": speech,
            "percentage": pct(speech, total),
        },
        "sentiment": {
            "events": sentiment,
            "percentage": pct(sentiment, total),
        },
        "topics": {
            "events": topics,
            "percentage": pct(topics, total),
        },
        "summary": {
            "events": summaries,
            "percentage": pct(summaries, total),
        },
        "fusion": {
            "events": fusion,
            "percentage": pct(fusion, total),
        },
    }

    # Average fusion evidence strength.
    average_fusion = (
        sum(fusion_confidences) / len(fusion_confidences)
        if fusion_confidences
        else 0.0
    )

    # Average number of detected faces per event.
    average_faces = (
        sum(face_counts) / len(face_counts)
        if face_counts
        else 0.0
    )

    # Overall modality coverage.
    #
    # This is the average coverage across the six pipeline outputs.
    # It MUST NOT be interpreted as model accuracy because the current
    # evaluation set does not contain manually annotated ground truth.

    core_coverages = [
        vision,
        speech,
        sentiment,
        topics,
        summaries,
        fusion,
    ]

    overall_modality_coverage = (
        sum(core_coverages)
        / (total * len(core_coverages))
        * 100
        if total
        else 0.0
    )

    return {
        "video": {
            "events": total,
            "duration_seconds": round(duration, 3),
        },

        "coverage": coverage,

        "sentiment_distribution": dict(sentiment_labels),

        "topic_distribution": dict(topic_labels),

        "dominant_modalities": dict(dominant_modalities),

        "average_fusion_confidence": round(
            average_fusion,
            3
        ),

        "average_faces_per_event": round(
            average_faces,
            3
        ),

        "overall_modality_coverage": round(
            overall_modality_coverage,
            2
        ),

        "evaluation_note": (
            "Coverage percentages indicate whether usable modality "
            "outputs were produced for temporal events. They are not "
            "supervised model accuracy because manually annotated "
            "ground-truth labels were not available for this evaluation set."
        ),
    }


def print_report(report):

    print()
    print("=" * 70)
    print("MULTIMODAL PIPELINE METRICS")
    print("=" * 70)

    video = report["video"]

    print(f"Events: {video['events']}")
    print(f"Duration: {video['duration_seconds']:.3f}s")

    print()
    print("-" * 70)
    print("MODALITY COVERAGE")
    print("-" * 70)

    for modality, data in report["coverage"].items():

        print(
            f"{modality.capitalize():<12} "
            f"{data['events']:>3}/{video['events']:<3} "
            f"({data['percentage']:>6.2f}%)"
        )

    print()
    print("-" * 70)
    print("SENTIMENT DISTRIBUTION")
    print("-" * 70)

    if report["sentiment_distribution"]:

        for label, count in report["sentiment_distribution"].items():
            print(f"{label:<12} {count}")

    else:
        print("No sentiment data.")

    print()
    print("-" * 70)
    print("TOPIC DISTRIBUTION")
    print("-" * 70)

    if report["topic_distribution"]:

        for topic, count in report["topic_distribution"].items():
            print(f"{topic:<30} {count}")

    else:
        print("No topics detected.")

    print()
    print("-" * 70)
    print("FUSION")
    print("-" * 70)

    print(
        f"Average fusion evidence strength: "
        f"{report['average_fusion_confidence']:.3f}"
    )

    print(
        f"Average faces per event: "
        f"{report['average_faces_per_event']:.3f}"
    )

    print()
    print("Dominant modalities:")

    for modality, count in report["dominant_modalities"].items():
        print(f"  {modality:<15} {count}")

    print()
    print("-" * 70)

    print(
        f"Overall modality coverage: "
        f"{report['overall_modality_coverage']:.2f}%"
    )

    print("-" * 70)

    print()
    print("NOTE:")
    print(
        "Coverage measures successful modality output per event; "
        "it is not supervised prediction accuracy."
    )

    print("-" * 70)


def main():

    if len(sys.argv) < 2:

        print(
            "Usage: python metrics.py "
            "data/processed/VIDEO_ID/events.json"
        )

        sys.exit(1)

    events_path = Path(sys.argv[1])

    if not events_path.exists():

        print(
            f"[ERROR] File not found: {events_path}"
        )

        sys.exit(1)

    try:

        with events_path.open(
            "r",
            encoding="utf-8"
        ) as f:

            events = json.load(f)

    except json.JSONDecodeError as exc:

        print(
            f"[ERROR] Invalid JSON: {exc}"
        )

        sys.exit(1)

    if not isinstance(events, list):

        print(
            "[ERROR] events.json must contain a list of events."
        )

        sys.exit(1)

    report = analyze_events(events)

    print_report(report)

    output_path = (
        events_path.parent / "metrics.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False
        )

    print()
    print(
        f"Metrics JSON: {output_path}"
    )


if __name__ == "__main__":
    main()