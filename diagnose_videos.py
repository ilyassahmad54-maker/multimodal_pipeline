import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"


def load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return None


def text(value):
    if value is None:
        return ""

    if isinstance(value, dict):
        return str(value.get("text", ""))

    return str(value)


print("\n" + "=" * 80)
print("NCAI MULTIMODAL VIDEO DIAGNOSTIC")
print("=" * 80)

folders = []

for folder in sorted(PROCESSED.iterdir()):
    if folder.is_dir() and (folder / "events.json").exists():
        folders.append(folder)

print(f"\nProcessed videos found: {len(folders)}")

for folder in folders:

    events = load(folder / "events.json")
    whisper = load(folder / "whisper.json")
    baseline = load(folder / "whisper_baseline.json")

    if not isinstance(events, list):
        print(f"\n{folder.name}: INVALID events.json")
        continue

    faces = 0
    speech = 0
    sentiment = 0
    topics = 0
    summaries = 0
    fusion = 0

    transcript = []
    languages = []

    topic_names = []

    for event in events:

        # Vision
        vision = event.get("vision", {})
        if not isinstance(vision, dict):
            vision = {}

        event_faces = vision.get(
            "faces",
            event.get("faces", [])
        )

        if event_faces:
            faces += 1

        # Speech
        speech_data = event.get("speech")

        if isinstance(speech_data, dict):

            speech_text = str(
                speech_data.get(
                    "text",
                    ""
                )
            ).strip()

            if speech_text:
                speech += 1
                transcript.append(speech_text)

            language = speech_data.get(
                "language"
            )

            if language:
                languages.append(
                    str(language)
                )

        # Sentiment
        if isinstance(
            event.get("sentiment"),
            dict
        ):
            sentiment += 1

        # Topics
        event_topics = event.get(
            "topics",
            []
        )

        if event_topics:
            topics += 1

            for topic in event_topics:

                if isinstance(topic, dict):

                    name = topic.get(
                        "topic"
                    )

                    if name:
                        topic_names.append(
                            str(name)
                        )

        # Summary
        summary = event.get("summary")

        if isinstance(summary, dict):
            if str(
                summary.get("text", "")
            ).strip():
                summaries += 1

        elif isinstance(summary, str):
            if summary.strip():
                summaries += 1

        # Fusion
        if isinstance(
            event.get("fusion"),
            dict
        ):
            fusion += 1

    full_transcript = " ".join(
        transcript
    ).strip()

    words = len(
        full_transcript.split()
    )

    print("\n" + "-" * 80)
    print(f"VIDEO: {folder.name}")
    print("-" * 80)

    print(
        f"Events       : {len(events)}"
    )

    print(
        f"Vision       : {faces}/{len(events)}"
    )

    print(
        f"Speech       : {speech}/{len(events)}"
    )

    print(
        f"Sentiment    : {sentiment}/{len(events)}"
    )

    print(
        f"Topics       : {topics}/{len(events)}"
    )

    print(
        f"Summary      : {summaries}/{len(events)}"
    )

    print(
        f"Fusion       : {fusion}/{len(events)}"
    )

    print(
        f"Languages    : {sorted(set(languages)) if languages else 'NONE'}"
    )

    print(
        f"Transcript words: {words}"
    )

    print(
        f"Transcript characters: {len(full_transcript)}"
    )

    print(
        "Topics detected: "
        + (
            ", ".join(
                sorted(set(topic_names))
            )
            if topic_names
            else "NONE"
        )
    )

    print("\nTRANSCRIPT PREVIEW:")

    if full_transcript:
        print(
            full_transcript[:1500]
        )
    else:
        print("NO TRANSCRIPT")

    # Whisper diagnostic
    for name, data in [
        ("whisper.json", whisper),
        ("whisper_baseline.json", baseline),
    ]:

        if not isinstance(data, dict):
            continue

        print(
            f"\n{name}:"
        )

        print(
            "  language =",
            data.get(
                "language",
                "N/A"
            )
        )

        print(
            "  language_probability =",
            data.get(
                "language_probability",
                "N/A"
            )
        )

        segments = data.get(
            "segments",
            []
        )

        print(
            "  segments =",
            len(segments)
            if isinstance(segments, list)
            else "N/A"
        )

        words_data = data.get(
            "words",
            []
        )

        print(
            "  words =",
            len(words_data)
            if isinstance(words_data, list)
            else "N/A"
        )

print("\n" + "=" * 80)
print("END DIAGNOSTIC")
print("=" * 80)
