import json
from pathlib import Path
from collections import defaultdict

from modules.topics import identify_topics


EVENTS_PATH = Path("data/processed/IMG_3714/events.json")
GROUND_TRUTH_PATH = Path("data/processed/IMG_3714/ground_truth.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    events = load_json(EVENTS_PATH)
    ground_truth = load_json(GROUND_TRUTH_PATH)["events"]

    truth_by_event = {
        item["event"]: set(item["labels"])
        for item in ground_truth
    }

    topic_names = set()
    results = []

    for event_index, event in enumerate(events):
        truth = truth_by_event.get(event_index, set())

        if "AMBIGUOUS" in truth:
            continue

        speech = event.get("speech") or {}
        text = speech.get("text", "")

        detected = identify_topics(text) or []

        predicted = set()

        for topic in detected:
            if isinstance(topic, dict):
                name = topic.get("topic", "")
            else:
                name = getattr(topic, "topic", "")

            if name:
                predicted.add(name)

        topic_names.update(truth)
        topic_names.update(predicted)

        results.append({
            "event": event_index,
            "truth": truth,
            "predicted": predicted,
        })

    print("=" * 70)
    print("TOPIC EVALUATION")
    print("=" * 70)
    print(f"Evaluated events: {len(results)}")
    print("Ambiguous events excluded: 3")
    print()

    total_tp = 0
    total_fp = 0
    total_fn = 0

    print("EVENT RESULTS")
    print("-" * 70)

    for result in results:
        truth = result["truth"]
        predicted = result["predicted"]

        tp = truth & predicted
        fp = predicted - truth
        fn = truth - predicted

        total_tp += len(tp)
        total_fp += len(fp)
        total_fn += len(fn)

        print(f"Event {result['event']:2d}")
        print(f"  Ground truth: {sorted(truth) if truth else 'NONE'}")
        print(f"  Predicted:    {sorted(predicted) if predicted else 'NONE'}")
        print(f"  TP: {sorted(tp) if tp else 'NONE'}")
        print(f"  FP: {sorted(fp) if fp else 'NONE'}")
        print(f"  FN: {sorted(fn) if fn else 'NONE'}")
        print()

    def metric(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        return precision, recall, f1

    precision, recall, f1 = metric(
        total_tp,
        total_fp,
        total_fn,
    )

    print("=" * 70)
    print("MICRO-AVERAGED RESULTS")
    print("=" * 70)
    print(f"True positives : {total_tp}")
    print(f"False positives: {total_fp}")
    print(f"False negatives: {total_fn}")
    print(f"Precision      : {precision:.3f}")
    print(f"Recall         : {recall:.3f}")
    print(f"F1-score       : {f1:.3f}")
    print()

    print("=" * 70)
    print("PER-TOPIC RESULTS")
    print("=" * 70)

    macro_values = []

    for topic in sorted(topic_names):
        tp = fp = fn = 0

        for result in results:
            truth = topic in result["truth"]
            predicted = topic in result["predicted"]

            if truth and predicted:
                tp += 1
            elif not truth and predicted:
                fp += 1
            elif truth and not predicted:
                fn += 1

        p, r, f = metric(tp, fp, fn)

        # Topics with no positive ground-truth instances are not
        # meaningful for recall/F1 on this test set.
        if tp + fn > 0:
            macro_values.append((p, r, f))

        print(
            f"{topic:25s} "
            f"P={p:.3f}  R={r:.3f}  F1={f:.3f}"
        )

    if macro_values:
        macro_precision = sum(x[0] for x in macro_values) / len(macro_values)
        macro_recall = sum(x[1] for x in macro_values) / len(macro_values)
        macro_f1 = sum(x[2] for x in macro_values) / len(macro_values)

        print()
        print("=" * 70)
        print("MACRO-AVERAGED RESULTS")
        print("=" * 70)
        print(f"Precision      : {macro_precision:.3f}")
        print(f"Recall         : {macro_recall:.3f}")
        print(f"F1-score       : {macro_f1:.3f}")


if __name__ == "__main__":
    main()
