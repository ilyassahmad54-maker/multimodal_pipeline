import json

from modules.transcript_normalizer import normalize_transcript


input_path = "data/processed/urdu_test/whisper.json"

with open(input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

normalized = normalize_transcript(data)

for segment in normalized["segments"]:
    print("RAW   :", segment["raw_text"])
    print("CLEAN :", segment["text"])
    print()
