# Multimodal Video Intelligence Pipeline

Phase 1 implements the ingestion layer for the NCAI multimodal internship project.

## Current goal

Input:
- vlog/blog video

Output:
- video metadata
- sampled frames
- extracted WAV audio
- timestamp manifest

## Planned pipeline

Video -> ingestion -> face recognition + tracking
                  -> audio/VAD -> English/Urdu ASR
                  -> sentiment/emotion
                  -> topic modeling
                  -> summarization
                  -> temporal multimodal fusion
                  -> real-time inference/dashboard

## Setup

Recommended Python version: 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install FFmpeg on macOS:

```bash
brew install ffmpeg
```

Put one test video in:

```text
data/raw/
```

Run:

```bash
python main.py --input data/raw/test.mp4
```

Outputs are written to:

```text
data/processed/<video_id>/
```
