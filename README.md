# Multimodal Video Intelligence Pipeline

## Hosted dashboard

Website: https://ncai-video-intelligence-old.vercel.app

The Next.js dashboard is deployed on Vercel's Hobby plan from
`ncai-video-intelligence-old/`. The Python analysis API is not hosted by this
deployment. Uploads and analysis require a running backend.

To connect a hosted backend, set `NEXT_PUBLIC_API_BASE_URL` in Vercel to its
public HTTPS URL and redeploy. Set `CORS_ORIGINS` on the backend to the
dashboard URL. Backend storage paths can be configured with `DATA_ROOT` and
`MODEL_ROOT`; their defaults remain the local `data/` and `models/` folders.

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
