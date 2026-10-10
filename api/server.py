from __future__ import annotations

import json
import asyncio
import os
import shutil
import subprocess
import sys
import threading
import uuid
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile, Request
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(PROJECT_ROOT / "data"))).resolve()
RAW_ROOT = DATA_ROOT / "raw"
PROCESSED_ROOT = DATA_ROOT / "processed"

MAIN_SCRIPT = PROJECT_ROOT / "main.py"

RAW_ROOT.mkdir(parents=True, exist_ok=True)
PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="NCAI Multimodal Video Intelligence API",
    version="1.0.0",
    description="FastAPI bridge for the NCAI multimodal video analysis pipeline.",
)


# Next.js development server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.environ.get(
        "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# JOB STORE
# ============================================================

jobs: dict[str, dict[str, Any]] = {}

# Prevent multiple CPU-heavy pipeline executions from running
# simultaneously on the development machine.
pipeline_lock = threading.Lock()

MAX_UPLOAD_BYTES = 4 * 1024 * 1024 * 1024
CHUNK_BYTES = 16 * 1024 * 1024
UPLOAD_ROOT = RAW_ROOT / ".uploads"
UPLOAD_ROOT.mkdir(exist_ok=True)
uploads: dict[str, dict[str, Any]] = {}


class UploadMetadata(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    size: int = Field(gt=0, le=MAX_UPLOAD_BYTES)


def validate_video_filename(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail="Use MP4, MOV, M4V, AVI, MKV or WebM.")
    return suffix


def new_raw_path(filename: str) -> Path:
    # Always unique, including concurrent uploads of the same filename.
    suffix = validate_video_filename(filename)
    return RAW_ROOT / f"{safe_video_id(filename)}_{uuid.uuid4().hex[:8]}{suffix}"


@app.post("/api/uploads")
async def begin_upload(metadata: UploadMetadata) -> dict[str, Any]:
    for upload_id, upload in list(uploads.items()):
        if time.monotonic() - upload["updated"] > 3600 and not upload["lock"].locked():
            upload["path"].unlink(missing_ok=True)
            del uploads[upload_id]
    if len(uploads) >= 8:
        raise HTTPException(status_code=429, detail="Too many unfinished uploads. Try again later.")
    validate_video_filename(metadata.filename)
    upload_id = uuid.uuid4().hex
    uploads[upload_id] = {
        "filename": metadata.filename, "size": metadata.size,
        "path": UPLOAD_ROOT / f"{upload_id}.part", "received": 0,
        "next": 0, "updated": time.monotonic(), "lock": asyncio.Lock(),
    }
    return {"uploadId": upload_id, "chunkSize": CHUNK_BYTES}


@app.put("/api/uploads/{upload_id}/chunks/{index}")
async def upload_chunk(upload_id: str, index: int, request: Request) -> dict[str, int]:
    upload = uploads.get(upload_id)
    if upload is None:
        raise HTTPException(status_code=404, detail="Upload expired. Please upload again.")
    async with upload["lock"]:
        if uploads.get(upload_id) is not upload:
            raise HTTPException(status_code=409, detail="Upload already completed.")
        if index != upload["next"]:
            raise HTTPException(status_code=409, detail="Unexpected upload chunk.")
        data = bytearray()
        async for block in request.stream():
            data.extend(block)
            if len(data) > CHUNK_BYTES or upload["received"] + len(data) > upload["size"]:
                raise HTTPException(status_code=413, detail="Upload chunk is too large.")
        if not data:
            raise HTTPException(status_code=400, detail="Upload chunk is empty.")
        with upload["path"].open("ab") as output:
            output.write(data)
        upload["received"] += len(data)
        upload["next"] += 1
        upload["updated"] = time.monotonic()
        return {"received": upload["received"]}


@app.post("/api/uploads/{upload_id}/complete")
async def complete_upload(upload_id: str) -> dict[str, Any]:
    upload = uploads.get(upload_id)
    if upload is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    async with upload["lock"]:
        if uploads.get(upload_id) is not upload:
            raise HTTPException(status_code=409, detail="Upload already completed.")
        if upload["received"] != upload["size"]:
            raise HTTPException(status_code=400, detail="Upload is incomplete.")
        raw_path = new_raw_path(upload["filename"])
        upload["path"].rename(raw_path)
        del uploads[upload_id]
        return start_analysis(upload["filename"], raw_path, 1.0)


# ============================================================
# HELPERS
# ============================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(str(path))

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_video_id(filename: str) -> str:
    """
    Convert the uploaded filename into a filesystem-safe video ID.
    """
    stem = Path(filename).stem

    allowed = []
    for char in stem:
        if char.isalnum() or char in ("-", "_"):
            allowed.append(char)
        else:
            allowed.append("_")

    video_id = "".join(allowed).strip("_")

    if not video_id:
        video_id = f"video_{uuid.uuid4().hex[:8]}"

    return video_id


def find_processed_dir(video_id: str) -> Path:
    """
    Resolve a processed directory safely.
    """
    candidate = (PROCESSED_ROOT / video_id).resolve()

    if PROCESSED_ROOT.resolve() not in candidate.parents:
        raise HTTPException(status_code=400, detail="Invalid video ID.")

    return candidate


def video_summary_from_output(
    video_id: str,
    filename: str | None = None,
    status: str = "ready",
) -> dict[str, Any]:
    """
    Convert the Python pipeline output into the frontend VideoSummary
    contract.
    """

    output_dir = find_processed_dir(video_id)

    metrics_path = output_dir / "metrics.json"
    summary_path = output_dir / "video_summary.json"
    events_path = output_dir / "events.json"

    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    summary = read_json(summary_path) if summary_path.exists() else {}
    events = read_json(events_path) if events_path.exists() else []

    video_metrics = metrics.get("video", {})

    duration = float(
        summary.get(
            "duration_seconds",
            video_metrics.get("duration_seconds", 0),
        )
    )

    event_count = int(
        summary.get(
            "event_count",
            video_metrics.get("events", len(events)),
        )
    )

    display_name = filename or video_id

    return {
        "id": video_id,
        "filename": filename or f"{video_id}.mp4",
        "displayName": display_name,
        "durationSeconds": duration,
        "uploadedAt": utc_now(),
        "status": status,
        "currentStage": "complete" if status == "ready" else None,
        "eventCount": event_count,
        "overallModalityCoverage": metrics.get(
            "overall_modality_coverage"
        ),
        "thumbnailUrl": f"/api/videos/{video_id}/thumbnail",
        "videoUrl": f"/api/videos/{video_id}/video",
        "errorMessage": None,
    }


def normalize_face(face: dict[str, Any]) -> dict[str, Any]:
    return {
        "personId": str(face.get("person_id", "Unknown")),
        "label": face.get("label"),
        "confidence": float(face.get("confidence", 0.0)),
    }


def normalize_event(
    raw: dict[str, Any],
    position: int,
    video_id: str,
) -> dict[str, Any]:
    """
    Convert one Python events.json event into the frontend VideoEvent
    schema.
    """

    vision = raw.get("vision")
    speech = raw.get("speech")
    sentiment = raw.get("sentiment")
    topics = raw.get("topics")
    summary = raw.get("summary")
    fusion = raw.get("fusion")

    normalized_vision = None

    if vision is not None:
        normalized_vision = {
            "faces": [
                normalize_face(face)
                for face in vision.get("faces", [])
            ]
        }

    normalized_speech = None

    if speech is not None:
        normalized_speech = {
            "transcript": speech.get("text"),
            "confidence": speech.get("confidence"),
        }

    normalized_sentiment = None

    if sentiment is not None:
        label = sentiment.get("label")

        # Protect the frontend contract.
        if label not in {"positive", "neutral", "negative"}:
            label = None

        normalized_sentiment = {
            "label": label,
            "confidence": sentiment.get("confidence"),
        }

    normalized_topics = None

    if topics is not None:
        normalized_topics = []

        for topic in topics:
            if isinstance(topic, str):
                normalized_topics.append(
                    {
                        "label": topic,
                        "confidence": None,
                    }
                )
            else:
                normalized_topics.append(
                    {
                        "label": topic.get(
                            "label",
                            topic.get("topic", "Unknown"),
                        ),
                        "confidence": topic.get("confidence"),
                    }
                )

    normalized_summary = None

    if summary is not None:
        normalized_summary = {
            "text": summary.get("text"),
        }

    normalized_fusion = None

    if fusion is not None:
        dominant = fusion.get("dominant_modality")

        # Python currently may use "speech", "vision", etc.
        # Only pass recognized frontend modality names.
        allowed_modalities = {
            "vision",
            "speech",
            "sentiment",
            "topics",
            "summary",
            "fusion",
        }

        if dominant not in allowed_modalities:
            dominant = None

        normalized_fusion = {
            "evidenceStrength": fusion.get(
                "fusion_confidence"
            ),
            "dominantModality": dominant,
        }

    return {
        "id": f"{video_id}_{raw.get('event_id', position - 1)}",
        "index": position,
        "startTime": float(
            raw.get("start_time", raw.get("timestamp", 0.0))
        ),
        "endTime": float(
            raw.get(
                "end_time",
                raw.get("timestamp", 0.0),
            )
        ),
        "vision": normalized_vision,
        "speech": normalized_speech,
        "sentiment": normalized_sentiment,
        "topics": normalized_topics,
        "summary": normalized_summary,
        "fusion": normalized_fusion,
    }


def normalize_events(
    video_id: str,
) -> list[dict[str, Any]]:
    output_dir = find_processed_dir(video_id)
    raw_events = read_json(output_dir / "events.json")

    return [
        normalize_event(
            event,
            position=index,
            video_id=video_id,
        )
        for index, event in enumerate(raw_events, start=1)
    ]


def normalize_metrics(
    video_id: str,
) -> dict[str, Any]:
    """
    Convert Python metrics.json into the frontend VideoMetrics contract.
    """

    output_dir = find_processed_dir(video_id)
    data = read_json(output_dir / "metrics.json")

    video = data.get("video", {})
    coverage_raw = data.get("coverage", {})

    coverage = {}

    for modality in (
        "vision",
        "speech",
        "sentiment",
        "topics",
        "summary",
        "fusion",
    ):
        item = coverage_raw.get(modality, {})

        coverage[modality] = {
            "events": int(item.get("events", 0)),
            "percentage": float(item.get("percentage", 0.0)),
        }

    sentiment_raw = data.get(
        "sentiment_distribution",
        {},
    )

    sentiment_distribution = {
        "positive": int(
            sentiment_raw.get("positive", 0)
        ),
        "neutral": int(
            sentiment_raw.get("neutral", 0)
        ),
        "negative": int(
            sentiment_raw.get("negative", 0)
        ),
    }

    return {
        "videoId": video_id,
        "events": int(video.get("events", 0)),
        "durationSeconds": float(
            video.get("duration_seconds", 0.0)
        ),
        "coverage": coverage,
        "sentimentDistribution": sentiment_distribution,
        "topicDistribution": data.get(
            "topic_distribution",
            {},
        ),
        "dominantModalities": data.get(
            "dominant_modalities",
            {},
        ),
        "averageFusionConfidence": data.get(
            "average_fusion_confidence"
        ),
        "averageFacesPerEvent": data.get(
            "average_faces_per_event"
        ),
        "overallModalityCoverage": float(
            data.get(
                "overall_modality_coverage",
                0.0,
            )
        ),
    }


def find_video_file(video_id: str) -> Path | None:
    """
    Locate the original uploaded video.
    """

    candidates = list(RAW_ROOT.glob(f"{video_id}.*"))

    video_extensions = {
        ".mp4",
        ".mov",
        ".m4v",
        ".avi",
        ".mkv",
        ".webm",
    }

    for candidate in candidates:
        if candidate.suffix.lower() in video_extensions:
            return candidate

    return None


# ============================================================
# PIPELINE JOB
# ============================================================

def run_analysis_job(
    job_id: str,
    video_id: str,
    video_path: Path,
    fps: float,
) -> None:

    try:

        jobs[job_id].update(
            {
                "stage": "ingestion",
                "progress": 0,
                "message": "Starting multimodal analysis...",
            }
        )

        # Only one CPU-heavy pipeline execution at a time.
        with pipeline_lock:

            jobs[job_id].update(
                {
                    "stage": "ingestion",
                    "progress": 10,
                    "message": "Running video ingestion and analysis...",
                }
            )

            command = [
                sys.executable,
                str(MAIN_SCRIPT),
                str(video_path),
                "--fps",
                str(fps),
            ]

            result = subprocess.run(
                command,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
            )

        if result.returncode != 0:

            error_output = (
                result.stderr.strip()
                or result.stdout.strip()
                or "Pipeline failed."
            )

            raise RuntimeError(error_output)

        output_dir = PROCESSED_ROOT / video_id

        if not (output_dir / "events.json").exists():
            raise RuntimeError(
                "Pipeline finished but events.json was not produced."
            )

        if not (output_dir / "metrics.json").exists():
            raise RuntimeError(
                "Pipeline finished but metrics.json was not produced."
            )

        jobs[job_id].update(
            {
                "stage": "complete",
                "progress": 100,
                "message": "Analysis complete.",
                "status": "ready",
            }
        )

    except Exception as exc:

        jobs[job_id].update(
            {
                "stage": "failed",
                "progress": 0,
                "message": str(exc),
                "status": "failed",
                "error": str(exc),
            }
        )


# ============================================================
# HEALTH
# ============================================================

@app.get("/api/health")
def health() -> dict[str, Any]:

    return {
        "status": "ok",
        "service": "ncai-multimodal-video-intelligence",
        "pipeline": "available" if MAIN_SCRIPT.exists() else "missing",
        "timestamp": utc_now(),
    }


# ============================================================
# ANALYZE
# ============================================================

@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    fps: float = 1.0,
) -> dict[str, Any]:

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename supplied.",
        )

    allowed_extensions = {
        ".mp4",
        ".mov",
        ".m4v",
        ".avi",
        ".mkv",
        ".webm",
    }

    suffix = Path(file.filename).suffix.lower()

    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported video format. "
                f"Supported: {', '.join(sorted(allowed_extensions))}"
            ),
        )

    if fps <= 0:
        raise HTTPException(
            status_code=400,
            detail="FPS must be greater than zero.",
        )

    raw_path = new_raw_path(file.filename)

    try:

        with raw_path.open("wb") as buffer:
            received = 0
            while True:

                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break
                received += len(chunk)
                if received > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the 4 GB upload limit.")
                buffer.write(chunk)

    except Exception:

        if raw_path.exists():
            raw_path.unlink()

        raise

    return start_analysis(file.filename, raw_path, fps)


def start_analysis(filename: str, raw_path: Path, fps: float) -> dict[str, Any]:
    video_id = raw_path.stem
    job_id = uuid.uuid4().hex

    jobs[job_id] = {
        "jobId": job_id,
        "videoId": video_id,
        "filename": filename,
        "status": "processing",
        "stage": "uploading",
        "progress": 100,
        "message": "Video uploaded. Analysis queued.",
        "createdAt": utc_now(),
    }

    thread = threading.Thread(
        target=run_analysis_job,
        args=(
            job_id,
            video_id,
            raw_path,
            fps,
        ),
        daemon=True,
    )

    thread.start()

    # The frontend can use this immediately to begin polling.
    return {
        "videoId": video_id,
        "jobId": job_id,
        "stage": "uploading",
        "progress": 100,
        "message": "Video uploaded. Analysis started.",
        "status": "processing",
    }


# ============================================================
# JOB STATUS
# ============================================================

@app.get("/api/analyze/{job_id}")
def get_job_status(
    job_id: str,
) -> dict[str, Any]:

    job = jobs.get(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Analysis job not found.",
        )

    return {
        "videoId": job["videoId"],
        "stage": job["stage"],
        "progress": job["progress"],
        "message": job.get("message"),
    }


# ============================================================
# VIDEOS
# ============================================================

@app.get("/api/videos")
def list_videos() -> list[dict[str, Any]]:

    results = []

    for output_dir in sorted(
        PROCESSED_ROOT.iterdir()
        if PROCESSED_ROOT.exists()
        else [],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):

        if not output_dir.is_dir():
            continue

        video_id = output_dir.name

        try:

            video_file = find_video_file(video_id)

            filename = (
                video_file.name
                if video_file
                else f"{video_id}.mp4"
            )

            results.append(
                video_summary_from_output(
                    video_id,
                    filename=filename,
                    status="ready",
                )
            )

        except Exception as exc:

            results.append(
                {
                    "id": video_id,
                    "filename": f"{video_id}.mp4",
                    "displayName": video_id,
                    "durationSeconds": 0,
                    "uploadedAt": utc_now(),
                    "status": "failed",
                    "currentStage": "failed",
                    "eventCount": 0,
                    "overallModalityCoverage": None,
                    "thumbnailUrl": None,
                    "videoUrl": None,
                    "errorMessage": str(exc),
                }
            )

    # Include currently-processing jobs.
    processing_video_ids = {
        item["videoId"]
        for item in jobs.values()
        if item.get("status") == "processing"
    }

    existing_ids = {
        item["id"]
        for item in results
    }

    for video_id in processing_video_ids:

        if video_id in existing_ids:
            continue

        matching_jobs = [
            item
            for item in jobs.values()
            if item["videoId"] == video_id
        ]

        latest = matching_jobs[-1]

        results.append(
            {
                "id": video_id,
                "filename": latest["filename"],
                "displayName": latest["filename"],
                "durationSeconds": 0,
                "uploadedAt": latest["createdAt"],
                "status": "processing",
                "currentStage": latest["stage"],
                "eventCount": 0,
                "overallModalityCoverage": None,
                "thumbnailUrl": None,
                "videoUrl": None,
                "errorMessage": None,
            }
        )

    return results


@app.get("/api/videos/{video_id}")
def get_video(
    video_id: str,
) -> dict[str, Any]:

    output_dir = find_processed_dir(video_id)

    if not output_dir.exists():
        raise HTTPException(
            status_code=404,
            detail="Video not found.",
        )

    video_file = find_video_file(video_id)

    filename = (
        video_file.name
        if video_file
        else f"{video_id}.mp4"
    )

    return video_summary_from_output(
        video_id,
        filename=filename,
        status="ready",
    )


# ============================================================
# EVENTS
# ============================================================

@app.get("/api/videos/{video_id}/events")
def get_events(
    video_id: str,
) -> list[dict[str, Any]]:

    output_dir = find_processed_dir(video_id)

    events_path = output_dir / "events.json"

    if not events_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Events are not available yet.",
        )

    try:
        return normalize_events(video_id)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read events: {exc}",
        )


# ============================================================
# METRICS
# ============================================================

@app.get("/api/videos/{video_id}/metrics")
def get_metrics(
    video_id: str,
) -> dict[str, Any]:

    output_dir = find_processed_dir(video_id)

    metrics_path = output_dir / "metrics.json"

    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Metrics are not available yet.",
        )

    try:
        return normalize_metrics(video_id)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read metrics: {exc}",
        )


# ============================================================
# VIDEO FILE
# ============================================================

@app.get("/api/videos/{video_id}/video")
def get_video_file(
    video_id: str,
):

    video_path = find_video_file(video_id)

    if video_path is None or not video_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Original video file not found.",
        )

    return FileResponse(
        path=str(video_path),
        filename=video_path.name,
        media_type="video/mp4",
    )


# ============================================================
# THUMBNAIL
# ============================================================

@app.get("/api/videos/{video_id}/thumbnail")
def get_thumbnail(
    video_id: str,
):

    output_dir = find_processed_dir(video_id)
    frames_dir = output_dir / "frames"

    if not frames_dir.exists():
        raise HTTPException(
            status_code=404,
            detail="Frames not available.",
        )

    frames = sorted(frames_dir.glob("*.jpg"))

    if not frames:
        raise HTTPException(
            status_code=404,
            detail="No thumbnail frame available.",
        )

    return FileResponse(
        path=str(frames[0]),
        media_type="image/jpeg",
    )


# ============================================================
# DELETE
# ============================================================

@app.delete("/api/videos/{video_id}")
def delete_video(
    video_id: str,
) -> dict[str, Any]:

    output_dir = find_processed_dir(video_id)

    video_path = find_video_file(video_id)

    deleted = False

    if output_dir.exists():
        shutil.rmtree(output_dir)
        deleted = True

    if video_path and video_path.exists():
        video_path.unlink()
        deleted = True

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Video not found.",
        )

    # Remove associated completed/failed jobs from memory.
    for job_id in list(jobs.keys()):
        if jobs[job_id].get("videoId") == video_id:
            del jobs[job_id]

    return {
        "success": True,
        "videoId": video_id,
        "message": "Video deleted.",
    }


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "service": "NCAI Multimodal Video Intelligence API",
        "status": "running",
        "docs": "/docs",
    }
