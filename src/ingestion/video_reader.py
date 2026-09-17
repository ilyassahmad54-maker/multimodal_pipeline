from pathlib import Path
import json
import subprocess
import cv2


def _extract_audio(video_path: Path, output_wav: Path, sample_rate: int = 16000):
    """
    Extract mono PCM WAV audio using the system ffmpeg executable.
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]

    completed = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "FFmpeg audio extraction failed.\n"
            + completed.stderr[-3000:]
        )


def process_video(input_path: Path, output_root: Path, sample_fps: float = 1.0):
    input_path = input_path.resolve()
    output_root = output_root.resolve()

    video_id = input_path.stem
    video_dir = output_root / video_id
    frames_dir = video_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    duration = frame_count / fps if fps > 0 else 0.0

    if sample_fps <= 0:
        raise ValueError("sample_fps must be > 0")

    frame_interval = max(1, round(fps / sample_fps)) if fps > 0 else 1

    manifest = []
    frame_index = 0
    saved = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % frame_interval == 0:
            timestamp = frame_index / fps if fps > 0 else 0.0
            frame_name = f"frame_{saved:06d}_{timestamp:010.3f}.jpg"
            frame_path = frames_dir / frame_name

            success = cv2.imwrite(
                str(frame_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )

            if not success:
                raise RuntimeError(f"Could not save frame: {frame_path}")

            manifest.append(
                {
                    "frame_index": frame_index,
                    "sample_index": saved,
                    "timestamp_sec": round(timestamp, 3),
                    "path": str(frame_path.relative_to(video_dir)),
                }
            )

            saved += 1

        frame_index += 1

    cap.release()

    audio_path = video_dir / "audio.wav"
    _extract_audio(input_path, audio_path)

    metadata = {
        "video_id": video_id,
        "source_file": str(input_path),
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": duration,
        "sample_fps": sample_fps,
        "frames_sampled": saved,
        "audio_file": str(audio_path.relative_to(video_dir)),
    }

    with open(video_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    with open(video_dir / "frame_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return {
        "video_id": video_id,
        "metadata": metadata,
        "output_dir": str(video_dir),
    }
