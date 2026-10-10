"""Verify the public tunnel, chunked upload, inference, and result endpoints."""
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / ".local-demo"


def main():
    url = re.search(r"https://[a-z-]+\.trycloudflare\.com", (STATE / "tunnel.log").read_text()).group()
    session = requests.Session()
    origin = "https://ncai-video-intelligence-old.vercel.app"
    health = session.get(url + "/api/health", headers={"Origin": origin}, timeout=60)
    health.raise_for_status()
    assert health.json()["status"] == "ok"
    assert health.headers["Access-Control-Allow-Origin"] == origin
    print("Public health and CORS passed.", flush=True)
    video = STATE / "speech-test.mp4"
    response = session.post(url + "/api/uploads", json={"filename": video.name, "size": video.stat().st_size}, timeout=60)
    response.raise_for_status()
    upload = response.json()
    with video.open("rb") as source:
        index = 0
        while chunk := source.read(min(upload["chunkSize"], 32 * 1024)):
            response = session.put(url + f"/api/uploads/{upload['uploadId']}/chunks/{index}", data=chunk, timeout=60)
            response.raise_for_status()
            index += 1
    response = session.post(url + f"/api/uploads/{upload['uploadId']}/complete", timeout=60)
    response.raise_for_status()
    job = response.json()
    print(f"Uploaded through public tunnel in {index} chunks; analysis started.", flush=True)
    previous = None
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        response = session.get(url + f"/api/analyze/{job['jobId']}", timeout=60)
        response.raise_for_status()
        status = response.json()
        if status["stage"] != previous:
            print("Analysis stage: " + status["stage"], flush=True)
            previous = status["stage"]
        if status["stage"] == "failed":
            raise RuntimeError(status.get("message"))
        if status["stage"] == "complete":
            break
        time.sleep(5)
    else:
        raise RuntimeError("Analysis did not complete within ten minutes.")
    base = url + f"/api/videos/{job['videoId']}"
    results = {}
    for suffix in ["", "/events", "/metrics"]:
        response = session.get(base + suffix, timeout=60)
        response.raise_for_status()
        results[suffix or "summary"] = response.json()
    playback = session.get(base + "/video", headers={"Range": "bytes=0-1023"}, timeout=60)
    assert playback.status_code in {200, 206}
    result = {"backendUrl": url, "job": job, "status": "passed",
              "eventCount": len(results["/events"]), "chunks": index}
    (STATE / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Public analysis, events, metrics, and video playback passed.", flush=True)


if __name__ == "__main__":
    main()
