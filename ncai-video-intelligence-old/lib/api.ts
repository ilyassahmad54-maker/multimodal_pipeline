import {
  AnalyzeJobStatus,
  ProcessingStage,
  PROCESSING_STAGE_ORDER,
  VideoEvent,
  VideoMetrics,
  VideoSummary,
} from "./types";

/**
 * API CLIENT LAYER
 * ---------------------------------------------------------------------
 * This is the single seam between the UI and the backend. Every function
 * below is written to match a real FastAPI endpoint 1:1 (see comments).
 * The bodies currently use an in-memory mock store + simulated latency so
 * the frontend runs standalone. To connect the real Python pipeline,
 * replace each function body with a `fetch(...)` call to the noted
 * endpoint — no UI component needs to change.
 *
 * Real endpoints:
 *   POST   /api/analyze                    -> analyzeVideo()
 *   GET    /api/videos                     -> getVideos()
 *   GET    /api/videos/{id}                -> getVideo()
 *   GET    /api/videos/{id}/events         -> getEvents()
 *   GET    /api/videos/{id}/metrics        -> getMetrics()
 *   GET    /api/videos/{id}/video          -> getVideoStreamUrl()
 *   DELETE /api/videos/{id}                -> deleteVideo()
 *   GET    /api/health                     -> getHealth()
 */

const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ??
  (process.env.NODE_ENV === "development" ? "http://localhost:8000" : "")).replace(/\/$/, "");
const USE_MOCK = false;

interface StoreRecord {
  summary: VideoSummary;
  metrics: VideoMetrics | null;
  events: VideoEvent[] | null;
  objectUrl: string | null;
}

// Module-level store: persists for the lifetime of the browser session.
const store = new Map<string, StoreRecord>();
const listeners = new Set<() => void>();

function notify() {
  listeners.forEach((fn) => fn());
}

function backendUrl(path: string): string {
  if (!API_BASE) {
    throw new Error("Video analysis is unavailable because the backend is not connected yet.");
  }
  return `${API_BASE}${path}`;
}

function normalizeSummary(summary: VideoSummary): VideoSummary {
  return {
    ...summary,
    thumbnailUrl: summary.thumbnailUrl
      ? backendUrl(summary.thumbnailUrl)
      : null,
    videoUrl: summary.videoUrl
      ? backendUrl(summary.videoUrl)
      : null,
  };
}

export function subscribeToLibrary(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function delay(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function genId(): string {
  return `vid_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

/** GET /api/health */
export async function getHealth(): Promise<{ status: "online" | "offline" }> {
  if (USE_MOCK) {
    await delay(120);
    return { status: "online" };
  }
  const res = await fetch(backendUrl("/api/health"));
  if (!res.ok) return { status: "offline" };
  const data = await res.json();
  return { status: data.status === "ok" ? "online" : "offline" };
}

/** GET /api/videos */
export async function getVideos(): Promise<VideoSummary[]> {
  if (USE_MOCK) {
    await delay(150);
    return Array.from(store.values())
      .map((r) => r.summary)
      .sort(
        (a, b) =>
          new Date(b.uploadedAt).getTime() - new Date(a.uploadedAt).getTime()
      );
  }
  const res = await fetch(backendUrl("/api/videos"));
  return (await res.json()).map(normalizeSummary);
}

/** GET /api/videos/{id} */
export async function getVideo(id: string): Promise<VideoSummary | null> {
  if (USE_MOCK) {
    await delay(100);
    return store.get(id)?.summary ?? null;
  }
  const res = await fetch(backendUrl(`/api/videos/${id}`));
  if (!res.ok) return null;
  return normalizeSummary(await res.json());
}

/** GET /api/videos/{id}/events */
export async function getEvents(id: string): Promise<VideoEvent[]> {
  if (USE_MOCK) {
    await delay(180);
    return store.get(id)?.events ?? [];
  }
  const res = await fetch(backendUrl(`/api/videos/${id}/events`));
  return res.json();
}

/** GET /api/videos/{id}/metrics */
export async function getMetrics(id: string): Promise<VideoMetrics | null> {
  if (USE_MOCK) {
    await delay(180);
    return store.get(id)?.metrics ?? null;
  }
  const res = await fetch(backendUrl(`/api/videos/${id}/metrics`));
  if (!res.ok) return null;
  return res.json();
}

/** GET /api/videos/{id}/video — returns a playable source URL */
export function getVideoStreamUrl(id: string): string | null {
  if (USE_MOCK) {
    return store.get(id)?.objectUrl ?? null;
  }
  return backendUrl(`/api/videos/${id}/video`);
}

/** DELETE /api/videos/{id} */
export async function deleteVideo(id: string): Promise<void> {
  if (USE_MOCK) {
    await delay(150);
    const record = store.get(id);
    if (record?.objectUrl) URL.revokeObjectURL(record.objectUrl);
    store.delete(id);
    notify();
    return;
  }
  await fetch(backendUrl(`/api/videos/${id}`), { method: "DELETE" });
}

/**
 * POST /api/analyze
 * Uploads a video and runs it through the pipeline. In mock mode this
 * simulates each pipeline stage with realistic timing and reports
 * progress via onProgress so the UI can render a live pipeline view.
 */
export async function analyzeVideo(
  file: File,
  onProgress?: (status: AnalyzeJobStatus) => void
): Promise<VideoSummary> {
  const id = genId();

  if (!USE_MOCK) {
    async function uploadRequest(path: string, options: RequestInit) {
      const url = backendUrl(path);
      const response = await fetch(url, options).catch(() => {
        throw new Error("Could not reach the video analysis server. Check that the Mac backend and tunnel are running.");
      });
      if (!response.ok) {
        const error = await response.json().catch(() => null);
        if (typeof error?.detail === "string") throw new Error(error.detail);
        throw new Error(`Upload failed with status ${response.status}`);
      }
      return response.json();
    }

    // Keep each request small enough for the free HTTPS tunnel.
    const upload: { uploadId: string; chunkSize: number } = await uploadRequest("/api/uploads", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, size: file.size }),
    });
    if (!Number.isSafeInteger(upload.chunkSize) || upload.chunkSize <= 0) {
      throw new Error("The server returned an invalid upload chunk size.");
    }
    for (let offset = 0, index = 0; offset < file.size; offset += upload.chunkSize, index++) {
      await uploadRequest(`/api/uploads/${upload.uploadId}/chunks/${index}`, {
        method: "PUT", body: file.slice(offset, offset + upload.chunkSize),
      });
      onProgress?.({ videoId: id, stage: "uploading",
        progress: Math.round((Math.min(offset + upload.chunkSize, file.size) / file.size) * 100) });
    }
    const job: { jobId: string; videoId: string } = await uploadRequest(
      `/api/uploads/${upload.uploadId}/complete`, { method: "POST" }
    );

    while (true) {
      await delay(1000);

      const statusResponse = await fetch(
        backendUrl(`/api/analyze/${job.jobId}`)
      );

      if (!statusResponse.ok) {
        throw new Error("Could not read analysis status");
      }

      const status = (await statusResponse.json()) as AnalyzeJobStatus;
      onProgress?.(status);

      if (status.stage === "failed") {
        throw new Error(status.message || "Video processing failed");
      }

      if (status.stage === "complete") {
        const summary = await getVideo(job.videoId);

        if (!summary) {
          throw new Error("Analysis completed without a video result");
        }

        return summary;
      }
    }
  }

  const objectUrl = URL.createObjectURL(file);
  const durationSeconds = await readVideoDuration(objectUrl);

  const summary: VideoSummary = {
    id,
    filename: file.name,
    displayName: file.name.replace(/\.[^/.]+$/, ""),
    durationSeconds,
    uploadedAt: new Date().toISOString(),
    status: "processing",
    currentStage: "uploading",
    eventCount: 0,
    overallModalityCoverage: null,
    thumbnailUrl: null,
    videoUrl: objectUrl,
  };

  store.set(id, { summary, metrics: null, events: null, objectUrl });
  notify();

  const stages = PROCESSING_STAGE_ORDER.filter((s) => s !== "complete");
  for (let i = 0; i < stages.length; i++) {
    const stage = stages[i];
    summary.currentStage = stage;
    notify();
    onProgress?.({
      videoId: id,
      stage,
      progress: Math.round(((i + 1) / stages.length) * 100),
    });
    await delay(stageDuration(stage));
  }

  const events: VideoEvent[] = [];
  const metrics: VideoMetrics | null = null;

  summary.status = "ready";
  summary.currentStage = "complete";
  summary.eventCount = events.length;
  summary.overallModalityCoverage = null;

  store.set(id, { summary, metrics, events, objectUrl });
  notify();
  onProgress?.({ videoId: id, stage: "complete", progress: 100 });

  return summary;
}

function stageDuration(stage: ProcessingStage): number {
  const timings: Partial<Record<ProcessingStage, number>> = {
    uploading: 500,
    ingestion: 450,
    frame_extraction: 700,
    face_analysis: 900,
    speech_transcription: 1100,
    sentiment_analysis: 500,
    topic_detection: 600,
    event_synchronization: 450,
    multimodal_fusion: 650,
    summary_generation: 550,
  };
  return timings[stage] ?? 400;
}

function readVideoDuration(objectUrl: string): Promise<number> {
  return new Promise((resolve) => {
    const videoEl = document.createElement("video");
    videoEl.preload = "metadata";
    videoEl.onloadedmetadata = () => {
      const d = Number.isFinite(videoEl.duration) ? videoEl.duration : 60;
      resolve(d);
    };
    videoEl.onerror = () => resolve(60);
    videoEl.src = objectUrl;
  });
}
