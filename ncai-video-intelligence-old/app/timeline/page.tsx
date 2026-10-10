"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { ChevronDown } from "lucide-react";
import { PageHeader } from "@/components/page-header";
import { VideoPlayer, VideoPlayerHandle } from "@/components/video-player";
import { Timeline } from "@/components/timeline";
import { EventPanel } from "@/components/event-panel";
import { EmptyWorkspace, ErrorPanel } from "@/components/states";
import { Skeleton } from "@/components/ui/skeleton";
import {
  getEvents,
  getMetrics,
  getVideo,
  getVideoStreamUrl,
  getVideos,
} from "@/lib/api";
import { VideoEvent, VideoSummary } from "@/lib/types";
import { formatTimecode } from "@/lib/utils";

export default function TimelinePage() {
  return (
    <Suspense fallback={null}>
      <TimelineContent />
    </Suspense>
  );
}

function TimelineContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const videoId = searchParams.get("v");

  const [videos, setVideos] = useState<VideoSummary[] | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);

  useEffect(() => {
    getVideos().then((list) => {
      setVideos(list);
      if (!videoId) {
        const readyVideo = list.find((v) => v.status === "ready");
        if (readyVideo) {
          router.replace(`/timeline?v=${readyVideo.id}`);
        }
      }
    });
  }, [videoId, router]);

  if (videos === null) {
    return (
      <div className="px-8 py-8 space-y-4">
        <Skeleton className="h-8 w-72" />
        <Skeleton className="h-[420px] w-full" />
      </div>
    );
  }

  if (videos.length === 0) {
    return (
      <div>
        <PageHeader
          title="Timeline Intelligence"
          subtitle="Synchronized multimodal timeline across vision, speech, sentiment, topics and fusion."
        />
        <div className="px-8 pb-10">
          <EmptyWorkspace />
        </div>
      </div>
    );
  }

  const readyVideos = videos.filter((v) => v.status === "ready");

  return (
    <div>
      <PageHeader
        title="Timeline Intelligence"
        subtitle="Synchronized multimodal timeline across vision, speech, sentiment, topics and fusion."
        actions={
          readyVideos.length > 0 ? (
            <div className="relative">
              <button
                onClick={() => setPickerOpen((v) => !v)}
                className="flex items-center gap-2 rounded-md border border-base-border bg-base-surface px-3 py-2 text-xs text-ink-muted hover:border-ink-faint/40"
              >
                {videos.find((v) => v.id === videoId)?.displayName ?? "Select a video"}
                <ChevronDown size={13} />
              </button>
              {pickerOpen && (
                <div className="absolute right-0 z-30 mt-1.5 w-64 overflow-hidden rounded-md border border-base-border bg-base-raised shadow-xl">
                  {readyVideos.map((v) => (
                    <button
                      key={v.id}
                      onClick={() => {
                        router.push(`/timeline?v=${v.id}`);
                        setPickerOpen(false);
                      }}
                      className="block w-full truncate px-3 py-2 text-left text-xs text-ink-muted hover:bg-base-surface-2 hover:text-ink"
                    >
                      {v.displayName}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : undefined
        }
      />
      <div className="px-8 pb-10">
        {videoId ? (
          <Workspace videoId={videoId} />
        ) : (
          <ErrorPanel
            title="No completed analyses yet"
            description="Videos are still processing. Check back once the pipeline finishes, or start a new analysis."
          />
        )}
      </div>
    </div>
  );
}

function Workspace({ videoId }: { videoId: string }) {
  const [video, setVideo] = useState<VideoSummary | null>(null);
  const [events, setEvents] = useState<VideoEvent[] | null>(null);
  const [selected, setSelected] = useState<VideoEvent | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [loadError, setLoadError] = useState(false);
  const playerRef = useRef<VideoPlayerHandle>(null);

  const load = () => {
    setLoadError(false);
    setVideo(null);
    setEvents(null);
    Promise.all([getVideo(videoId), getEvents(videoId)])
      .then(([v, e]) => {
        setVideo(v);
        setEvents(e);
        setSelected(e[0] ?? null);
      })
      .catch(() => setLoadError(true));
  };

  useEffect(load, [videoId]);

  if (loadError) {
    return (
      <ErrorPanel
        title="Unable to retrieve analysis."
        description="Something went wrong loading this video's intelligence data."
        onRetry={load}
      />
    );
  }

  if (!video || !events) {
    return (
      <div className="grid grid-cols-3 gap-6">
        <div className="col-span-2 space-y-4">
          <Skeleton className="aspect-video w-full" />
          <Skeleton className="h-40 w-full" />
        </div>
        <Skeleton className="h-[520px] w-full" />
      </div>
    );
  }

  const src = getVideoStreamUrl(videoId);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-3 gap-6">
        <div className="col-span-2 space-y-4">
          <VideoPlayer
            ref={playerRef}
            src={src}
            onTimeUpdate={setCurrentTime}
          />
          <div className="flex items-center justify-between text-xs text-ink-faint">
            <span>{video.displayName}</span>
            <span className="text-mono-num">
              {formatTimecode(currentTime)} / {formatTimecode(video.durationSeconds)}
            </span>
          </div>
        </div>
        <div className="col-span-1">
          <EventPanel event={selected} />
        </div>
      </div>

      <Timeline
        events={events}
        durationSeconds={video.durationSeconds}
        currentTime={currentTime}
        selectedEventId={selected?.id ?? null}
        onSelectEvent={(event) => {
          setSelected(event);
          setCurrentTime(event.startTime);
          playerRef.current?.seekTo(event.startTime);
        }}
      />
    </div>
  );
}
