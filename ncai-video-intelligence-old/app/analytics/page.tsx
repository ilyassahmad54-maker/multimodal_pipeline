"use client";

import { useEffect, useState } from "react";
import { ChevronDown } from "lucide-react";
import { PageHeader } from "@/components/page-header";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { CoverageBars } from "@/components/charts/coverage-bars";
import { SentimentDonut } from "@/components/charts/sentiment-donut";
import { TopicBarChart } from "@/components/charts/topic-bar-chart";
import { FusionLineChart } from "@/components/charts/fusion-line-chart";
import { FaceActivityChart } from "@/components/charts/face-activity-chart";
import { EventDensityChart } from "@/components/charts/event-density-chart";
import { EmptyWorkspace, ErrorPanel } from "@/components/states";
import { getEvents, getMetrics, getVideos } from "@/lib/api";
import { VideoEvent, VideoMetrics, VideoSummary } from "@/lib/types";

export default function AnalyticsPage() {
  const [videos, setVideos] = useState<VideoSummary[] | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);

  useEffect(() => {
    getVideos().then((list) => {
      setVideos(list);
      const ready = list.find((v) => v.status === "ready");
      if (ready) setSelectedId(ready.id);
    });
  }, []);

  if (videos === null) {
    return (
      <div className="px-8 py-8 space-y-4">
        <Skeleton className="h-8 w-72" />
        <Skeleton className="h-96 w-full" />
      </div>
    );
  }

  const readyVideos = videos.filter((v) => v.status === "ready");

  if (readyVideos.length === 0) {
    return (
      <div>
        <PageHeader
          title="Analytics"
          subtitle="Interactive modality, sentiment, topic and fusion analytics per video."
        />
        <div className="px-8 pb-10">
          <EmptyWorkspace />
        </div>
      </div>
    );
  }

  const selected = readyVideos.find((v) => v.id === selectedId) ?? readyVideos[0];

  return (
    <div>
      <PageHeader
        title="Analytics"
        subtitle="Interactive modality, sentiment, topic and fusion analytics per video."
        actions={
          <div className="relative">
            <button
              onClick={() => setPickerOpen((v) => !v)}
              className="flex items-center gap-2 rounded-md border border-base-border bg-base-surface px-3 py-2 text-xs text-ink-muted hover:border-ink-faint/40"
            >
              {selected.displayName}
              <ChevronDown size={13} />
            </button>
            {pickerOpen && (
              <div className="absolute right-0 z-30 mt-1.5 w-64 overflow-hidden rounded-md border border-base-border bg-base-raised shadow-xl">
                {readyVideos.map((v) => (
                  <button
                    key={v.id}
                    onClick={() => {
                      setSelectedId(v.id);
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
        }
      />
      <div className="px-8 pb-10">
        <AnalyticsBody videoId={selected.id} />
      </div>
    </div>
  );
}

function AnalyticsBody({ videoId }: { videoId: string }) {
  const [events, setEvents] = useState<VideoEvent[] | null>(null);
  const [metrics, setMetrics] = useState<VideoMetrics | null>(null);
  const [error, setError] = useState(false);

  const load = () => {
    setError(false);
    setEvents(null);
    setMetrics(null);
    Promise.all([getEvents(videoId), getMetrics(videoId)])
      .then(([e, m]) => {
        setEvents(e);
        setMetrics(m);
      })
      .catch(() => setError(true));
  };

  useEffect(load, [videoId]);

  if (error) {
    return (
      <ErrorPanel
        title="Unable to retrieve analysis."
        description="Analytics data couldn't be loaded for this video."
        onRetry={load}
      />
    );
  }

  if (!events || !metrics) {
    return (
      <div className="grid grid-cols-2 gap-6">
        {Array.from({ length: 4 }).map((_, i) => (
          <Skeleton key={i} className="h-64" />
        ))}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <CardTitle>Modality Coverage</CardTitle>
          </CardHeader>
          <CardContent>
            <CoverageBars coverage={metrics.coverage} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Sentiment Analysis</CardTitle>
          </CardHeader>
          <CardContent>
            <SentimentDonut distribution={metrics.sentimentDistribution} />
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <CardTitle>Topic Analysis</CardTitle>
          </CardHeader>
          <CardContent>
            <TopicBarChart distribution={metrics.topicDistribution} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Fusion Analysis</CardTitle>
          </CardHeader>
          <CardContent>
            <FusionLineChart events={events} />
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <CardTitle>Face Activity</CardTitle>
          </CardHeader>
          <CardContent>
            <FaceActivityChart events={events} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Event Activity</CardTitle>
          </CardHeader>
          <CardContent>
            <EventDensityChart events={events} />
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
