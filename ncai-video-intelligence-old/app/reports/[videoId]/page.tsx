"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { Download, FileJson, FileSpreadsheet, ArrowLeft } from "lucide-react";
import { PageHeader } from "@/components/page-header";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { CoverageBars } from "@/components/charts/coverage-bars";
import { SentimentDonut } from "@/components/charts/sentiment-donut";
import { TopicBarChart } from "@/components/charts/topic-bar-chart";
import { EventDensityChart } from "@/components/charts/event-density-chart";
import { ErrorPanel } from "@/components/states";
import { getEvents, getMetrics, getVideo } from "@/lib/api";
import { VideoEvent, VideoMetrics, VideoSummary } from "@/lib/types";
import { formatDate, formatTimecode } from "@/lib/utils";

export default function ReportPage({ params }: { params: { videoId: string } }) {
  const { videoId } = params;
  const [video, setVideo] = useState<VideoSummary | null>(null);
  const [metrics, setMetrics] = useState<VideoMetrics | null>(null);
  const [events, setEvents] = useState<VideoEvent[] | null>(null);
  const [error, setError] = useState(false);

  const load = () => {
    setError(false);
    setVideo(null);
    Promise.all([getVideo(videoId), getMetrics(videoId), getEvents(videoId)])
      .then(([v, m, e]) => {
        if (!v) {
          setError(true);
          return;
        }
        setVideo(v);
        setMetrics(m);
        setEvents(e);
      })
      .catch(() => setError(true));
  };

  useEffect(load, [videoId]);

  if (error) {
    return (
      <div>
        <PageHeader title="Reports" />
        <div className="px-8 pb-10">
          <ErrorPanel
            title="Unable to retrieve analysis."
            description="This report could not be loaded. It may have been deleted."
            onRetry={load}
          />
        </div>
      </div>
    );
  }

  if (!video || !metrics || !events) {
    return (
      <div className="px-8 py-8 space-y-4">
        <Skeleton className="h-8 w-96" />
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }

  const exportJson = () => {
    downloadBlob(
      JSON.stringify({ video, metrics, events }, null, 2),
      `${video.displayName}-report.json`,
      "application/json"
    );
  };

  const exportCsv = () => {
    const header = [
      "event_index",
      "start_time",
      "end_time",
      "faces_detected",
      "transcript",
      "sentiment",
      "topics",
      "summary",
      "fusion_evidence_strength",
      "dominant_modality",
    ];
    const rows = events.map((e) => [
      e.index,
      e.startTime,
      e.endTime,
      e.vision?.faces.length ?? 0,
      csvSafe(e.speech?.transcript ?? ""),
      e.sentiment?.label ?? "",
      csvSafe((e.topics ?? []).map((t) => t.label).join("; ")),
      csvSafe(e.summary?.text ?? ""),
      e.fusion?.evidenceStrength ?? "",
      e.fusion?.dominantModality ?? "",
    ]);
    const csv = [header, ...rows].map((r) => r.join(",")).join("\n");
    downloadBlob(csv, `${video.displayName}-events.csv`, "text/csv");
  };

  return (
    <div>
      <PageHeader
        title={video.displayName}
        subtitle="Intelligence report"
        actions={
          <div className="flex items-center gap-2">
            <Button variant="outline" size="sm" onClick={exportJson}>
              <FileJson size={13} />
              Export JSON
            </Button>
            <Button variant="outline" size="sm" onClick={exportCsv}>
              <FileSpreadsheet size={13} />
              Export CSV
            </Button>
            <Button variant="secondary" size="sm" title="PDF export is not yet connected to the pipeline">
              <Download size={13} />
              Generate PDF Report
            </Button>
          </div>
        }
      />

      <div className="px-8 pb-10 space-y-6">
        <Link href="/reports" className="inline-flex items-center gap-1.5 text-xs text-ink-faint hover:text-ink-muted">
          <ArrowLeft size={13} />
          Back to reports
        </Link>

        <div className="grid grid-cols-4 gap-4">
          <Stat label="Duration" value={formatTimecode(video.durationSeconds)} />
          <Stat label="Events" value={String(metrics.events)} />
          <Stat
            label="Avg. Fusion Evidence"
            value={metrics.averageFusionConfidence !== null ? metrics.averageFusionConfidence.toFixed(2) : "\u2014"}
          />
          <Stat
            label="Avg. Faces / Event"
            value={metrics.averageFacesPerEvent !== null ? metrics.averageFacesPerEvent.toFixed(2) : "\u2014"}
          />
        </div>

        <div className="grid grid-cols-3 gap-6">
          <Card>
            <CardHeader>
              <CardTitle>Modality coverage</CardTitle>
            </CardHeader>
            <CardContent>
              <CoverageBars coverage={metrics.coverage} />
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle>Sentiment distribution</CardTitle>
            </CardHeader>
            <CardContent>
              <SentimentDonut distribution={metrics.sentimentDistribution} />
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle>Topic distribution</CardTitle>
            </CardHeader>
            <CardContent>
              <TopicBarChart distribution={metrics.topicDistribution} />
            </CardContent>
          </Card>
        </div>

        <Card>
          <CardHeader>
            <CardTitle>Event timeline</CardTitle>
          </CardHeader>
          <CardContent>
            <EventDensityChart events={events} />
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Video information</CardTitle>
          </CardHeader>
          <CardContent className="grid grid-cols-3 gap-4 text-sm">
            <InfoRow label="Filename" value={video.filename} />
            <InfoRow label="Uploaded" value={formatDate(video.uploadedAt)} />
            <InfoRow label="Overall coverage" value={`${metrics.overallModalityCoverage.toFixed(1)}%`} />
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <Card className="p-4">
      <div className="text-2xl font-semibold text-mono-num text-ink">{value}</div>
      <div className="mt-1 text-xs text-ink-faint">{label}</div>
    </Card>
  );
}

function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-xs text-ink-faint">{label}</div>
      <div className="mt-1 text-ink-muted">{value}</div>
    </div>
  );
}

function csvSafe(value: string): string {
  if (value.includes(",") || value.includes('"') || value.includes("\n")) {
    return `"${value.replace(/"/g, '""')}"`;
  }
  return value;
}

function downloadBlob(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
