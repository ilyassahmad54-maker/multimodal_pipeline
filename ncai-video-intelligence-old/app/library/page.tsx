"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { Download, ExternalLink, Trash2 } from "lucide-react";
import { PageHeader } from "@/components/page-header";
import { StatusBadge } from "@/components/status-badge";
import { EmptyWorkspace } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { deleteVideo, getMetrics, getVideos, subscribeToLibrary } from "@/lib/api";
import { VideoSummary } from "@/lib/types";
import { formatDate, formatTimecode } from "@/lib/utils";

export default function LibraryPage() {
  const [videos, setVideos] = useState<VideoSummary[] | null>(null);

  const load = () => getVideos().then(setVideos);

  useEffect(() => {
    load();
    return subscribeToLibrary(load);
  }, []);

  return (
    <div>
      <PageHeader
        title="Video Library"
        subtitle="Every video processed through the multimodal pipeline, ready to reopen or export."
      />
      <div className="px-8 pb-10">
        {videos === null ? (
          <div className="space-y-2">
            {Array.from({ length: 4 }).map((_, i) => (
              <Skeleton key={i} className="h-16 w-full" />
            ))}
          </div>
        ) : videos.length === 0 ? (
          <EmptyWorkspace />
        ) : (
          <div className="panel overflow-hidden">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-base-border bg-base-surface-2 text-xs text-ink-faint">
                  <th className="px-5 py-3 font-medium">Video</th>
                  <th className="px-5 py-3 font-medium">Duration</th>
                  <th className="px-5 py-3 font-medium">Events</th>
                  <th className="px-5 py-3 font-medium">Coverage</th>
                  <th className="px-5 py-3 font-medium">Date</th>
                  <th className="px-5 py-3 font-medium">Status</th>
                  <th className="px-5 py-3 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {videos.map((v) => (
                  <VideoRow key={v.id} video={v} onDeleted={load} />
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

function VideoRow({
  video,
  onDeleted,
}: {
  video: VideoSummary;
  onDeleted: () => void;
}) {
  const [busy, setBusy] = useState(false);

  const handleDelete = async () => {
    if (!confirm(`Delete "${video.displayName}"? This cannot be undone.`)) return;
    setBusy(true);
    await deleteVideo(video.id);
    setBusy(false);
    onDeleted();
  };

  const handleExport = async () => {
    const metrics = await getMetrics(video.id);
    const blob = new Blob(
      [JSON.stringify({ video, metrics }, null, 2)],
      { type: "application/json" }
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${video.displayName}-metrics.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <tr className="border-b border-base-border/60 last:border-0 hover:bg-base-surface-2/60 transition-colors">
      <td className="px-5 py-3.5 text-ink truncate max-w-[260px]">{video.displayName}</td>
      <td className="px-5 py-3.5 text-mono-num text-ink-muted">
        {formatTimecode(video.durationSeconds)}
      </td>
      <td className="px-5 py-3.5 text-mono-num text-ink-muted">{video.eventCount || "\u2014"}</td>
      <td className="px-5 py-3.5 text-mono-num text-ink-muted">
        {video.overallModalityCoverage !== null
          ? `${video.overallModalityCoverage.toFixed(1)}%`
          : "\u2014"}
      </td>
      <td className="px-5 py-3.5 text-ink-muted">{formatDate(video.uploadedAt)}</td>
      <td className="px-5 py-3.5">
        <StatusBadge status={video.status} />
      </td>
      <td className="px-5 py-3.5">
        <div className="flex items-center justify-end gap-1.5">
          {video.status === "ready" && (
            <Link href={`/timeline?v=${video.id}`}>
              <Button variant="ghost" size="icon" aria-label="Open">
                <ExternalLink size={14} />
              </Button>
            </Link>
          )}
          {video.status === "ready" && (
            <Button variant="ghost" size="icon" aria-label="Export" onClick={handleExport}>
              <Download size={14} />
            </Button>
          )}
          <Button
            variant="ghost"
            size="icon"
            aria-label="Delete"
            disabled={busy}
            onClick={handleDelete}
            className="hover:text-neg"
          >
            <Trash2 size={14} />
          </Button>
        </div>
      </td>
    </tr>
  );
}
