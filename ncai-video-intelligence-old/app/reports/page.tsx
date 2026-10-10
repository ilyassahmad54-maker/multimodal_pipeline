"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { FileText, ChevronRight } from "lucide-react";
import { PageHeader } from "@/components/page-header";
import { Card } from "@/components/ui/card";
import { StatusBadge } from "@/components/status-badge";
import { EmptyWorkspace } from "@/components/states";
import { Skeleton } from "@/components/ui/skeleton";
import { getVideos } from "@/lib/api";
import { VideoSummary } from "@/lib/types";
import { formatDate, formatTimecode } from "@/lib/utils";

export default function ReportsPage() {
  const [videos, setVideos] = useState<VideoSummary[] | null>(null);

  useEffect(() => {
    getVideos().then(setVideos);
  }, []);

  return (
    <div>
      <PageHeader
        title="Reports"
        subtitle="Generate a detailed intelligence report for any analyzed video."
      />
      <div className="px-8 pb-10">
        {videos === null ? (
          <div className="space-y-2">
            {Array.from({ length: 3 }).map((_, i) => (
              <Skeleton key={i} className="h-16 w-full" />
            ))}
          </div>
        ) : videos.length === 0 ? (
          <EmptyWorkspace />
        ) : (
          <div className="space-y-2">
            {videos
              .filter((v) => v.status === "ready")
              .map((v) => (
                <Link key={v.id} href={`/reports/${v.id}`}>
                  <Card className="flex items-center justify-between px-5 py-4 hover:border-ink-faint/40 transition-colors">
                    <div className="flex items-center gap-3.5 min-w-0">
                      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-base-raised border border-base-border text-ink-faint">
                        <FileText size={15} strokeWidth={1.5} />
                      </div>
                      <div className="min-w-0">
                        <div className="truncate text-sm text-ink">{v.displayName}</div>
                        <div className="text-xs text-ink-faint">
                          {formatDate(v.uploadedAt)} \u00b7 {formatTimecode(v.durationSeconds)} \u00b7{" "}
                          {v.eventCount} events
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center gap-3 shrink-0">
                      <StatusBadge status={v.status} />
                      <ChevronRight size={15} className="text-ink-faint" />
                    </div>
                  </Card>
                </Link>
              ))}
            {videos.some((v) => v.status !== "ready") && (
              <p className="pt-2 text-xs text-ink-faint">
                Videos still processing will appear here once their analysis completes.
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
