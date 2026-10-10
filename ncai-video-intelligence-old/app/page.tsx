"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  Film,
  Waves,
  Eye,
  Mic,
  Smile,
  Tag,
  GitMerge,
} from "lucide-react";
import { PageHeader } from "@/components/page-header";
import { MetricCard } from "@/components/metric-card";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { CoverageBars } from "@/components/charts/coverage-bars";
import { SentimentDonut } from "@/components/charts/sentiment-donut";
import { TopicBarChart } from "@/components/charts/topic-bar-chart";
import { FusionOverviewChart } from "@/components/charts/fusion-overview-chart";
import { StatusBadge } from "@/components/status-badge";
import { EmptyWorkspace } from "@/components/states";
import { Skeleton } from "@/components/ui/skeleton";
import { InfoTip } from "@/components/ui/tooltip";
import { getMetrics, getVideos } from "@/lib/api";
import { CoverageMap, Modality, VideoMetrics, VideoSummary } from "@/lib/types";
import { formatDate, formatTimecode } from "@/lib/utils";

const COVERAGE_TOOLTIP =
  "Coverage indicates whether a usable modality output was generated for temporal events. It is not supervised prediction accuracy.";

export default function OverviewPage() {
  const [videos, setVideos] = useState<VideoSummary[] | null>(null);
  const [metricsById, setMetricsById] = useState<Record<string, VideoMetrics>>({});

  useEffect(() => {
    getVideos().then(async (list) => {
      setVideos(list);
      const readyVideos = list.filter((v) => v.status === "ready");
      const entries = await Promise.all(
        readyVideos.map(async (v) => [v.id, await getMetrics(v.id)] as const)
      );
      const map: Record<string, VideoMetrics> = {};
      entries.forEach(([id, m]) => {
        if (m) map[id] = m;
      });
      setMetricsById(map);
    });
  }, []);

  if (videos === null) {
    return (
      <div className="px-8 py-8 space-y-6">
        <Skeleton className="h-8 w-96" />
        <div className="grid grid-cols-7 gap-4">
          {Array.from({ length: 7 }).map((_, i) => (
            <Skeleton key={i} className="h-28" />
          ))}
        </div>
        <Skeleton className="h-72 w-full" />
      </div>
    );
  }

  if (videos.length === 0) {
    return (
      <div>
        <PageHeader
          title="Video Intelligence Overview"
          subtitle="Multimodal analysis across vision, speech, sentiment, topics and temporal fusion."
        />
        <div className="px-8 pb-10">
          <EmptyWorkspace />
        </div>
      </div>
    );
  }

  const metricsList = Object.values(metricsById);
  const agg = aggregate(videos, metricsList);

  return (
    <div>
      <PageHeader
        title="Video Intelligence Overview"
        subtitle="Multimodal analysis across vision, speech, sentiment, topics and temporal fusion."
      />

      <div className="px-8 pb-10 space-y-6">
        {/* Metric cards */}
        <div className="grid grid-cols-7 gap-3">
          <MetricCard
            label="Videos Analyzed"
            value={String(agg.videosAnalyzed)}
            icon={Film}
            accentClassName="bg-base-raised border-base-border text-ink-muted"
          />
          <MetricCard
            label="Total Events"
            value={String(agg.totalEvents)}
            icon={Waves}
            accentClassName="bg-base-raised border-base-border text-ink-muted"
          />
          <MetricCard
            label="Vision Coverage"
            value={`${agg.coverage.vision.toFixed(0)}%`}
            icon={Eye}
            accentClassName="bg-vision/10 border-vision/30 text-vision"
            tooltip={COVERAGE_TOOLTIP}
          />
          <MetricCard
            label="Speech Coverage"
            value={`${agg.coverage.speech.toFixed(0)}%`}
            icon={Mic}
            accentClassName="bg-speech/10 border-speech/30 text-speech"
            tooltip={COVERAGE_TOOLTIP}
          />
          <MetricCard
            label="Sentiment Coverage"
            value={`${agg.coverage.sentiment.toFixed(0)}%`}
            icon={Smile}
            accentClassName="bg-sentiment/10 border-sentiment/30 text-sentiment"
            tooltip={COVERAGE_TOOLTIP}
          />
          <MetricCard
            label="Topic Coverage"
            value={`${agg.coverage.topics.toFixed(0)}%`}
            icon={Tag}
            accentClassName="bg-topics/10 border-topics/30 text-topics"
            tooltip={COVERAGE_TOOLTIP}
          />
          <MetricCard
            label="Fusion Coverage"
            value={`${agg.coverage.fusion.toFixed(0)}%`}
            icon={GitMerge}
            accentClassName="bg-fusion/10 border-fusion/30 text-fusion"
            tooltip={COVERAGE_TOOLTIP}
          />
        </div>

        <div className="flex items-center gap-1.5 text-[11px] text-ink-faint">
          Coverage metrics reflect modality output availability
          <InfoTip label={COVERAGE_TOOLTIP} />
        </div>

        {/* Recent analyses + sentiment */}
        <div className="grid grid-cols-3 gap-6">
          <Card className="col-span-2">
            <CardHeader>
              <CardTitle>Recent video analyses</CardTitle>
            </CardHeader>
            <CardContent className="space-y-1">
              {videos.slice(0, 5).map((v) => (
                <Link
                  key={v.id}
                  href={v.status === "ready" ? `/timeline?v=${v.id}` : "/library"}
                  className="flex items-center justify-between rounded-md px-2 py-2.5 -mx-2 hover:bg-base-surface-2 transition-colors"
                >
                  <div className="min-w-0">
                    <div className="truncate text-sm text-ink">{v.displayName}</div>
                    <div className="text-xs text-ink-faint">
                      {formatDate(v.uploadedAt)} \u00b7 {formatTimecode(v.durationSeconds)}
                    </div>
                  </div>
                  <StatusBadge status={v.status} />
                </Link>
              ))}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Sentiment distribution</CardTitle>
            </CardHeader>
            <CardContent>
              <SentimentDonut distribution={agg.sentimentDistribution} />
            </CardContent>
          </Card>
        </div>

        {/* Coverage + topics */}
        <div className="grid grid-cols-3 gap-6">
          <Card>
            <CardHeader>
              <CardTitle>Modality coverage</CardTitle>
            </CardHeader>
            <CardContent>
              <CoverageBars coverage={agg.coverageMap} />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Topic distribution</CardTitle>
            </CardHeader>
            <CardContent>
              <TopicBarChart distribution={agg.topicDistribution} />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Fusion evidence overview</CardTitle>
            </CardHeader>
            <CardContent>
              <FusionOverviewChart data={agg.fusionByVideo} />
            </CardContent>
          </Card>
        </div>

        {/* Recent analysis table */}
        <Card>
          <CardHeader>
            <CardTitle>Recent analyses</CardTitle>
          </CardHeader>
          <CardContent className="pt-3">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-base-border text-xs text-ink-faint">
                  <th className="pb-2 font-medium">Video</th>
                  <th className="pb-2 font-medium">Duration</th>
                  <th className="pb-2 font-medium">Events</th>
                  <th className="pb-2 font-medium">Coverage</th>
                  <th className="pb-2 font-medium">Date</th>
                  <th className="pb-2 font-medium">Status</th>
                </tr>
              </thead>
              <tbody>
                {videos.map((v) => (
                  <tr key={v.id} className="border-b border-base-border/60 last:border-0">
                    <td className="py-2.5 text-ink truncate max-w-[220px]">
                      <Link href={v.status === "ready" ? `/reports/${v.id}` : "/library"} className="hover:text-signal transition-colors">
                        {v.displayName}
                      </Link>
                    </td>
                    <td className="py-2.5 text-mono-num text-ink-muted">
                      {formatTimecode(v.durationSeconds)}
                    </td>
                    <td className="py-2.5 text-mono-num text-ink-muted">{v.eventCount || "\u2014"}</td>
                    <td className="py-2.5 text-mono-num text-ink-muted">
                      {v.overallModalityCoverage !== null
                        ? `${v.overallModalityCoverage.toFixed(1)}%`
                        : "\u2014"}
                    </td>
                    <td className="py-2.5 text-ink-muted">{formatDate(v.uploadedAt)}</td>
                    <td className="py-2.5">
                      <StatusBadge status={v.status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function aggregate(videos: VideoSummary[], metricsList: VideoMetrics[]) {
  const videosAnalyzed = videos.filter((v) => v.status === "ready").length;
  const totalEvents = metricsList.reduce((sum, m) => sum + m.events, 0);

  const coverageSums: Record<Modality, { weighted: number; weight: number }> = {
    vision: { weighted: 0, weight: 0 },
    speech: { weighted: 0, weight: 0 },
    sentiment: { weighted: 0, weight: 0 },
    topics: { weighted: 0, weight: 0 },
    summary: { weighted: 0, weight: 0 },
    fusion: { weighted: 0, weight: 0 },
  };

  const sentimentDistribution = { positive: 0, neutral: 0, negative: 0 };
  const topicDistribution: Record<string, number> = {};
  const fusionByVideo: { name: string; avgFusion: number }[] = [];

  metricsList.forEach((m) => {
    (Object.keys(coverageSums) as Modality[]).forEach((mod) => {
      const c = m.coverage[mod];
      coverageSums[mod].weighted += c.percentage * m.events;
      coverageSums[mod].weight += m.events;
    });
    sentimentDistribution.positive += m.sentimentDistribution.positive;
    sentimentDistribution.neutral += m.sentimentDistribution.neutral;
    sentimentDistribution.negative += m.sentimentDistribution.negative;
    Object.entries(m.topicDistribution).forEach(([topic, count]) => {
      topicDistribution[topic] = (topicDistribution[topic] ?? 0) + count;
    });
    if (m.averageFusionConfidence !== null) {
      const video = videos.find((v) => v.id === m.videoId);
      fusionByVideo.push({
        name: video?.displayName.slice(0, 14) ?? m.videoId,
        avgFusion: m.averageFusionConfidence,
      });
    }
  });

  const coverage: Record<Modality, number> = {
    vision: pct(coverageSums.vision),
    speech: pct(coverageSums.speech),
    sentiment: pct(coverageSums.sentiment),
    topics: pct(coverageSums.topics),
    summary: pct(coverageSums.summary),
    fusion: pct(coverageSums.fusion),
  };

  const coverageMap: CoverageMap = {
    vision: { events: 0, percentage: coverage.vision },
    speech: { events: 0, percentage: coverage.speech },
    sentiment: { events: 0, percentage: coverage.sentiment },
    topics: { events: 0, percentage: coverage.topics },
    summary: { events: 0, percentage: coverage.summary },
    fusion: { events: 0, percentage: coverage.fusion },
  };

  return {
    videosAnalyzed,
    totalEvents,
    coverage,
    coverageMap,
    sentimentDistribution,
    topicDistribution,
    fusionByVideo: fusionByVideo.slice(0, 6),
  };
}

function pct({ weighted, weight }: { weighted: number; weight: number }) {
  return weight > 0 ? weighted / weight : 0;
}
