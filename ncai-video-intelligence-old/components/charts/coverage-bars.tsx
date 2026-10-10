"use client";

import { CoverageMap, Modality } from "@/lib/types";

const MODALITY_META: Record<Modality, { label: string; color: string }> = {
  vision: { label: "Vision", color: "#6C9BF5" },
  speech: { label: "Speech", color: "#5FCBC0" },
  sentiment: { label: "Sentiment", color: "#E3A23C" },
  topics: { label: "Topics", color: "#B18CF2" },
  summary: { label: "Summary", color: "#8FA0B5" },
  fusion: { label: "Fusion", color: "#F2799A" },
};

const ORDER: Modality[] = [
  "vision",
  "speech",
  "sentiment",
  "topics",
  "summary",
  "fusion",
];

export function CoverageBars({ coverage }: { coverage: CoverageMap }) {
  return (
    <div className="space-y-3.5">
      {ORDER.map((key) => {
        const meta = MODALITY_META[key];
        const pct = coverage[key]?.percentage ?? 0;
        return (
          <div key={key}>
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="text-ink-muted">{meta.label}</span>
              <span className="text-mono-num text-ink-faint">
                {pct.toFixed(1)}%
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-base-raised">
              <div
                className="h-full rounded-full transition-all duration-700 ease-out"
                style={{ width: `${pct}%`, backgroundColor: meta.color }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
