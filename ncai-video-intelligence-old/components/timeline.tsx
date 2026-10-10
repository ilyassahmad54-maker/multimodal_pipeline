"use client";

import { useMemo, useRef } from "react";
import { VideoEvent } from "@/lib/types";
import { formatTimecode, cn } from "@/lib/utils";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";

const SENTIMENT_COLOR: Record<string, string> = {
  positive: "#5FCBA6",
  neutral: "#8891A0",
  negative: "#E5768A",
};

interface TimelineProps {
  events: VideoEvent[];
  durationSeconds: number;
  currentTime: number;
  selectedEventId: string | null;
  onSelectEvent: (event: VideoEvent) => void;
}

const TRACKS = ["FACE", "SPEECH", "SENTIMENT", "TOPICS", "FUSION"] as const;

export function Timeline({
  events,
  durationSeconds,
  currentTime,
  selectedEventId,
  onSelectEvent,
}: TimelineProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const duration = durationSeconds || 1;
  const playheadPct = Math.min(100, (currentTime / duration) * 100);

  const ticks = useMemo(() => {
    const tickCount = 6;
    return Array.from({ length: tickCount + 1 }).map((_, i) => (i / tickCount) * duration);
  }, [duration]);

  return (
    <div className="panel p-5">
      <div className="mb-3 flex items-center justify-between">
        <span className="text-xs font-medium text-ink-muted">Multimodal Timeline</span>
        <span className="text-[11px] text-mono-num text-ink-faint">
          {formatTimecode(0)} \u2014 {formatTimecode(durationSeconds)}
        </span>
      </div>

      {/* Ruler */}
      <div className="relative mb-2 h-4 border-b border-base-border">
        {ticks.map((t, i) => (
          <span
            key={i}
            className="absolute -translate-x-1/2 text-[10px] text-mono-num text-ink-faint"
            style={{ left: `${(t / duration) * 100}%` }}
          >
            {formatTimecode(t)}
          </span>
        ))}
      </div>

      <div ref={containerRef} className="relative">
        {/* Playhead */}
        <div
          className="pointer-events-none absolute top-0 z-20 h-full w-px bg-signal"
          style={{ left: `${playheadPct}%` }}
        >
          <div className="absolute -top-1 -translate-x-1/2 h-2 w-2 rounded-full bg-signal shadow-[0_0_8px_rgba(227,162,60,0.7)]" />
        </div>

        <div className="space-y-2.5">
          {TRACKS.map((track) => (
            <div key={track} className="flex items-center gap-3">
              <div className="w-16 shrink-0 text-[10px] font-medium tracking-wide text-ink-faint">
                {track}
              </div>
              <div className="relative h-6 flex-1 rounded-md bg-base-raised/60">
                {events.map((event) => (
                  <TimelineSegment
                    key={event.id}
                    track={track}
                    event={event}
                    duration={duration}
                    selected={event.id === selectedEventId}
                    onSelect={() => onSelectEvent(event)}
                  />
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function TimelineSegment({
  track,
  event,
  duration,
  selected,
  onSelect,
}: {
  track: (typeof TRACKS)[number];
  event: VideoEvent;
  duration: number;
  selected: boolean;
  onSelect: () => void;
}) {
  const leftPct = (event.startTime / duration) * 100;
  const widthPct = Math.max(
    0.6,
    ((event.endTime - event.startTime) / duration) * 100
  );

  const { present, color, tip } = segmentInfo(track, event);

  return (
    <Tooltip delayDuration={100}>
      <TooltipTrigger asChild>
        <button
          type="button"
          onClick={onSelect}
          className={cn(
            "absolute top-0.5 h-5 rounded-[3px] transition-all duration-150",
            present ? "opacity-90 hover:opacity-100" : "opacity-15",
            selected && "ring-2 ring-signal ring-offset-1 ring-offset-base-surface z-10"
          )}
          style={{
            left: `${leftPct}%`,
            width: `${widthPct}%`,
            backgroundColor: present ? color : "#2A2F36",
          }}
          aria-label={`Event ${event.index}, ${track.toLowerCase()}`}
        />
      </TooltipTrigger>
      <TooltipContent side="top">
        <div className="font-medium text-ink text-xs mb-0.5">
          Event {event.index} \u00b7 {formatTimecode(event.startTime)}\u2013{formatTimecode(event.endTime)}
        </div>
        <div>{tip}</div>
      </TooltipContent>
    </Tooltip>
  );
}

function segmentInfo(
  track: (typeof TRACKS)[number],
  event: VideoEvent
): { present: boolean; color: string; tip: string } {
  switch (track) {
    case "FACE": {
      const count = event.vision?.faces.length ?? 0;
      return {
        present: count > 0,
        color: "#6C9BF5",
        tip: count > 0 ? `${count} face${count === 1 ? "" : "s"} detected` : "No faces detected",
      };
    }
    case "SPEECH": {
      const has = !!event.speech?.transcript;
      return {
        present: has,
        color: "#5FCBC0",
        tip: has ? event.speech!.transcript! : "No speech detected",
      };
    }
    case "SENTIMENT": {
      const label = event.sentiment?.label;
      return {
        present: !!label,
        color: label ? SENTIMENT_COLOR[label] : "#8891A0",
        tip: label ? `Sentiment: ${label}` : "No sentiment signal",
      };
    }
    case "TOPICS": {
      const topics = event.topics ?? [];
      return {
        present: topics.length > 0,
        color: "#B18CF2",
        tip: topics.length > 0 ? topics.map((t) => t.label).join(", ") : "No topics detected",
      };
    }
    case "FUSION": {
      const strength = event.fusion?.evidenceStrength;
      return {
        present: strength !== null && strength !== undefined,
        color: "#F2799A",
        tip:
          strength !== null && strength !== undefined
            ? `Fusion evidence strength: ${strength.toFixed(2)}`
            : "No fusion evidence",
      };
    }
  }
}
