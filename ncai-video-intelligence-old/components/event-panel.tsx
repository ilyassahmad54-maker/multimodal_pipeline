import { Users, Mic, Smile, Tag, FileText, GitMerge } from "lucide-react";
import { VideoEvent } from "@/lib/types";
import { formatTimecode, cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { NoDataNote } from "@/components/states";

const SENTIMENT_VARIANT: Record<string, "positive" | "negative" | "neutral"> = {
  positive: "positive",
  negative: "negative",
  neutral: "neutral",
};

export function EventPanel({ event }: { event: VideoEvent | null }) {
  if (!event) {
    return (
      <div className="panel p-6 text-sm text-ink-faint">
        Select an event on the timeline to inspect its multimodal evidence.
      </div>
    );
  }

  const faces = event.vision?.faces ?? [];

  return (
    <div className="panel flex h-full flex-col">
      <div className="border-b border-base-border p-5">
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium uppercase tracking-wide text-ink-faint">
            Current Event
          </span>
          <Badge variant="signal">Event {String(event.index).padStart(2, "0")}</Badge>
        </div>
        <div className="mt-2 text-mono-num text-lg text-ink">
          {formatTimecode(event.startTime)}
          <span className="text-ink-faint"> \u2014 </span>
          {formatTimecode(event.endTime)}
        </div>
      </div>

      <div className="flex-1 space-y-5 overflow-y-auto p-5 scrollbar-thin">
        <Section icon={Users} label="Detected People">
          {faces.length > 0 ? (
            <div className="flex flex-wrap gap-1.5">
              {faces.map((f, i) => (
                <Badge key={i} variant="outline">
                  {f.label ?? "Unrecognized"}
                  <span className="text-ink-faint text-mono-num">
                    {f.confidence.toFixed(2)}
                  </span>
                </Badge>
              ))}
            </div>
          ) : (
            <NoDataNote />
          )}
        </Section>

        <Section icon={Mic} label="Speech Transcript">
          {event.speech?.transcript ? (
            <p className="text-sm leading-relaxed text-ink">
              \u201c{event.speech.transcript}\u201d
              {event.speech.confidence !== null && (
                <span className="ml-2 text-xs text-mono-num text-ink-faint">
                  conf {event.speech.confidence.toFixed(2)}
                </span>
              )}
            </p>
          ) : (
            <NoDataNote text="Speech data unavailable for this event." />
          )}
        </Section>

        <Section icon={Smile} label="Sentiment">
          {event.sentiment?.label ? (
            <div className="flex items-center gap-2">
              <Badge variant={SENTIMENT_VARIANT[event.sentiment.label]}>
                {capitalize(event.sentiment.label)}
              </Badge>
              {event.sentiment.confidence !== null && (
                <span className="text-xs text-mono-num text-ink-faint">
                  confidence {event.sentiment.confidence.toFixed(2)}
                </span>
              )}
            </div>
          ) : (
            <NoDataNote />
          )}
        </Section>

        <Section icon={Tag} label="Detected Topics">
          {event.topics && event.topics.length > 0 ? (
            <div className="flex flex-wrap gap-1.5">
              {event.topics.map((t, i) => (
                <Badge key={i} variant="default">
                  {t.label}
                </Badge>
              ))}
            </div>
          ) : (
            <NoDataNote text="Topic evidence was insufficient." />
          )}
        </Section>

        <Section icon={FileText} label="Event Summary">
          {event.summary?.text ? (
            <p className="text-sm leading-relaxed text-ink-muted">
              {event.summary.text}
            </p>
          ) : (
            <NoDataNote />
          )}
        </Section>

        <Section icon={GitMerge} label="Fusion Evidence">
          {event.fusion?.evidenceStrength !== null &&
          event.fusion?.evidenceStrength !== undefined ? (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-ink-muted">Evidence strength</span>
                <span className="text-mono-num text-ink">
                  {event.fusion.evidenceStrength.toFixed(2)}
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-base-raised">
                <div
                  className="h-full rounded-full bg-fusion"
                  style={{ width: `${event.fusion.evidenceStrength * 100}%` }}
                />
              </div>
              {event.fusion.dominantModality && (
                <div className="text-xs text-ink-faint">
                  Dominant modality:{" "}
                  <span className="text-ink-muted capitalize">
                    {event.fusion.dominantModality}
                  </span>
                </div>
              )}
            </div>
          ) : (
            <NoDataNote />
          )}
        </Section>
      </div>
    </div>
  );
}

function Section({
  icon: Icon,
  label,
  children,
}: {
  icon: React.ElementType;
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div>
      <div className="mb-2 flex items-center gap-2 text-xs font-medium text-ink-muted">
        <Icon size={13} strokeWidth={1.75} className="text-ink-faint" />
        {label}
      </div>
      {children}
    </div>
  );
}

function capitalize(s: string) {
  return s.charAt(0).toUpperCase() + s.slice(1);
}
