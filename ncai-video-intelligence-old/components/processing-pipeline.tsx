"use client";

import { Check, Loader2 } from "lucide-react";
import {
  ProcessingStage,
  PROCESSING_STAGE_LABEL,
  PROCESSING_STAGE_ORDER,
} from "@/lib/types";
import { cn } from "@/lib/utils";

const STAGES: ProcessingStage[] = PROCESSING_STAGE_ORDER.filter(
  (s) => s !== "complete"
);

export function ProcessingPipeline({
  currentStage,
  fileName,
}: {
  currentStage: ProcessingStage;
  fileName: string;
}) {
  const currentIndex = STAGES.indexOf(currentStage);

  return (
    <div className="panel p-6">
      <div className="mb-6 flex items-center justify-between">
        <div>
          <div className="text-sm font-medium text-ink">Processing {fileName}</div>
          <div className="mt-0.5 text-xs text-ink-faint">
            Running the multimodal intelligence pipeline
          </div>
        </div>
        <span className="text-xs text-mono-num text-signal">
          Stage {Math.min(currentIndex + 1, STAGES.length)} / {STAGES.length}
        </span>
      </div>

      <ol className="space-y-0">
        {STAGES.map((stage, i) => {
          const state =
            i < currentIndex ? "done" : i === currentIndex ? "active" : "pending";
          return (
            <li key={stage} className="flex items-start gap-3.5">
              <div className="flex flex-col items-center">
                <div
                  className={cn(
                    "flex h-6 w-6 shrink-0 items-center justify-center rounded-full border text-[11px]",
                    state === "done" &&
                      "border-pos/40 bg-pos/10 text-pos",
                    state === "active" &&
                      "border-signal/50 bg-signal/10 text-signal",
                    state === "pending" &&
                      "border-base-border bg-base-raised text-ink-faint"
                  )}
                >
                  {state === "done" ? (
                    <Check size={12} strokeWidth={2.5} />
                  ) : state === "active" ? (
                    <Loader2 size={12} className="animate-spin" strokeWidth={2.5} />
                  ) : (
                    i + 1
                  )}
                </div>
                {i < STAGES.length - 1 && (
                  <div
                    className={cn(
                      "w-px flex-1 my-0.5",
                      state === "done" ? "bg-pos/30" : "bg-base-border"
                    )}
                    style={{ minHeight: 18 }}
                  />
                )}
              </div>
              <div
                className={cn(
                  "pb-4 pt-0.5 text-[13px] transition-colors",
                  state === "pending" ? "text-ink-faint" : "text-ink"
                )}
              >
                {PROCESSING_STAGE_LABEL[stage]}
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
