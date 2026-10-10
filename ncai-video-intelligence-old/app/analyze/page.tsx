"use client";

import { useState } from "react";
import Link from "next/link";
import { CheckCircle2, ArrowRight, RotateCcw } from "lucide-react";
import { PageHeader } from "@/components/page-header";
import { UploadDropzone } from "@/components/upload-dropzone";
import { ProcessingPipeline } from "@/components/processing-pipeline";
import { ErrorPanel } from "@/components/states";
import { Button } from "@/components/ui/button";
import { analyzeVideo } from "@/lib/api";
import { ProcessingStage } from "@/lib/types";
import { formatTimecode } from "@/lib/utils";

type UiState =
  | { phase: "idle" }
  | { phase: "processing"; fileName: string; stage: ProcessingStage }
  | { phase: "complete"; fileName: string; videoId: string; duration: number }
  | { phase: "error"; fileName: string; message: string };

export default function AnalyzePage() {
  const [state, setState] = useState<UiState>({ phase: "idle" });

  const handleFile = async (file: File) => {
    setState({ phase: "processing", fileName: file.name, stage: "uploading" });
    try {
      const summary = await analyzeVideo(file, (status) => {
        setState((prev) =>
          prev.phase === "processing"
            ? { ...prev, stage: status.stage }
            : prev
        );
      });
      setState({
        phase: "complete",
        fileName: file.name,
        videoId: summary.id,
        duration: summary.durationSeconds,
      });
    } catch (err) {
      setState({
        phase: "error",
        fileName: file.name,
        message: err instanceof Error ? err.message : "Video processing failed.",
      });
    }
  };

  return (
    <div>
      <PageHeader
        title="Analyze a New Video"
        subtitle="Upload any supported video and run the multimodal intelligence pipeline."
      />
      <div className="px-8 pb-10 max-w-2xl">
        {state.phase === "idle" && (
          <UploadDropzone onFileSelected={handleFile} />
        )}

        {state.phase === "processing" && (
          <ProcessingPipeline currentStage={state.stage} fileName={state.fileName} />
        )}

        {state.phase === "error" && (
          <ErrorPanel
            title={state.message}
            description={`We couldn't finish analyzing "${state.fileName}". You can try again below.`}
            onRetry={() => setState({ phase: "idle" })}
          />
        )}

        {state.phase === "complete" && (
          <div className="panel p-8 text-center animate-fade-in">
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-pos/10 border border-pos/30">
              <CheckCircle2 size={22} className="text-pos" strokeWidth={1.75} />
            </div>
            <h3 className="mt-4 text-[17px] font-medium text-ink">Analysis Complete</h3>
            <p className="mt-1.5 text-sm text-ink-muted">
              {state.fileName} \u00b7 {formatTimecode(state.duration)} processed successfully.
            </p>
            <div className="mt-6 flex items-center justify-center gap-3">
              <Link href={`/timeline?v=${state.videoId}`}>
                <Button>
                  Open Intelligence Report
                  <ArrowRight size={14} />
                </Button>
              </Link>
              <Button variant="secondary" onClick={() => setState({ phase: "idle" })}>
                <RotateCcw size={14} />
                Analyze Another
              </Button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
