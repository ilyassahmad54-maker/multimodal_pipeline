"use client";

import { useCallback, useRef, useState } from "react";
import { UploadCloud, FileVideo } from "lucide-react";
import { cn } from "@/lib/utils";

const SUPPORTED_EXTENSIONS = ["mp4", "mov", "avi", "mkv"];
const MAX_FILE_SIZE_GB = 4;

export function UploadDropzone({
  onFileSelected,
  disabled,
}: {
  onFileSelected: (file: File) => void;
  disabled?: boolean;
}) {
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const validateAndEmit = useCallback(
    (file: File) => {
      const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
      if (!SUPPORTED_EXTENSIONS.includes(ext)) {
        setError(`Unsupported format ".${ext}". Use MP4, MOV, AVI or MKV.`);
        return;
      }
      if (file.size > MAX_FILE_SIZE_GB * 1024 * 1024 * 1024) {
        setError(`File exceeds the ${MAX_FILE_SIZE_GB}GB limit.`);
        return;
      }
      setError(null);
      onFileSelected(file);
    },
    [onFileSelected]
  );

  return (
    <div>
      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          if (disabled) return;
          const file = e.dataTransfer.files?.[0];
          if (file) validateAndEmit(file);
        }}
        onClick={() => !disabled && inputRef.current?.click()}
        className={cn(
          "relative flex flex-col items-center justify-center rounded-xl border border-dashed px-8 py-16 text-center transition-colors duration-150",
          disabled
            ? "cursor-not-allowed opacity-50 border-base-border bg-base-surface"
            : "cursor-pointer border-base-border bg-base-surface hover:border-signal/40 hover:bg-signal/[0.03]",
          isDragging && "border-signal bg-signal/[0.06]"
        )}
      >
        <input
          ref={inputRef}
          type="file"
          accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,.mp4,.mov,.avi,.mkv"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) validateAndEmit(file);
            e.target.value = "";
          }}
        />
        <div
          className={cn(
            "flex h-12 w-12 items-center justify-center rounded-full border transition-colors",
            isDragging
              ? "border-signal/50 bg-signal/10 text-signal"
              : "border-base-border bg-base-raised text-ink-faint"
          )}
        >
          <UploadCloud size={20} strokeWidth={1.5} />
        </div>
        <p className="mt-4 text-sm font-medium text-ink">
          Drag and drop a video, or click to browse
        </p>
        <p className="mt-1.5 text-xs text-ink-faint">
          Supports MP4, MOV, AVI, MKV \u00b7 up to {MAX_FILE_SIZE_GB}GB
        </p>
      </div>
      {error && <p className="mt-2 text-xs text-neg">{error}</p>}
      <div className="mt-4 flex items-center gap-4 text-xs text-ink-faint">
        <span className="flex items-center gap-1.5">
          <FileVideo size={13} strokeWidth={1.5} />
          MP4 &middot; MOV &middot; AVI &middot; MKV
        </span>
        <span>Max size: {MAX_FILE_SIZE_GB}GB</span>
      </div>
    </div>
  );
}
