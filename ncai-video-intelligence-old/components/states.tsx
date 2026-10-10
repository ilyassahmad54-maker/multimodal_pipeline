"use client";

import Link from "next/link";
import { AlertTriangle, FolderOpen, RefreshCcw } from "lucide-react";
import { Button } from "@/components/ui/button";

export function EmptyWorkspace() {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-base-border py-24 text-center">
      <div className="flex h-11 w-11 items-center justify-center rounded-full bg-base-raised border border-base-border">
        <FolderOpen size={18} className="text-ink-faint" strokeWidth={1.5} />
      </div>
      <h3 className="mt-4 text-[15px] font-medium text-ink">
        Your intelligence workspace is empty.
      </h3>
      <p className="mt-1.5 text-sm text-ink-muted">
        Upload a video to run the multimodal pipeline and populate this view.
      </p>
      <Link href="/analyze" className="mt-5">
        <Button>Analyze Your First Video</Button>
      </Link>
    </div>
  );
}

export function NoDataNote({ text = "No usable data detected for this event." }: { text?: string }) {
  return (
    <p className="text-sm text-ink-faint italic">{text}</p>
  );
}

export function ErrorPanel({
  title,
  description,
  onRetry,
}: {
  title: string;
  description?: string;
  onRetry?: () => void;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-neg/25 bg-neg/5 py-16 text-center">
      <div className="flex h-11 w-11 items-center justify-center rounded-full bg-neg/10 border border-neg/30">
        <AlertTriangle size={18} className="text-neg" strokeWidth={1.75} />
      </div>
      <h3 className="mt-4 text-[15px] font-medium text-ink">{title}</h3>
      {description && (
        <p className="mt-1.5 max-w-sm text-sm text-ink-muted">{description}</p>
      )}
      {onRetry && (
        <Button variant="outline" size="sm" className="mt-5" onClick={onRetry}>
          <RefreshCcw size={13} />
          Retry
        </Button>
      )}
    </div>
  );
}
