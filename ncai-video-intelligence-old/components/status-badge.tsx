import { Badge } from "@/components/ui/badge";
import { VideoStatus } from "@/lib/types";
import { cn } from "@/lib/utils";

export function StatusBadge({ status }: { status: VideoStatus }) {
  if (status === "ready") {
    return (
      <Badge variant="positive">
        <span className="h-1.5 w-1.5 rounded-full bg-pos" />
        Ready
      </Badge>
    );
  }
  if (status === "failed") {
    return (
      <Badge variant="negative">
        <span className="h-1.5 w-1.5 rounded-full bg-neg" />
        Failed
      </Badge>
    );
  }
  return (
    <Badge variant="signal">
      <span className={cn("h-1.5 w-1.5 rounded-full bg-signal animate-pulse-dot")} />
      Processing
    </Badge>
  );
}
