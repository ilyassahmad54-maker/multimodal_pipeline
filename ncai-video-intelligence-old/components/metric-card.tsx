import { LucideIcon } from "lucide-react";
import { Card } from "@/components/ui/card";
import { InfoTip } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

export function MetricCard({
  label,
  value,
  icon: Icon,
  tooltip,
  accentClassName,
  trend,
}: {
  label: string;
  value: string;
  icon: LucideIcon;
  tooltip?: string;
  accentClassName?: string;
  trend?: string;
}) {
  return (
    <Card className="p-4">
      <div className="flex items-start justify-between">
        <div
          className={cn(
            "flex h-8 w-8 items-center justify-center rounded-md border",
            accentClassName ?? "bg-signal/10 border-signal/25 text-signal"
          )}
        >
          <Icon size={15} strokeWidth={1.75} />
        </div>
        {tooltip && <InfoTip label={tooltip} />}
      </div>
      <div className="mt-4 text-2xl font-semibold text-mono-num text-ink">
        {value}
      </div>
      <div className="mt-1 flex items-center gap-2 text-xs text-ink-faint">
        <span>{label}</span>
        {trend && <span className="text-ink-muted">{trend}</span>}
      </div>
    </Card>
  );
}
