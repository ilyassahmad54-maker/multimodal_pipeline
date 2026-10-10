import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium",
  {
    variants: {
      variant: {
        default: "bg-base-raised text-ink-muted border border-base-border",
        signal: "bg-signal/10 text-signal border border-signal/30",
        positive: "bg-pos/10 text-pos border border-pos/30",
        negative: "bg-neg/10 text-neg border border-neg/30",
        neutral: "bg-neu/10 text-neu border border-neu/30",
        outline: "border border-base-border text-ink-muted",
      },
    },
    defaultVariants: { variant: "default" },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant, className }))} {...props} />;
}
