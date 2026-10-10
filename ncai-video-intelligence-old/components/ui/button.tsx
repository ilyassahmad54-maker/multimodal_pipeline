import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-md text-sm font-medium transition-colors duration-150 disabled:pointer-events-none disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/60 focus-visible:ring-offset-2 focus-visible:ring-offset-base-bg",
  {
    variants: {
      variant: {
        primary:
          "bg-signal text-[#1A1204] hover:bg-signal/90 shadow-[0_1px_0_0_rgba(255,255,255,0.15)_inset]",
        secondary:
          "bg-base-raised text-ink border border-base-border hover:bg-base-surface-2 hover:border-ink-faint/40",
        ghost: "text-ink-muted hover:text-ink hover:bg-base-surface-2",
        outline:
          "border border-base-border text-ink hover:bg-base-surface-2 hover:border-ink-faint/40",
        destructive:
          "bg-neg/10 text-neg border border-neg/30 hover:bg-neg/20",
      },
      size: {
        sm: "h-8 px-3 text-xs",
        md: "h-9 px-4",
        lg: "h-11 px-6 text-base",
        icon: "h-9 w-9",
      },
    },
    defaultVariants: {
      variant: "primary",
      size: "md",
    },
  }
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, ...props }, ref) => {
    return (
      <button
        ref={ref}
        className={cn(buttonVariants({ variant, size, className }))}
        {...props}
      />
    );
  }
);
Button.displayName = "Button";

export { Button, buttonVariants };
