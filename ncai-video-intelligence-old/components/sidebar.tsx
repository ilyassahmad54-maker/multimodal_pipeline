"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
  LayoutGrid,
  UploadCloud,
  Library,
  Waves,
  BarChart3,
  FileText,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { getHealth } from "@/lib/api";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: LayoutGrid },
  { href: "/analyze", label: "Analyze Video", icon: UploadCloud },
  { href: "/library", label: "Video Library", icon: Library },
  { href: "/timeline", label: "Timeline Intelligence", icon: Waves },
  { href: "/analytics", label: "Analytics", icon: BarChart3 },
  { href: "/reports", label: "Reports", icon: FileText },
];

export function Sidebar() {
  const pathname = usePathname();
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let mounted = true;
    getHealth().then((res) => {
      if (mounted) setOnline(res.status === "online");
    });
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <aside className="fixed inset-y-0 left-0 z-40 flex w-60 flex-col border-r border-base-border bg-base-surface">
      <div className="flex items-center gap-2.5 px-5 py-6">
        <div className="flex h-8 w-8 items-center justify-center rounded-md bg-signal/10 border border-signal/30">
          <span className="text-sm font-semibold text-signal">N</span>
        </div>
        <div className="leading-tight">
          <div className="text-sm font-semibold text-ink">NCAI</div>
          <div className="text-[11px] text-ink-faint">Multimodal Intelligence</div>
        </div>
      </div>

      <nav className="flex-1 space-y-0.5 px-3">
        {NAV_ITEMS.map((item) => {
          const active =
            item.href === "/"
              ? pathname === "/"
              : pathname.startsWith(item.href);
          const Icon = item.icon;
          return (
            <Link
              key={item.href}
              href={item.href}
              className={cn(
                "group flex items-center gap-3 rounded-md px-3 py-2 text-[13px] transition-colors",
                active
                  ? "bg-base-raised text-ink"
                  : "text-ink-muted hover:bg-base-surface-2 hover:text-ink"
              )}
            >
              <Icon
                size={16}
                strokeWidth={1.75}
                className={cn(
                  active ? "text-signal" : "text-ink-faint group-hover:text-ink-muted"
                )}
              />
              {item.label}
            </Link>
          );
        })}
      </nav>

      <div className="border-t border-base-border px-5 py-4">
        <div className="text-[11px] uppercase tracking-wide text-ink-faint mb-1.5">
          System Status
        </div>
        <div className="flex items-center gap-2 text-xs text-ink-muted">
          <span
            className={cn(
              "h-1.5 w-1.5 rounded-full",
              online === null
                ? "bg-ink-faint"
                : online
                ? "bg-pos animate-pulse-dot"
                : "bg-neg"
            )}
          />
          {online === null ? "Checking pipeline\u2026" : online ? "Pipeline Online" : "Pipeline Offline"}
        </div>
      </div>
    </aside>
  );
}
