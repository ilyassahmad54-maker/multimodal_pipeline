"use client";

import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { VideoEvent } from "@/lib/types";
import { formatTimecode } from "@/lib/utils";

export function FusionLineChart({ events }: { events: VideoEvent[] }) {
  const data = events.map((e) => ({
    time: e.startTime,
    strength: e.fusion?.evidenceStrength ?? null,
  }));

  const hasData = data.some((d) => d.strength !== null);
  if (!hasData) {
    return (
      <div className="flex h-[220px] items-center justify-center text-sm text-ink-faint">
        No fusion evidence available.
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={220}>
      <AreaChart data={data} margin={{ left: -12, right: 16, top: 8 }}>
        <defs>
          <linearGradient id="fusionFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#F2799A" stopOpacity={0.35} />
            <stop offset="100%" stopColor="#F2799A" stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid vertical={false} stroke="#1B2026" />
        <XAxis
          dataKey="time"
          tickFormatter={(v) => formatTimecode(v)}
          tick={{ fill: "#5E6670", fontSize: 11 }}
          axisLine={{ stroke: "#232830" }}
          tickLine={false}
          minTickGap={40}
        />
        <YAxis
          domain={[0, 1]}
          tick={{ fill: "#5E6670", fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          width={30}
        />
        <Tooltip
          labelFormatter={(v) => `t = ${formatTimecode(Number(v))}`}
          formatter={(value: number) => [value?.toFixed(2) ?? "\u2014", "Evidence strength"]}
          contentStyle={{
            background: "#161A1F",
            border: "1px solid #232830",
            borderRadius: 8,
            fontSize: 12,
            color: "#EDEEF0",
          }}
        />
        <Area
          type="monotone"
          dataKey="strength"
          stroke="#F2799A"
          strokeWidth={1.75}
          fill="url(#fusionFill)"
          connectNulls
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}
