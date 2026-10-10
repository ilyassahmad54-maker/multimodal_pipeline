"use client";

import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { VideoEvent } from "@/lib/types";
import { formatTimecode } from "@/lib/utils";

export function FaceActivityChart({ events }: { events: VideoEvent[] }) {
  const data = events.map((e) => ({
    time: e.startTime,
    faces: e.vision?.faces.length ?? 0,
  }));

  return (
    <ResponsiveContainer width="100%" height={200}>
      <LineChart data={data} margin={{ left: -20, right: 16, top: 8 }}>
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
          allowDecimals={false}
          tick={{ fill: "#5E6670", fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          width={40}
        />
        <Tooltip
          labelFormatter={(v) => `t = ${formatTimecode(Number(v))}`}
          formatter={(value: number) => [value, "Faces detected"]}
          contentStyle={{
            background: "#161A1F",
            border: "1px solid #232830",
            borderRadius: 8,
            fontSize: 12,
            color: "#EDEEF0",
          }}
        />
        <Line
          type="stepAfter"
          dataKey="faces"
          stroke="#6C9BF5"
          strokeWidth={1.75}
          dot={false}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
