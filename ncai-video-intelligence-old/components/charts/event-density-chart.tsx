"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { VideoEvent } from "@/lib/types";
import { formatTimecode } from "@/lib/utils";

/** Density = number of populated modalities per event, shown across time. */
export function EventDensityChart({ events }: { events: VideoEvent[] }) {
  const data = events.map((e) => {
    const modalityCount = [
      e.vision && e.vision.faces.length > 0,
      e.speech?.transcript,
      e.sentiment?.label,
      e.topics && e.topics.length > 0,
      e.summary?.text,
      e.fusion?.evidenceStrength !== null,
    ].filter(Boolean).length;
    return { time: e.startTime, density: modalityCount };
  });

  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data} margin={{ left: -20, right: 16, top: 8 }}>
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
          domain={[0, 6]}
          allowDecimals={false}
          tick={{ fill: "#5E6670", fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          width={30}
        />
        <Tooltip
          labelFormatter={(v) => `t = ${formatTimecode(Number(v))}`}
          formatter={(value: number) => [`${value} / 6 modalities`, "Density"]}
          contentStyle={{
            background: "#161A1F",
            border: "1px solid #232830",
            borderRadius: 8,
            fontSize: 12,
            color: "#EDEEF0",
          }}
        />
        <Bar dataKey="density" fill="#5FCBC0" radius={[3, 3, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}
