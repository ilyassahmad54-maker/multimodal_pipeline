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

export function FusionOverviewChart({
  data,
}: {
  data: { name: string; avgFusion: number }[];
}) {
  if (data.length === 0) {
    return (
      <div className="flex h-[200px] items-center justify-center text-sm text-ink-faint">
        No fusion evidence available yet.
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data} margin={{ left: -20, right: 16, top: 8 }}>
        <CartesianGrid vertical={false} stroke="#1B2026" />
        <XAxis
          dataKey="name"
          tick={{ fill: "#5E6670", fontSize: 10.5 }}
          axisLine={{ stroke: "#232830" }}
          tickLine={false}
          interval={0}
          angle={-12}
          textAnchor="end"
          height={44}
        />
        <YAxis
          domain={[0, 1]}
          tick={{ fill: "#5E6670", fontSize: 11 }}
          axisLine={false}
          tickLine={false}
          width={30}
        />
        <Tooltip
          formatter={(value: number) => [value.toFixed(2), "Avg. evidence strength"]}
          cursor={{ fill: "rgba(255,255,255,0.03)" }}
          contentStyle={{
            background: "#161A1F",
            border: "1px solid #232830",
            borderRadius: 8,
            fontSize: 12,
            color: "#EDEEF0",
          }}
        />
        <Bar dataKey="avgFusion" fill="#F2799A" radius={[4, 4, 0, 0]} barSize={28} />
      </BarChart>
    </ResponsiveContainer>
  );
}
