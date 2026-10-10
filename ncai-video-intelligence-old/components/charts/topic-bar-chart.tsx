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

export function TopicBarChart({
  distribution,
}: {
  distribution: Record<string, number>;
}) {
  const data = Object.entries(distribution)
    .map(([topic, count]) => ({ topic, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 8);

  if (data.length === 0) {
    return (
      <div className="flex h-[220px] items-center justify-center text-sm text-ink-faint">
        No topic data available.
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={data} layout="vertical" margin={{ left: 8, right: 16 }}>
        <CartesianGrid horizontal={false} stroke="#1B2026" />
        <XAxis
          type="number"
          tick={{ fill: "#5E6670", fontSize: 11 }}
          axisLine={{ stroke: "#232830" }}
          tickLine={false}
        />
        <YAxis
          type="category"
          dataKey="topic"
          width={140}
          tick={{ fill: "#9BA3AD", fontSize: 11.5 }}
          axisLine={false}
          tickLine={false}
        />
        <Tooltip
          cursor={{ fill: "rgba(255,255,255,0.03)" }}
          contentStyle={{
            background: "#161A1F",
            border: "1px solid #232830",
            borderRadius: 8,
            fontSize: 12,
            color: "#EDEEF0",
          }}
        />
        <Bar dataKey="count" fill="#B18CF2" radius={[0, 4, 4, 0]} barSize={14} />
      </BarChart>
    </ResponsiveContainer>
  );
}
