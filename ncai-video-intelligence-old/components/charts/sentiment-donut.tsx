"use client";

import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";

const COLORS: Record<string, string> = {
  Positive: "#5FCBA6",
  Neutral: "#8891A0",
  Negative: "#E5768A",
};

export function SentimentDonut({
  distribution,
}: {
  distribution: { positive: number; neutral: number; negative: number };
}) {
  const total = distribution.positive + distribution.neutral + distribution.negative;
  const data = [
    { name: "Positive", value: distribution.positive },
    { name: "Neutral", value: distribution.neutral },
    { name: "Negative", value: distribution.negative },
  ];

  if (total === 0) {
    return (
      <div className="flex h-[220px] items-center justify-center text-sm text-ink-faint">
        No sentiment data available.
      </div>
    );
  }

  return (
    <div className="relative h-[220px]">
      <ResponsiveContainer width="100%" height="100%">
        <PieChart>
          <Pie
            data={data}
            dataKey="value"
            nameKey="name"
            innerRadius={62}
            outerRadius={86}
            paddingAngle={3}
            stroke="none"
          >
            {data.map((entry) => (
              <Cell key={entry.name} fill={COLORS[entry.name]} />
            ))}
          </Pie>
          <Tooltip
            contentStyle={{
              background: "#161A1F",
              border: "1px solid #232830",
              borderRadius: 8,
              fontSize: 12,
              color: "#EDEEF0",
            }}
            formatter={(value: number, name: string) => [
              `${value} events (${((value / total) * 100).toFixed(0)}%)`,
              name,
            ]}
          />
        </PieChart>
      </ResponsiveContainer>
      <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-mono-num text-lg font-semibold text-ink">{total}</span>
        <span className="text-[11px] text-ink-faint">events</span>
      </div>
      <div className="mt-1 flex justify-center gap-4">
        {data.map((d) => (
          <div key={d.name} className="flex items-center gap-1.5 text-xs text-ink-muted">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: COLORS[d.name] }}
            />
            {d.name}
          </div>
        ))}
      </div>
    </div>
  );
}
