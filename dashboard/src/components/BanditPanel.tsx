import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { compact, num, pct } from "../lib/format";
import type { Palette } from "../lib/theme";
import type { Results } from "../types";
import { Card, Legend, Table, TooltipBox } from "./ui";

const LINES = [
  { key: "ts_global", label: "Thompson sampling" },
  { key: "ts_contextual", label: "Thompson sampling per purchase profile" },
  { key: "ab_test", label: "Uniform A/B/n test" },
] as const;

const START = 300;

export function BanditPanel({ data, palette }: { data: Results; palette: Palette }) {
  const b = data.bandit;
  const pol = Object.fromEntries(b.policies.map((p) => [p.key, p]));
  const hindsight = pol.hindsight_best_campaign.final * 1000;
  const checkpoints = pol.ts_global.checkpoints;
  const rows = checkpoints
    .map((c, i) => {
      const row: Record<string, number | [number, number]> = { n: c };
      for (const l of LINES) row[l.key] = pol[l.key].mean_reward[i] * 1000;
      row.ts_band = [pol.ts_global.band_low[i] * 1000, pol.ts_global.band_high[i] * 1000];
      row.ab_band = [pol.ab_test.band_low[i] * 1000, pol.ab_test.band_high[i] * 1000];
      return row;
    })
    .filter((r) => (r.n as number) >= START);
  const ticks = [300, 1000, 3000, 10000, 20000].filter((t) => t <= checkpoints[checkpoints.length - 1]);

  const legend = [
    ...LINES.map((l, i) => ({ label: l.label, color: palette.series[i], kind: "line" as const })),
    { label: "Best single campaign in hindsight", color: palette.ink2, kind: "dash" as const },
  ];

  return (
    <Card
      title={`Thompson sampling recovers ${pct(b.regret_recovered_vs_ab_test, 0)} of what a fixed A/B/n test gives up`}
      subtitle={`Net visits per 1,000 decisions (visits minus the cost of each e-mail, counted in visits) · unbiased replay on the real log, ${data.meta.bandit_replays} random orderings · bands: 10th–90th percentile`}
      table={
        <Table
          head={["Policy", "Net visits per 1,000 decisions", "5th–95th percentile", "Matched events", "Men's / women's / none"]}
          align={["left", "right", "right", "right", "right"]}
          rows={b.policies.map((p) => [
            p.name,
            num(p.final * 1000, 1),
            `${num(p.final_low * 1000, 1)} – ${num(p.final_high * 1000, 1)}`,
            Math.round(p.accepted).toLocaleString("en-US"),
            `${pct(p.arm_share[1], 0)} / ${pct(p.arm_share[2], 0)} / ${pct(p.arm_share[0], 0)}`,
          ])}
        />
      }
    >
      <Legend items={legend} />
      <p className="mt-4 text-xs text-ink-2">Net visits per 1,000 decisions</p>
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={rows} margin={{ top: 8, right: 56, bottom: 20, left: 0 }}>
            <CartesianGrid stroke={palette.grid} />
            <XAxis
              dataKey="n"
              type="number"
              scale="log"
              domain={[START, "dataMax"]}
              ticks={ticks}
              tickFormatter={(v: number) => compact(v)}
              tick={{ fill: palette.ink2, fontSize: 12 }}
              axisLine={{ stroke: palette.axis }}
              tickLine={false}
              allowDataOverflow
              label={{ value: "Decisions made (log scale)", position: "insideBottom", offset: -14, fill: palette.ink2, fontSize: 12 }}
            />
            <YAxis
              domain={["auto", "auto"]}
              tick={{ fill: palette.ink2, fontSize: 12 }}
              tickFormatter={(v: number) => num(v, 0)}
              axisLine={false}
              tickLine={false}
              width={48}
            />
            <Tooltip
              cursor={{ stroke: palette.ink2, strokeWidth: 1 }}
              content={({ active, label }) => {
                const r = rows.find((x) => x.n === label);
                if (!active || !r) return null;
                return (
                  <TooltipBox
                    title={`After ${Number(label).toLocaleString("en-US")} decisions`}
                    rows={LINES.map((l, i) => ({
                      label: l.label,
                      value: num(r[l.key] as number, 1),
                      color: palette.series[i],
                    }))}
                  />
                );
              }}
            />
            <Area dataKey="ab_band" stroke="none" fill={palette.series[2]} fillOpacity={palette.wash} isAnimationActive={false} activeDot={false} />
            <Area dataKey="ts_band" stroke="none" fill={palette.series[0]} fillOpacity={palette.wash} isAnimationActive={false} activeDot={false} />
            <ReferenceLine
              y={hindsight}
              stroke={palette.ink2}
              strokeWidth={1.5}
              strokeDasharray="6 4"
              label={{ value: `Hindsight best · ${num(hindsight, 1)}`, position: "insideTopLeft", fill: palette.ink2, fontSize: 12 }}
            />
            {[...LINES].reverse().map((l) => {
              const i = LINES.findIndex((x) => x.key === l.key);
              return (
                <Line
                  key={l.key}
                  dataKey={l.key}
                  stroke={palette.series[i]}
                  strokeWidth={2}
                  dot={false}
                  activeDot={{ r: 4, stroke: palette.surface, strokeWidth: 2 }}
                  isAnimationActive={false}
                />
              );
            })}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-2 grid gap-3 sm:grid-cols-3">
        {LINES.map((l, i) => (
          <div key={l.key} className="flex items-center justify-between gap-2 rounded-lg border border-line px-3 py-2 text-[13px]">
            <span className="flex items-center gap-2 text-ink">
              <span className="h-0.5 w-4 rounded-full" style={{ background: palette.series[i] }} />
              {l.label}
            </span>
            <span className="tabular font-semibold text-ink">{num(pol[l.key].final * 1000, 1)}</span>
          </div>
        ))}
      </div>
    </Card>
  );
}
