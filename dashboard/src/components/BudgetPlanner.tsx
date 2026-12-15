import { useMemo, useState } from "react";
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
import { ARM_LABEL, num, pct, signed, signedUsd, usd } from "../lib/format";
import type { Palette } from "../lib/theme";
import type { Results } from "../types";
import { Card, Legend, Table, TooltipBox } from "./ui";

const STRATEGIES = [
  { key: "segments", label: "GrowthPilot segments" },
  { key: "cate", label: "Per-customer uplift ranking" },
  { key: "response", label: "Response model" },
  { key: "random", label: "Random targeting" },
] as const;

type Metric = "visits" | "profit";

export function BudgetPlanner({ data, palette }: { data: Results; palette: Palette }) {
  const econ = data.policy.economics;
  const [budget, setBudget] = useState(10);
  const [metric, setMetric] = useState<Metric>("visits");
  const [cost, setCost] = useState(econ.cost_per_email);
  const [margin, setMargin] = useState(econ.gross_margin);
  const rpv = econ.revenue_per_visit;
  const curves = useMemo(
    () => Object.fromEntries(data.policy.curves.map((c) => [c.key, c])),
    [data],
  );

  const value = (visitsPerCustomer: number, b: number) =>
    metric === "visits"
      ? visitsPerCustomer * 1000
      : 1000 * (margin * rpv * visitsPerCustomer - cost * b);
  const fmt = (v: number) => (metric === "visits" ? num(v, 1) : usd(v, 0));

  const rows = curves.segments.points.map((p, i) => {
    const row: Record<string, number | [number, number]> = { budget: Math.round(p.budget * 100) };
    for (const s of STRATEGIES) {
      const q = curves[s.key].points[i];
      row[s.key] = value(q.visit.value, q.budget);
    }
    row.band = [value(p.visit.ci_low, p.budget), value(p.visit.ci_high, p.budget)];
    return row;
  });
  const at = rows.find((r) => r.budget === budget) ?? rows[0];
  const point = curves.segments.points.find((p) => Math.round(p.budget * 100) === budget)!;

  const profitRows = curves.segments.points.map((p) => ({
    budget: Math.round(p.budget * 100),
    profit: 1000 * (margin * rpv * p.visit.value - cost * p.budget),
  }));
  const best = profitRows.reduce((a, b) => (b.profit > a.profit ? b : a));
  const blastVisits = data.policy.blast[data.policy.best_single_campaign].visit.value;
  const blastProfit = 1000 * (margin * rpv * blastVisits - cost);
  const breakEven = cost / (margin * rpv);
  const everyone = data.robustness?.rows.find((r) => r.key === "everyone_blast");

  const comparison = data.policy.comparisons.find(
    (c) =>
      c.b === "random" &&
      c.outcome === "visit" &&
      c.budget !== null &&
      Math.round(c.budget * 100) === budget,
  );
  const gp = at.segments as number;
  const rnd = at.random as number;

  const legend = [
    ...STRATEGIES.map((s, i) => ({ label: s.label, color: palette.series[i], kind: "line" as const })),
    { label: "95% CI (GrowthPilot)", color: palette.series[0], kind: "wash" as const },
  ];

  const table = (
    <Table
      head={["Budget", ...STRATEGIES.map((s) => s.label), "GrowthPilot 95% CI"]}
      align={["left", "right", "right", "right", "right", "right"]}
      rows={rows.map((r) => [
        `${r.budget}%`,
        ...STRATEGIES.map((s) => fmt(r[s.key] as number)),
        `${fmt((r.band as [number, number])[0])} – ${fmt((r.band as [number, number])[1])}`,
      ])}
    />
  );

  return (
    <div className="grid gap-5 lg:grid-cols-[1fr_320px]">
      <Card
        title={metric === "visits" ? "Incremental visits by contact budget" : "Profit by contact budget"}
        subtitle={
          metric === "visits"
            ? "Extra site visits per 1,000 customers compared with e-mailing nobody · held-out customers, doubly-robust estimates"
            : `Profit per 1,000 customers = ${pct(margin, 0)} margin × ${usd(rpv, 2)} revenue per visit × visits − ${usd(cost, 2)} per e-mail`
        }
        table={table}
      >
        <div className="mb-4 flex flex-wrap items-center gap-x-6 gap-y-3">
          <label className="flex items-center gap-3 text-[13px] text-ink-2">
            <span>Budget</span>
            <input
              type="range"
              min={0}
              max={100}
              step={5}
              value={budget}
              onChange={(e) => setBudget(Number(e.target.value))}
              className="w-40"
              aria-label="Share of customers e-mailed"
            />
            <span className="tabular w-10 font-medium text-ink">{budget}%</span>
          </label>
          <div className="flex rounded-lg border border-line p-0.5 text-xs" role="group" aria-label="Metric">
            {(["visits", "profit"] as const).map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={metric === m}
                onClick={() => setMetric(m)}
                className={`rounded-md px-2.5 py-1 ${
                  metric === m ? "bg-surface-2 font-medium text-ink" : "text-ink-2 hover:text-ink"
                }`}
              >
                {m === "visits" ? "Visits" : "Profit"}
              </button>
            ))}
          </div>
        </div>
        <Legend items={legend} />
        <p className="mt-4 text-xs text-ink-2">
          {metric === "visits" ? "Incremental visits per 1,000 customers" : "Profit per 1,000 customers (USD)"}
        </p>
        <div className="h-[480px]">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={rows} margin={{ top: 8, right: 16, bottom: 20, left: 0 }}>
              <CartesianGrid vertical={false} stroke={palette.grid} />
              <XAxis
                dataKey="budget"
                type="number"
                domain={[0, 100]}
                ticks={[0, 10, 25, 50, 75, 100]}
                tickFormatter={(v: number) => `${v}%`}
                tick={{ fill: palette.ink2, fontSize: 12 }}
                axisLine={{ stroke: palette.axis }}
                tickLine={false}
                label={{
                  value: "Share of customers e-mailed",
                  position: "insideBottom",
                  offset: -14,
                  fill: palette.ink2,
                  fontSize: 12,
                }}
              />
              <YAxis
                tick={{ fill: palette.ink2, fontSize: 12 }}
                tickFormatter={(v: number) => (metric === "visits" ? num(v, 0) : usd(v, 0))}
                axisLine={false}
                tickLine={false}
                width={56}
              />
              <Tooltip
                cursor={{ stroke: palette.ink2, strokeWidth: 1 }}
                content={({ active, label }) => {
                  const r = rows.find((x) => x.budget === label);
                  if (!active || !r) return null;
                  return (
                    <TooltipBox
                      title={`${label}% of customers e-mailed`}
                      rows={STRATEGIES.map((s, i) => ({
                        label: s.label,
                        value: fmt(r[s.key] as number),
                        color: palette.series[i],
                      }))}
                    />
                  );
                }}
              />
              <Area
                dataKey="band"
                stroke="none"
                fill={palette.series[0]}
                fillOpacity={palette.wash}
                isAnimationActive={false}
                activeDot={false}
              />
              <ReferenceLine x={budget} stroke={palette.ink2} strokeWidth={1.5} strokeDasharray="6 4" />
              {metric === "profit" && <ReferenceLine y={0} stroke={palette.axis} />}
              {[...STRATEGIES].reverse().map((s) => {
                const i = STRATEGIES.findIndex((x) => x.key === s.key);
                return (
                  <Line
                    key={s.key}
                    dataKey={s.key}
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
      </Card>

      <div className="flex flex-col gap-5">
        <div className="rounded-xl border border-line bg-surface p-5">
          <p className="text-[13px] text-ink-2">At a {budget}% send</p>
          <ul className="mt-3 space-y-2">
            {STRATEGIES.map((s, i) => (
              <li key={s.key} className="flex items-center justify-between gap-3 text-[13px]">
                <span className="flex items-center gap-2 text-ink">
                  <span className="h-0.5 w-4 rounded-full" style={{ background: palette.series[i] }} />
                  {s.label}
                </span>
                <span className="tabular font-medium text-ink">{fmt(at[s.key] as number)}</span>
              </li>
            ))}
          </ul>
          {budget > 0 && metric === "visits" && (
            <p className="mt-4 border-t border-line pt-3 text-[13px] text-ink-2">
              GrowthPilot vs random:{" "}
              <span className="font-medium text-ink">{signed(gp - rnd, 1)} visits</span>
              {comparison?.relative_ci ? (
                <>
                  {" "}({signed(comparison.relative * 100, 0)}%, 95% CI {signed(comparison.relative_ci[0] * 100, 0)}% to{" "}
                  {signed(comparison.relative_ci[1] * 100, 0)}%,{" "}
                  {comparison.significant ? "significant" : "not significant"})
                </>
              ) : (
                <> (paired bootstrap CIs are computed at 10%, 25% and 50%)</>
              )}
            </p>
          )}
          <div className="mt-4 border-t border-line pt-3">
            <p className="text-[13px] text-ink-2">Who GrowthPilot e-mails at this budget</p>
            <div className="mt-2 flex h-2 gap-0.5 overflow-hidden rounded-full bg-surface-2">
              {(["mens_email", "womens_email"] as const).map((arm, i) =>
                point.arm_mix[arm] > 0 ? (
                  <span
                    key={arm}
                    className="h-full rounded-full"
                    style={{ width: `${point.arm_mix[arm] * 100}%`, background: palette.series[i] }}
                  />
                ) : null,
              )}
            </div>
            <p className="mt-2 text-xs text-ink-2">
              {ARM_LABEL.mens_email} {pct(point.arm_mix.mens_email, 0)} · {ARM_LABEL.womens_email}{" "}
              {pct(point.arm_mix.womens_email, 0)} · none {pct(point.arm_mix.control, 0)}
            </p>
          </div>
        </div>

        <div className="rounded-xl border border-line bg-surface p-5">
          <p className="text-[13px] font-medium text-ink">Unit economics</p>
          <div className="mt-3 grid grid-cols-2 gap-3">
            <label className="text-xs text-ink-2">
              Cost per e-mail ($)
              <input
                type="number"
                min={0}
                step={0.01}
                value={cost}
                onChange={(e) => setCost(Math.max(0, Number(e.target.value)))}
                className="tabular mt-1 w-full rounded-md border border-line bg-surface px-2 py-1 text-[13px] text-ink"
              />
            </label>
            <label className="text-xs text-ink-2">
              Gross margin (%)
              <input
                type="number"
                min={1}
                max={100}
                step={1}
                value={Math.round(margin * 100)}
                onChange={(e) => setMargin(Math.min(1, Math.max(0.01, Number(e.target.value) / 100)))}
                className="tabular mt-1 w-full rounded-md border border-line bg-surface px-2 py-1 text-[13px] text-ink"
              />
            </label>
          </div>
          <dl className="mt-4 space-y-2 text-[13px]">
            <div className="flex justify-between gap-3">
              <dt className="text-ink-2">Break-even visit lift</dt>
              <dd className="tabular font-medium text-ink">{num(breakEven * 100, 1)} pp</dd>
            </div>
            <div className="flex justify-between gap-3">
              <dt className="text-ink-2">Most profitable budget</dt>
              <dd className="tabular font-medium text-ink">
                {best.budget}% · {usd(best.profit, 0)}
              </dd>
            </div>
            <div className="flex justify-between gap-3">
              <dt className="text-ink-2">Best single campaign to all</dt>
              <dd className="tabular font-medium text-ink">{usd(blastProfit, 0)}</dd>
            </div>
            <div className="flex justify-between gap-3 border-t border-line pt-2">
              <dt className="text-ink-2">GrowthPilot advantage</dt>
              <dd className={`tabular font-semibold ${best.profit >= blastProfit ? "text-good-text" : "text-critical"}`}>
                {signedUsd(best.profit - blastProfit, 0)} per 1,000
              </dd>
            </div>
          </dl>
          <p className="mt-3 text-xs leading-snug text-ink-2">
            Profit per 1,000 customers from held-out point estimates; revenue per visit ({usd(rpv, 2)})
            is measured on training customers.
          </p>
          {everyone && data.robustness && (
            <p className="mt-2 border-t border-line pt-2 text-xs leading-snug text-ink">
              Caveat: across {data.robustness.n_splits} random splits, routing everyone by segment beat the
              best single campaign by a median of {signed(everyone.median, 1)} visits per 1,000, significant
              in {everyone.splits_significantly_better} of {data.robustness.n_splits}. Treat that advantage as
              unproven; the small-budget gain is the robust one.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
