import { useState } from "react";
import { ARM_LABEL, num, pct, pp, pValue, SEGMENT_VALUE_LABEL, usd } from "../lib/format";
import type { Palette } from "../lib/theme";
import type { Estimate, Outcome, Results } from "../types";
import { CIBarChart } from "./CIBarChart";
import { Card, Legend, Table } from "./ui";

const ARMS = ["mens_email", "womens_email"] as const;

const OUTCOMES: { key: Outcome; title: string; fmt: (v: number) => string; tick: (v: number) => string; base: (v: number) => string }[] = [
  { key: "visit", title: "Site visits", fmt: (v) => pp(v, 1), tick: (v) => `${num(v * 100, 0)} pp`, base: (v) => pct(v, 1) },
  { key: "conversion", title: "Purchases", fmt: (v) => pp(v, 2), tick: (v) => `${num(v * 100, 1)} pp`, base: (v) => pct(v, 2) },
  {
    key: "spend",
    title: "Spend per customer",
    fmt: (v) => (v >= 0 ? "+" : "") + usd(v, 2),
    tick: (v) => usd(v, 2),
    base: (v) => usd(v, 2),
  },
];

const ORDER: Record<string, string[]> = {
  purchase_profile: ["mens_only", "womens_only", "both"],
  recency_bucket: ["1-3m", "4-6m", "7-9m", "10-12m"],
  value_tier: ["<$100", "$100-350", "$350+"],
};

function segmentLabel(dimension: string, value: string): string {
  if (dimension === "newbie") return value === "1" ? "New customer" : "Existing customer";
  if (dimension === "recency_bucket") return `${value.replace("m", "")} months`;
  return SEGMENT_VALUE_LABEL[value] ?? value;
}

export function ExperimentPanel({ data, palette }: { data: Results; palette: Palette }) {
  const [dimension, setDimension] = useState("purchase_profile");
  const rows = (o: Outcome) => data.readout.filter((r) => r.outcome === o);
  const holmSignificant = data.readout.filter((r) => r.p_value_holm < 0.05).length;
  const dim = data.heterogeneity.find((d) => d.dimension === dimension)!;
  const order = ORDER[dimension];
  const segs = [...dim.segments].sort((a, b) =>
    order ? order.indexOf(a.segment) - order.indexOf(b.segment) : a.segment.localeCompare(b.segment),
  );
  const series = ARMS.map((a, i) => ({ key: a, label: ARM_LABEL[a], color: palette.series[i] }));

  return (
    <div className="space-y-5">
      <Card
        title="Did each campaign work?"
        subtitle={`Two-week lift compared with the no-e-mail control group · all ${data.meta.dataset.customers.toLocaleString("en-US")} customers · whiskers show 95% CIs · ${holmSignificant} of ${data.readout.length} lifts significant after Holm correction`}
        table={
          <Table
            head={["Outcome", "Campaign", "No e-mail", "E-mailed", "Lift", "95% CI", "Holm p"]}
            align={["left", "left", "right", "right", "right", "right", "right"]}
            rows={data.readout.map((r) => {
              const o = OUTCOMES.find((x) => x.key === r.outcome)!;
              return [
                o.title,
                ARM_LABEL[r.arm],
                o.base(r.control_mean),
                o.base(r.treated_mean),
                o.fmt(r.effect.value),
                `${o.fmt(r.effect.ci_low)} to ${o.fmt(r.effect.ci_high)}`,
                r.p_value_holm < 0.001 ? "< 0.001" : r.p_value_holm.toFixed(3),
              ];
            })}
          />
        }
      >
        <div className="grid gap-6 md:grid-cols-3">
          {OUTCOMES.map((o) => {
            const rs = rows(o.key);
            return (
              <div key={o.key}>
                <p className="text-[13px] font-semibold text-ink">{o.title}</p>
                <p className="mb-2 text-xs text-ink-2">No e-mail: {o.base(rs[0].control_mean)}</p>
                <CIBarChart
                  rows={rs.map((r, i) => ({
                    label: ARM_LABEL[r.arm],
                    values: { lift: r.effect },
                    color: palette.series[i],
                  }))}
                  series={[{ key: "lift", label: "Lift", color: palette.series[0] }]}
                  palette={palette}
                  format={o.fmt}
                  tickFormat={o.tick}
                  labelWidth={118}
                  thickness={22}
                  headroom={1.45}
                />
              </div>
            );
          })}
        </div>
      </Card>

      <Card
        title="Who does each campaign move?"
        subtitle="Visit lift by segment, straight from the randomised experiment (no model) · whiskers show 95% CIs"
        table={
          <Table
            head={["Segment", "Customers", "Visit rate without e-mail", "Men's e-mail lift", "Women's e-mail lift"]}
            align={["left", "right", "right", "right", "right"]}
            rows={segs.map((s) => [
              segmentLabel(dimension, s.segment),
              s.size.toLocaleString("en-US"),
              pct(s.baseline, 1),
              ciText(s.mens_email),
              ciText(s.womens_email),
            ])}
          />
        }
      >
        <div className="mb-4 flex flex-wrap gap-2" role="group" aria-label="Segment by">
          {data.heterogeneity.map((d) => (
            <button
              key={d.dimension}
              type="button"
              aria-pressed={d.dimension === dimension}
              onClick={() => setDimension(d.dimension)}
              className={`rounded-full border px-3 py-1 text-xs ${
                d.dimension === dimension
                  ? "border-transparent bg-ink font-medium text-surface"
                  : "border-line text-ink-2 hover:text-ink"
              }`}
            >
              {d.label}
            </button>
          ))}
        </div>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <Legend items={series.map((s) => ({ label: s.label, color: s.color }))} />
          <p className="text-xs text-ink-2">
            Does the effect differ across these segments? Men's e-mail {pValue(dim.q_test_p.mens_email)} · women's
            e-mail {pValue(dim.q_test_p.womens_email)} (Cochran's Q)
          </p>
        </div>
        <CIBarChart
          rows={segs.map((s) => ({
            label: segmentLabel(dimension, s.segment),
            sublabel: `${s.size.toLocaleString("en-US")} customers`,
            values: { mens_email: s.mens_email, womens_email: s.womens_email },
          }))}
          series={series}
          palette={palette}
          format={(v) => pp(v, 1)}
          tickFormat={(v) => `${num(v * 100, 0)} pp`}
          labelWidth={170}
          headroom={1.12}
        />
      </Card>
    </div>
  );
}

function ciText(e: Estimate): string {
  return `${pp(e.value, 1)} [${pp(e.ci_low, 1)}, ${pp(e.ci_high, 1)}]`;
}
