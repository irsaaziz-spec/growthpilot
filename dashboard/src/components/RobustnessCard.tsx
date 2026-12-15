import { num, signed } from "../lib/format";
import type { Palette } from "../lib/theme";
import type { Results } from "../types";
import { Card, Legend, Table } from "./ui";

const LABEL: Record<string, string> = {
  "0.10_random": "10% send vs random",
  "0.25_random": "25% send vs random",
  "0.50_random": "50% send vs random",
  all_random: "All budgets vs random",
  "0.10_response": "10% send vs response model",
  "0.50_response": "50% send vs response model",
  "0.10_cate": "10% send vs per-customer uplift",
  everyone_blast: "E-mail everyone vs best single campaign",
};

/** One dot per split, the median tick, zero, and this run's split. */
function Strip({
  values,
  median,
  published,
  lo,
  hi,
  palette,
}: {
  values: number[];
  median: number;
  published: number | null;
  lo: number;
  hi: number;
  palette: Palette;
}) {
  const w = 280;
  const h = 26;
  const x = (v: number) => 6 + ((v - lo) / (hi - lo || 1)) * (w - 12);
  return (
    <svg width={w} height={h} aria-hidden="true" className="shrink-0">
      <line x1={x(0)} x2={x(0)} y1={0} y2={h} stroke={palette.axis} />
      {values.map((v, i) => (
        <circle
          key={i}
          cx={x(v)}
          cy={h / 2 + (((i * 7) % 11) - 5) * 1.4}
          r={3.5}
          fill={palette.series[0]}
          fillOpacity={0.75}
          stroke={palette.surface}
          strokeWidth={1}
        />
      ))}
      {published !== null && (
        <circle cx={x(published)} cy={h / 2} r={4.5} fill={palette.series[1]} stroke={palette.surface} strokeWidth={2} />
      )}
      <line x1={x(median)} x2={x(median)} y1={3} y2={h - 3} stroke={palette.ink} strokeWidth={2} strokeLinecap="round" />
    </svg>
  );
}

export function RobustnessCard({ data, palette }: { data: Results; palette: Palette }) {
  const report = data.robustness;
  if (!report) return null;
  const rows = Object.keys(LABEL)
    .map((k) => report.rows.find((r) => r.key === k))
    .filter((r) => r !== undefined);
  const all = rows.flatMap((r) => r.values);
  const lo = Math.min(0, ...all);
  const hi = Math.max(0, ...all);
  const n = report.n_splits;
  const head = rows[0];

  return (
    <Card
      className="mt-5"
      title={`Does it hold up? The 10% send beats random targeting in ${head.splits_better} of ${n} random splits`}
      subtitle="Model selection, segmentation and doubly-robust evaluation re-run on fresh random 70/30 splits. Gains are extra visits per 1,000 held-out customers. Only the small-budget gains are robust."
      table={
        <Table
          head={["Comparison", "Median gain", "10th–90th percentile", "Better in", "Significantly better", "Significantly worse", "This run"]}
          align={["left", "right", "right", "right", "right", "right", "right"]}
          rows={rows.map((r) => [
            LABEL[r.key],
            signed(r.median, 1),
            `${signed(r.p10, 1)} to ${signed(r.p90, 1)}`,
            `${r.splits_better}/${n}`,
            `${r.splits_significantly_better}/${n}`,
            `${r.splits_significantly_worse}/${n}`,
            r.published === null ? "–" : signed(r.published, 1),
          ])}
        />
      }
    >
      <Legend
        items={[
          { label: "One random split", color: palette.series[0] },
          { label: "This run's split", color: palette.series[1] },
          { label: "Median", color: palette.ink, kind: "line" },
        ]}
      />
      <div className="mt-3 overflow-x-auto">
        <table className="tabular w-full text-left text-[13px]">
          <thead>
            <tr className="border-b border-line text-ink-2">
              <th className="px-2 py-2 font-medium">Comparison</th>
              <th className="px-2 py-2 font-medium">
                Gain per split ({num(lo, 0)} to {num(hi, 0)} visits per 1,000)
              </th>
              <th className="px-2 py-2 text-right font-medium">Median</th>
              <th className="px-2 py-2 text-right font-medium">Better in</th>
              <th className="px-2 py-2 text-right font-medium">Significant in</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key} className="border-b border-line last:border-0">
                <td className="px-2 py-1.5 text-ink">{LABEL[r.key]}</td>
                <td className="px-2 py-1.5">
                  <Strip values={r.values} median={r.median} published={r.published} lo={lo} hi={hi} palette={palette} />
                </td>
                <td className="px-2 py-1.5 text-right font-medium text-ink">{signed(r.median, 1)}</td>
                <td className="px-2 py-1.5 text-right text-ink">
                  {r.splits_better}/{n}
                </td>
                <td className="px-2 py-1.5 text-right text-ink">
                  {r.splits_significantly_better}/{n}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
