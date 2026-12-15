import { useState } from "react";
import { ARM_LABEL, num, pct, pp, usd } from "../lib/format";
import type { Palette } from "../lib/theme";
import type { Campaign, Results, Segment } from "../types";
import { Chip, StatusIcon } from "./ui";

const SLOT = { mens_email: 0, womens_email: 1 } as const;

/** Inline lift bar for a table row: bar from 0, CI whisker and the break-even tick. */
function MiniLift({
  seg,
  max,
  breakEven,
  palette,
}: {
  seg: Segment;
  max: number;
  breakEven: number;
  palette: Palette;
}) {
  const e = seg.uplift[seg.recommended_arm];
  const w = 120;
  const x = (v: number) => (Math.max(0, v) / max) * w;
  const color = palette.series[SLOT[seg.recommended_arm]];
  const len = x(e.value);
  const r = Math.min(4, len);
  return (
    <svg width={w + 4} height={16} aria-hidden="true" className="shrink-0">
      <path d={`M0,3H${len - r}A${r},${r} 0 0 1 ${len},${3 + r}V${13 - r}A${r},${r} 0 0 1 ${len - r},13H0Z`} fill={color} />
      <g stroke={palette.ink} strokeWidth={1.5} opacity={0.8}>
        <line x1={x(e.ci_low)} x2={x(e.ci_high)} y1={8} y2={8} />
        <line x1={x(e.ci_low)} x2={x(e.ci_low)} y1={5} y2={11} />
        <line x1={x(e.ci_high)} x2={x(e.ci_high)} y1={5} y2={11} />
      </g>
      <line x1={x(breakEven)} x2={x(breakEven)} y1={0} y2={16} stroke={palette.ink2} strokeWidth={1.5} strokeDasharray="3 2" />
    </svg>
  );
}

export function SegmentsPanel({ data, palette }: { data: Results; palette: Palette }) {
  const [selected, setSelected] = useState(data.segments[0].code);
  const breakEven = data.policy.economics.break_even_uplift;
  const max = Math.max(...data.segments.map((s) => s.uplift[s.recommended_arm].ci_high)) * 1.05;
  const seg = data.segments.find((s) => s.code === selected)!;
  const campaign = data.ai.campaigns.find((c) => c.segment_code === selected);

  return (
    <div className="grid gap-5 xl:grid-cols-[1.25fr_1fr]">
      <div className="rounded-xl border border-line bg-surface p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-[15px] font-semibold text-ink">The targeting rulebook</h3>
          <p className="flex items-center gap-2 text-xs text-ink-2">
            <span className="inline-block h-0 w-4 border-t-[1.5px] border-dashed border-ink-2" aria-hidden="true" />
            Break-even lift {num(breakEven * 100, 1)} pp
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="tabular w-full text-left text-[13px]">
            <thead>
              <tr className="border-b border-line text-ink-2">
                <th className="px-2 py-2 font-medium">Segment</th>
                <th className="px-2 py-2 font-medium">Send</th>
                <th className="px-2 py-2 text-right font-medium">Share</th>
                <th className="px-2 py-2 font-medium">Visit lift, 95% CI</th>
              </tr>
            </thead>
            <tbody>
              {data.segments.map((s) => {
                const active = s.code === selected;
                const e = s.uplift[s.recommended_arm];
                return (
                  <tr
                    key={s.code}
                    tabIndex={0}
                    aria-selected={active}
                    onClick={() => setSelected(s.code)}
                    onKeyDown={(ev) => (ev.key === "Enter" || ev.key === " ") && setSelected(s.code)}
                    className={`cursor-pointer border-b border-line align-top last:border-0 ${
                      active ? "bg-surface-2" : "hover:bg-surface-2/60"
                    }`}
                  >
                    <td className="px-2 py-2.5">
                      <p className="font-medium text-ink">{s.code}</p>
                      <p className="mt-0.5 max-w-64 text-xs leading-snug text-ink-2">{s.rule}</p>
                    </td>
                    <td className="px-2 py-2.5 whitespace-nowrap text-ink">
                      <span className="flex items-center gap-2">
                        <span className="h-2.5 w-2.5 rounded-sm" style={{ background: palette.series[SLOT[s.recommended_arm]] }} />
                        {ARM_LABEL[s.recommended_arm]}
                      </span>
                    </td>
                    <td className="px-2 py-2.5 text-right text-ink">{pct(s.share, 0)}</td>
                    <td className="px-2 py-2.5">
                      <div className="flex items-center gap-3">
                        <MiniLift seg={s} max={max} breakEven={breakEven} palette={palette} />
                        <span className="whitespace-nowrap text-ink">{pp(e.value, 1)}</span>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs leading-snug text-ink-2">
          Borders are drawn by a depth-3 tree distilled from the champion uplift model on training
          customers; each segment's lift is then re-estimated from cross-fitted doubly-robust scores, so
          the tree cannot grade its own homework. Select a segment to see its e-mail.
        </p>
      </div>

      <SegmentDetail seg={seg} campaign={campaign} palette={palette} />
    </div>
  );
}

function SegmentDetail({
  seg,
  campaign,
  palette,
}: {
  seg: Segment;
  campaign: Campaign | undefined;
  palette: Palette;
}) {
  const p = seg.profile;
  const facts: [string, string][] = [
    ["Customers", seg.size.toLocaleString("en-US")],
    ["Months since last purchase", num(p.avg_recency_months, 1)],
    ["12-month spend", usd(p.avg_12m_spend_usd, 0)],
    ["Visit rate without e-mail", pct(seg.baseline_visit_rate, 1)],
    ["Web channel", pct(p.share_web_channel, 0)],
    ["New customers", pct(p.share_new_customers, 0)],
  ];
  return (
    <div className="rounded-xl border border-line bg-surface p-5">
      <p className="text-xs font-medium text-ink-2">{seg.code}</p>
      <h3 className="mt-0.5 text-lg font-semibold text-ink">{campaign?.persona ?? seg.rule}</h3>
      <p className="mt-1 text-[13px] text-ink-2">{seg.rule}</p>
      <dl className="mt-4 grid grid-cols-3 gap-x-4 gap-y-3">
        {facts.map(([k, v]) => (
          <div key={k}>
            <dt className="text-xs text-ink-2">{k}</dt>
            <dd className="tabular text-[13px] font-medium text-ink">{v}</dd>
          </div>
        ))}
      </dl>
      <div className="mt-4 space-y-1.5 border-t border-line pt-3 text-[13px]">
        {(["mens_email", "womens_email"] as const).map((arm) => {
          const e = seg.uplift[arm];
          return (
            <p key={arm} className="flex items-center justify-between gap-3">
              <span className="flex items-center gap-2 text-ink">
                <span className="h-2.5 w-2.5 rounded-sm" style={{ background: palette.series[SLOT[arm]] }} />
                {ARM_LABEL[arm]}
                {arm === seg.recommended_arm && <Chip>recommended</Chip>}
              </span>
              <span className="tabular text-ink">
                {pp(e.value, 1)} <span className="text-ink-2">[{pp(e.ci_low, 1)}, {pp(e.ci_high, 1)}]</span>
              </span>
            </p>
          );
        })}
      </div>

      {campaign && (
        <div className="mt-5 border-t border-line pt-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-[13px] font-medium text-ink">The e-mail</p>
            <span className="flex items-center gap-2 text-xs text-ink-2">
              <StatusIcon ok={campaign.lint_issues.length === 0} />
              {campaign.lint_issues.length === 0
                ? "Passed brand and compliance lint"
                : `${campaign.lint_issues.length} lint issue(s)`}
              {" · "}
              {campaign.source === "claude" ? "written by Claude" : "offline template"}
            </span>
          </div>
          <p className="mt-1 text-xs italic text-ink-2">{campaign.strategy}</p>
          <ul className="mt-3 space-y-2">
            {campaign.variants.map((v) => (
              <li key={v.subject} className="rounded-lg border border-line px-3 py-2">
                <div className="flex items-start justify-between gap-3">
                  <p className="text-[13px] font-medium text-ink">{v.subject}</p>
                  <Chip>{v.angle}</Chip>
                </div>
                <p className="mt-0.5 text-xs text-ink-2">{v.preheader}</p>
              </li>
            ))}
          </ul>
          <div className="mt-3 rounded-lg bg-surface-2 p-4">
            <p className="text-[13px] leading-relaxed text-ink">{campaign.body}</p>
            <span className="mt-3 inline-block rounded-md bg-ink px-3 py-1.5 text-xs font-medium text-surface">
              {campaign.cta}
            </span>
            <p className="mt-3 text-[11px] leading-snug text-ink-2">{campaign.footer}</p>
          </div>
          <p className="mt-2 text-xs text-ink-2">
            Three subject lines with distinct angles, so the Thompson sampler can learn which one works.
          </p>
        </div>
      )}
    </div>
  );
}
