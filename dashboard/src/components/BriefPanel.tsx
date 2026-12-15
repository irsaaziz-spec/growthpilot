import type { Results } from "../types";
import { Chip, StatusIcon } from "./ui";

export function BriefPanel({ data }: { data: Results }) {
  const { brief, grounding, mode, model, effort } = data.ai;
  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-line bg-surface p-6">
        <div className="flex flex-wrap items-center gap-2">
          <Chip>{mode === "claude" ? `Written by Claude · ${model} · effort ${effort}` : "Offline writer · same schema and guardrails"}</Chip>
          <span className="flex items-center gap-1.5 text-xs text-ink-2">
            <StatusIcon ok={grounding.passed} />
            {grounding.passed
              ? `All ${grounding.checked_numbers} numbers trace to the run's fact sheet${grounding.repaired ? " (after one self-correction)" : ""}`
              : `Unverified numbers: ${grounding.ungrounded.join(", ")}`}
          </span>
        </div>
        <p className="mt-4 text-xl font-semibold leading-snug tracking-tight text-ink md:text-2xl">{brief.headline}</p>
        <p className="mt-3 max-w-4xl text-[15px] leading-relaxed text-ink-2">{brief.summary}</p>
        <dl className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {brief.key_metrics.map((m) => (
            <div key={m.label} className="rounded-lg border border-line p-3">
              <dt className="text-xs text-ink-2">{m.label}</dt>
              <dd className="mt-1 text-lg font-semibold text-ink">{m.value}</dd>
              <dd className="mt-0.5 text-xs leading-snug text-ink-2">{m.context}</dd>
            </div>
          ))}
        </dl>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        {brief.recommendations.map((r, i) => (
          <div key={r.title} className="flex flex-col rounded-xl border border-line bg-surface p-5">
            <div className="flex items-start justify-between gap-3">
              <p className="text-xs font-medium text-ink-2">Recommendation {i + 1}</p>
              <Chip>{r.confidence} confidence</Chip>
            </div>
            <p className="mt-1 text-[15px] font-semibold text-ink">{r.title}</p>
            <p className="mt-2 text-[13px] leading-relaxed text-ink">{r.action}</p>
            <p className="mt-2 text-[13px] leading-relaxed text-ink-2">{r.rationale}</p>
            <p className="mt-auto pt-3 text-[13px] font-medium text-ink">{r.expected_impact}</p>
          </div>
        ))}
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-line bg-surface p-5">
          <p className="text-[15px] font-semibold text-ink">Risks and caveats</p>
          <ul className="mt-3 space-y-2 text-[13px] leading-relaxed text-ink-2">
            {brief.risks.map((r) => (
              <li key={r} className="flex gap-2">
                <span aria-hidden="true" className="mt-2 h-1 w-1 shrink-0 rounded-full bg-ink-2" />
                {r}
              </li>
            ))}
          </ul>
        </div>
        <div className="rounded-xl border border-line bg-surface p-5">
          <p className="text-[15px] font-semibold text-ink">Next experiments</p>
          <ul className="mt-3 space-y-3 text-[13px] leading-relaxed">
            {brief.next_experiments.map((e) => (
              <li key={e.hypothesis}>
                <p className="font-medium text-ink">{e.hypothesis}</p>
                <p className="text-ink-2">{e.design}</p>
                <p className="text-xs text-ink-2">Success metric: {e.success_metric}</p>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
