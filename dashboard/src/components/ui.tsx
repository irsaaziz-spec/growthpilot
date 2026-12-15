import { useState, type ReactNode } from "react";

export function Section({
  id,
  eyebrow,
  title,
  lede,
  children,
}: {
  id: string;
  eyebrow: string;
  title: string;
  lede?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section id={id} className="scroll-mt-20 py-10">
      <p className="text-xs font-semibold uppercase tracking-wider text-ink-2">{eyebrow}</p>
      <h2 className="mt-1 text-2xl font-semibold tracking-tight text-ink">{title}</h2>
      {lede && <p className="mt-2 max-w-3xl text-[15px] leading-relaxed text-ink-2">{lede}</p>}
      <div className="mt-6">{children}</div>
    </section>
  );
}

/** A chart container with a chart/table switch: every chart has a table twin. */
export function Card({
  title,
  subtitle,
  children,
  table,
  className = "",
}: {
  title?: string;
  subtitle?: ReactNode;
  children: ReactNode;
  table?: ReactNode;
  className?: string;
}) {
  const [showTable, setShowTable] = useState(false);
  return (
    <div className={`rounded-xl border border-line bg-surface p-5 ${className}`}>
      {(title || table) && (
        <div className="mb-4 flex items-start justify-between gap-4">
          <div>
            {title && <h3 className="text-[15px] font-semibold text-ink">{title}</h3>}
            {subtitle && <p className="mt-1 text-[13px] leading-snug text-ink-2">{subtitle}</p>}
          </div>
          {table && (
            <div className="flex shrink-0 rounded-lg border border-line p-0.5 text-xs" role="group">
              {["Chart", "Table"].map((label) => {
                const active = (label === "Table") === showTable;
                return (
                  <button
                    key={label}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setShowTable(label === "Table")}
                    className={`rounded-md px-2.5 py-1 ${
                      active ? "bg-surface-2 font-medium text-ink" : "text-ink-2 hover:text-ink"
                    }`}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}
      {showTable ? table : children}
    </div>
  );
}

export function Legend({
  items,
}: {
  items: { label: string; color: string; kind?: "line" | "square" | "dash" | "wash" }[];
}) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1.5 text-[13px] text-ink">
      {items.map(({ label, color, kind = "square" }) => (
        <li key={label} className="flex items-center gap-2">
          <LegendKey color={color} kind={kind} />
          {label}
        </li>
      ))}
    </ul>
  );
}

function LegendKey({ color, kind }: { color: string; kind: "line" | "square" | "dash" | "wash" }) {
  if (kind === "line") return <span className="h-0.5 w-4 rounded-full" style={{ background: color }} />;
  if (kind === "dash")
    return (
      <span
        className="h-0 w-4"
        style={{ borderTop: `1.5px dashed ${color}` }}
        aria-hidden="true"
      />
    );
  if (kind === "wash")
    return <span className="h-3 w-4 rounded-sm" style={{ background: color, opacity: 0.25 }} />;
  return <span className="h-3 w-3 rounded-sm" style={{ background: color }} />;
}

export function StatTile({
  label,
  value,
  delta,
  note,
}: {
  label: string;
  value: string;
  delta?: { text: string; good: boolean | null };
  note?: string;
}) {
  return (
    <div className="rounded-xl border border-line bg-surface p-5">
      <p className="text-[13px] text-ink-2">{label}</p>
      <p className="mt-2 text-3xl font-semibold tracking-tight text-ink">{value}</p>
      {delta && (
        <p
          className={`mt-1.5 flex items-center gap-1 text-[13px] font-medium ${
            delta.good === null ? "text-ink-2" : delta.good ? "text-good-text" : "text-critical"
          }`}
        >
          {delta.good !== null && <span aria-hidden="true">{delta.good ? "▲" : "▼"}</span>}
          {delta.text}
        </p>
      )}
      {note && <p className="mt-1 text-xs text-ink-2">{note}</p>}
    </div>
  );
}

export function Chip({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "good" | "critical" }) {
  const tones = {
    neutral: "border-line text-ink-2",
    good: "border-line text-good-text",
    critical: "border-line text-critical",
  } as const;
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-medium ${tones[tone]}`}>
      {children}
    </span>
  );
}

export function StatusIcon({ ok }: { ok: boolean }) {
  return ok ? (
    <svg viewBox="0 0 16 16" className="h-4 w-4 shrink-0" aria-label="passed">
      <circle cx="8" cy="8" r="8" fill="var(--good)" />
      <path d="M4.5 8.2l2.2 2.2 4.8-4.8" stroke="white" strokeWidth="1.8" fill="none" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  ) : (
    <svg viewBox="0 0 16 16" className="h-4 w-4 shrink-0" aria-label="failed">
      <circle cx="8" cy="8" r="8" fill="var(--critical)" />
      <path d="M8 4v5M8 11.5v.5" stroke="white" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

export function Table({
  head,
  rows,
  align,
}: {
  head: string[];
  rows: ReactNode[][];
  align?: ("left" | "right")[];
}) {
  return (
    <div className="overflow-x-auto">
      <table className="tabular w-full text-left text-[13px]">
        <thead>
          <tr className="border-b border-line text-ink-2">
            {head.map((h, i) => (
              <th key={h} className={`px-2 py-2 font-medium ${align?.[i] === "right" ? "text-right" : ""}`}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, r) => (
            <tr key={r} className="border-b border-line last:border-0">
              {row.map((cell, i) => (
                <td key={i} className={`px-2 py-2 text-ink ${align?.[i] === "right" ? "text-right" : ""}`}>
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Tooltip body shared by every Recharts chart. */
export function TooltipBox({
  title,
  rows,
}: {
  title: string;
  rows: { label: string; value: string; color?: string }[];
}) {
  return (
    <div className="min-w-48 rounded-lg border border-line bg-surface px-3 py-2 text-[13px] shadow-lg">
      <p className="mb-1 font-medium text-ink">{title}</p>
      {rows.map((r) => (
        <p key={r.label} className="flex items-center justify-between gap-4 text-ink-2">
          <span className="flex items-center gap-2">
            {r.color && <span className="h-2 w-2 rounded-full" style={{ background: r.color }} />}
            {r.label}
          </span>
          <span className="tabular font-medium text-ink">{r.value}</span>
        </p>
      ))}
    </div>
  );
}
