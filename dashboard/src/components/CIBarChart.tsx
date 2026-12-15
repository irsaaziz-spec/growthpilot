import { useEffect, useRef, useState, type ReactNode } from "react";
import type { Palette } from "../lib/theme";
import type { Estimate } from "../types";
import { TooltipBox } from "./ui";

/** Horizontal bars with 95% CI whiskers: square at the baseline, 4px rounded data end,
 *  2px surface gap between paired bars, one value label at the tip. */

export interface BarSeries {
  key: string;
  label: string;
  color: string;
}

export interface BarRow {
  label: string;
  sublabel?: string;
  values: Record<string, Estimate>;
  /** Overrides the series colour (single-series charts coloured by entity). */
  color?: string;
}

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

export function niceTicks(min: number, max: number, count = 4): number[] {
  const span = max - min || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 5, 10].find((m) => m * mag >= raw) ?? 10) * mag;
  const ticks: number[] = [];
  for (let t = Math.ceil(min / step) * step; t <= max + 1e-12; t += step) {
    ticks.push(Math.abs(t) < 1e-12 ? 0 : Number(t.toPrecision(12)));
  }
  return ticks;
}

function barPath(x0: number, x1: number, y: number, h: number): string {
  const len = Math.abs(x1 - x0);
  const r = Math.min(4, len, h / 2);
  if (x1 >= x0) {
    return `M${x0},${y}H${x1 - r}A${r},${r} 0 0 1 ${x1},${y + r}V${y + h - r}A${r},${r} 0 0 1 ${x1 - r},${y + h}H${x0}Z`;
  }
  return `M${x0},${y}H${x1 + r}A${r},${r} 0 0 0 ${x1},${y + r}V${y + h - r}A${r},${r} 0 0 0 ${x1 + r},${y + h}H${x0}Z`;
}

export function CIBarChart({
  rows,
  series,
  palette,
  format,
  tickFormat,
  labelWidth = 150,
  thickness = 18,
  reference,
  headroom = 1.3,
  ci = true,
}: {
  rows: BarRow[];
  series: BarSeries[];
  palette: Palette;
  format: (v: number) => string;
  tickFormat: (v: number) => string;
  labelWidth?: number;
  thickness?: number;
  reference?: { value: number; label: string };
  headroom?: number;
  /** Draw 95% CI whiskers (off for plain magnitudes such as importances). */
  ci?: boolean;
}): ReactNode {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const gap = 2;
  const rowPad = 18;
  const groupH = series.length * thickness + (series.length - 1) * gap;
  const rowH = groupH + rowPad;
  const top = reference ? 22 : 4;
  const axisH = 28;
  const height = top + rows.length * rowH + axisH;

  const all = rows.flatMap((r) => series.map((s) => r.values[s.key]));
  const lo = Math.min(0, ...all.map((e) => e.ci_low), reference?.value ?? 0);
  const hiData = Math.max(...all.map((e) => Math.max(e.ci_high, e.value)), reference?.value ?? 0);
  const ticks = niceTicks(lo, hiData * headroom);
  const domainHi = Math.max(hiData * headroom, ticks[ticks.length - 1]);
  const plotL = labelWidth;
  const plotR = Math.max(plotL + 50, width - 8);
  const x = (v: number) => plotL + ((v - lo) / (domainHi - lo || 1)) * (plotR - plotL);

  return (
    <div ref={ref} className="relative w-full" onMouseLeave={() => setHover(null)}>
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label="Bar chart with confidence intervals">
          {ticks.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={top} y2={height - axisH} stroke={palette.grid} />
              <text x={x(t)} y={height - 8} textAnchor="middle" fontSize={12} fill={palette.ink2} className="tabular">
                {tickFormat(t)}
              </text>
            </g>
          ))}
          <line x1={x(0)} x2={x(0)} y1={top} y2={height - axisH} stroke={palette.axis} />
          {reference && (
            <g>
              <line
                x1={x(reference.value)}
                x2={x(reference.value)}
                y1={top - 4}
                y2={height - axisH}
                stroke={palette.ink2}
                strokeWidth={1.5}
                strokeDasharray="6 4"
              />
              <text x={x(reference.value) + 6} y={top - 8} fontSize={12} fill={palette.ink2}>
                {reference.label}
              </text>
            </g>
          )}
          {rows.map((row, i) => {
            const y0 = top + i * rowH + rowPad / 2;
            return (
              <g key={row.label} onMouseEnter={() => setHover(i)}>
                <rect x={0} y={y0 - rowPad / 2} width={width} height={rowH} fill="transparent" />
                <text x={0} y={y0 + groupH / 2 - (row.sublabel ? 7 : 0)} dominantBaseline="central" fontSize={13} fill={palette.ink}>
                  {row.label}
                </text>
                {row.sublabel && (
                  <text x={0} y={y0 + groupH / 2 + 10} dominantBaseline="central" fontSize={12} fill={palette.ink2}>
                    {row.sublabel}
                  </text>
                )}
                {series.map((s, k) => {
                  const est = row.values[s.key];
                  const yb = y0 + k * (thickness + gap);
                  const tip = est.value >= 0 ? Math.max(est.ci_high, est.value) : Math.min(est.ci_low, est.value);
                  const cy = yb + thickness / 2;
                  return (
                    <g key={s.key}>
                      <path d={barPath(x(0), x(est.value), yb, thickness)} fill={row.color ?? s.color} />
                      {ci && (
                        <g stroke={palette.ink} strokeWidth={1.5} opacity={0.8}>
                          <line x1={x(est.ci_low)} x2={x(est.ci_high)} y1={cy} y2={cy} />
                          <line x1={x(est.ci_low)} x2={x(est.ci_low)} y1={cy - 4} y2={cy + 4} />
                          <line x1={x(est.ci_high)} x2={x(est.ci_high)} y1={cy - 4} y2={cy + 4} />
                        </g>
                      )}
                      <text
                        x={x(tip) + (est.value >= 0 ? 8 : -8)}
                        y={cy}
                        dominantBaseline="central"
                        textAnchor={est.value >= 0 ? "start" : "end"}
                        fontSize={12}
                        fill={palette.ink}
                        className="tabular"
                      >
                        {format(est.value)}
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })}
        </svg>
      )}
      {hover !== null && (
        <div
          className="pointer-events-none absolute z-10"
          style={{ left: Math.min(plotL, Math.max(0, width - 260)), top: top + (hover + 1) * rowH }}
        >
          <TooltipBox
            title={rows[hover].label}
            rows={series.map((s) => {
              const e = rows[hover].values[s.key];
              return {
                label: s.label,
                value: ci ? `${format(e.value)} [${format(e.ci_low)}, ${format(e.ci_high)}]` : format(e.value),
                color: rows[hover].color ?? s.color,
              };
            })}
          />
        </div>
      )}
    </div>
  );
}
