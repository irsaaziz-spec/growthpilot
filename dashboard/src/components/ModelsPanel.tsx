import { FEATURE_LABEL, num, pValue } from "../lib/format";
import type { Palette } from "../lib/theme";
import type { Results } from "../types";
import { CIBarChart } from "./CIBarChart";
import { Card, Chip, StatusIcon, Table } from "./ui";

const CHECK_LABEL: Record<string, string> = {
  schema_and_domains: "Schema, types and value domains",
  no_sample_ratio_mismatch: "No sample-ratio mismatch",
  covariates_balanced: "Covariates balanced across arms",
};

export function ModelsPanel({ data, palette }: { data: Results; palette: Palette }) {
  const drivers = Object.entries(data.uplift_drivers)
    .filter(([, v]) => v > 0)
    .sort((a, b) => b[1] - a[1]);
  const drift = Object.entries(data.drift.features).sort((a, b) => b[1] - a[1]);
  const dc = data.data_contract;

  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <Card
        className="lg:col-span-2"
        title="Uplift model leaderboard"
        subtitle="The champion is picked on a validation split by Qini; the test split is touched only for this final report. Policy AUC = incremental visits per 1,000 customers averaged over all budgets."
      >
        <Table
          head={["Learner", "Validation Qini", "Test Qini", "Uplift@30% men's / women's", "Policy AUC", "Fit time"]}
          align={["left", "right", "right", "right", "right", "right"]}
          rows={data.leaderboard.map((r) => [
            <span key={r.learner} className="flex items-center gap-2">
              <span className="font-medium">{r.learner}</span>
              {r.champion && <Chip tone="good">champion</Chip>}
              <span className="hidden text-xs text-ink-2 md:inline">{r.description}</span>
            </span>,
            num(r.val_qini_mean, 4),
            num(r.test_qini_mean, 4),
            `${num(r.test_uplift_at_30.mens_email * 100, 1)} / ${num(r.test_uplift_at_30.womens_email * 100, 1)} pp`,
            num(r.policy_auc_visits_per_1000, 1),
            `${num(r.seconds, 1)} s`,
          ])}
        />
      </Card>

      <Card
        title="What drives the segment borders"
        subtitle="Feature importance in the distilled policy tree (share of variance in predicted uplift it explains)"
      >
        <CIBarChart
          rows={drivers.map(([k, v]) => ({
            label: FEATURE_LABEL[k] ?? k,
            values: { imp: { value: v, ci_low: v, ci_high: v } },
          }))}
          series={[{ key: "imp", label: "Importance", color: palette.series[0] }]}
          palette={palette}
          format={(v) => `${num(v * 100, 0)}%`}
          tickFormat={(v) => `${num(v * 100, 0)}%`}
          labelWidth={190}
          thickness={16}
          headroom={1.15}
          ci={false}
        />
      </Card>

      <Card title="Data contract, drift and governance" subtitle="Checks that run before any model is trusted, and after it ships">
        <ul className="space-y-2 text-[13px]">
          {Object.entries(dc.checks).map(([k, ok]) => (
            <li key={k} className="flex items-center gap-2 text-ink">
              <StatusIcon ok={ok} />
              {CHECK_LABEL[k] ?? k}
            </li>
          ))}
        </ul>
        <dl className="mt-4 grid grid-cols-2 gap-3 text-[13px]">
          <div>
            <dt className="text-xs text-ink-2">Sample-ratio test</dt>
            <dd className="tabular font-medium text-ink">{pValue(dc.srm_p_value)}</dd>
          </div>
          <div>
            <dt className="text-xs text-ink-2">Largest covariate imbalance</dt>
            <dd className="tabular font-medium text-ink">|SMD| {num(dc.max_abs_smd, 3)}</dd>
          </div>
          <div>
            <dt className="text-xs text-ink-2">Feature drift (max PSI)</dt>
            <dd className="tabular flex items-center gap-1.5 font-medium text-ink">
              <StatusIcon ok={data.drift.status === "stable"} />
              {num(data.drift.max_psi, 3)} · {data.drift.status} (threshold {num(data.drift.threshold, 2)})
            </dd>
          </div>
          <div>
            <dt className="text-xs text-ink-2">Champion/challenger</dt>
            <dd className="flex items-center gap-1.5 font-medium text-ink">
              <StatusIcon ok={data.governance.promoted} />
              {data.governance.promoted ? "Promoted to serving" : "Kept previous champion"}
            </dd>
          </div>
        </dl>
        <p className="mt-3 text-xs leading-snug text-ink-2">{data.governance.reason}</p>
        <details className="mt-3 text-[13px]">
          <summary className="cursor-pointer text-ink-2 hover:text-ink">PSI by feature</summary>
          <Table
            head={["Feature", "PSI"]}
            align={["left", "right"]}
            rows={drift.map(([k, v]) => [FEATURE_LABEL[k] ?? k, num(v, 4)])}
          />
        </details>
      </Card>
    </div>
  );
}
