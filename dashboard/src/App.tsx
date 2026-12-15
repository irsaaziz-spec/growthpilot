import { useEffect, useState } from "react";
import { BanditPanel } from "./components/BanditPanel";
import { BriefPanel } from "./components/BriefPanel";
import { BudgetPlanner } from "./components/BudgetPlanner";
import { ExperimentPanel } from "./components/ExperimentPanel";
import { ModelsPanel } from "./components/ModelsPanel";
import { RobustnessCard } from "./components/RobustnessCard";
import { SegmentsPanel } from "./components/SegmentsPanel";
import { Section, StatTile } from "./components/ui";
import { num, pct, pp, signedUsd, usd } from "./lib/format";
import { useTheme } from "./lib/theme";
import type { Results } from "./types";

const REPO_URL: string | undefined = import.meta.env.VITE_REPO_URL;

const NAV = [
  ["brief", "Brief"],
  ["planner", "Planner"],
  ["experiment", "Experiment"],
  ["segments", "Segments"],
  ["learning", "Learning"],
  ["models", "Models"],
] as const;

export default function App() {
  const theme = useTheme();
  const [data, setData] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}data/growthpilot.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json() as Promise<Results>;
      })
      .then(setData)
      .catch((e: unknown) => setError(String(e)));
  }, []);

  return (
    <div className="min-h-screen bg-page text-ink">
      <header className="sticky top-0 z-20 border-b border-line bg-page/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center gap-6 px-5 py-3">
          <a href="#top" className="flex items-center gap-2 font-semibold tracking-tight">
            <svg viewBox="0 0 32 32" className="h-6 w-6" aria-hidden="true">
              <rect width="32" height="32" rx="8" fill="var(--s1)" />
              <path d="M8 22l6-6 4 4 7-9" stroke="white" strokeWidth="3" fill="none" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            GrowthPilot
          </a>
          <nav className="hidden gap-4 text-[13px] text-ink-2 md:flex">
            {NAV.map(([id, label]) => (
              <a key={id} href={`#${id}`} className="hover:text-ink">
                {label}
              </a>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-3">
            {REPO_URL && (
              <a href={REPO_URL} className="text-[13px] text-ink-2 hover:text-ink">
                GitHub
              </a>
            )}
            <button
              type="button"
              onClick={theme.cycle}
              className="rounded-lg border border-line px-2.5 py-1 text-xs text-ink-2 hover:text-ink"
              aria-label="Switch colour theme"
            >
              Theme: {theme.pref}
            </button>
          </div>
        </div>
      </header>

      <main id="top" className="mx-auto max-w-7xl px-5 pb-16">
        {error && (
          <p className="mt-10 rounded-xl border border-line bg-surface p-5 text-[13px] text-critical">
            Could not load results ({error}). Run <code>growthpilot run</code> to generate
            dashboard/public/data/growthpilot.json.
          </p>
        )}
        {!data && !error && <p className="mt-10 text-[13px] text-ink-2">Loading the latest run…</p>}
        {data && <Dashboard data={data} palette={theme.palette} />}
      </main>
    </div>
  );
}

function Dashboard({ data, palette }: { data: Results; palette: ReturnType<typeof useTheme>["palette"] }) {
  const curves = Object.fromEntries(data.policy.curves.map((c) => [c.key, c]));
  const b0 = data.policy.budgets[0];
  const at = (key: string) => curves[key].points.find((p) => Math.abs(p.budget - b0) < 1e-9)!.visit.value;
  const perEmail = (at("segments") * 1000) / b0;
  const perEmailRandom = (at("random") * 1000) / b0;
  const comp = data.policy.comparisons.find((c) => c.b === "random" && c.budget === b0 && c.outcome === "visit");
  const econ = data.policy.economics;
  const gain = econ.profit_gain_vs_blast_per_1000;
  const robust = data.robustness?.rows.find((r) => r.key === `${b0.toFixed(2)}_random`);
  const mensVisit = data.readout.find((r) => r.outcome === "visit" && r.arm === "mens_email")!;
  const generated = new Date(data.meta.generated_at);

  return (
    <>
      <div className="pt-10">
        <p className="text-[13px] text-ink-2">
          Run {data.meta.run_id} · {generated.toLocaleString("en-US", { dateStyle: "medium", timeStyle: "short" })} ·{" "}
          {data.meta.dataset.customers.toLocaleString("en-US")} customers in a randomised e-mail experiment
        </p>
        <h1 className="mt-2 max-w-4xl text-3xl font-semibold tracking-tight text-ink md:text-4xl">
          Causal AI that decides who to e-mail, what to say, and keeps learning.
        </h1>
        <p className="mt-3 max-w-3xl text-[15px] leading-relaxed text-ink-2">
          Uplift models find the customers an e-mail actually changes, an honest policy tree turns them
          into a rulebook, Claude writes the copy and the weekly brief under numeric guardrails, and
          Thompson sampling keeps testing in production. Every number below comes from held-out data.
        </p>
      </div>

      <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile
          label={`Visits per 1,000 e-mails at a ${pct(b0, 0)} send`}
          value={num(perEmail, 0)}
          delta={{
            text: `${num(perEmail / perEmailRandom, 1)}× random targeting (${num(perEmailRandom, 0)})`,
            good: comp?.significant ? perEmail > perEmailRandom : null,
          }}
          note={comp ? `Gain 95% CI ${num(comp.relative_ci![0] * 100, 0)}% to ${num(comp.relative_ci![1] * 100, 0)}%` : undefined}
        />
        {robust ? (
          <StatTile
            label={`Random splits where the ${pct(b0, 0)} send beats random`}
            value={`${robust.splits_better} of ${data.robustness!.n_splits}`}
            delta={{ text: `Median +${num(robust.median, 1)} visits per 1,000 customers`, good: true }}
            note="Selection, segmentation and evaluation re-run on every split"
          />
        ) : (
          <StatTile
            label="Profit per 1,000 customers"
            value={usd(econ.profit_optimal.profit_per_1000.value, 0)}
            delta={{
              text: `${signedUsd(gain.value, 0)} vs best single campaign to all`,
              good: gain.ci_low > 0 ? true : null,
            }}
            note={`Gain 95% CI ${usd(gain.ci_low, 0)} to ${usd(gain.ci_high, 0)} · ${usd(econ.cost_per_email, 2)} per e-mail, ${pct(econ.gross_margin, 0)} margin`}
          />
        )}
        <StatTile
          label="A/B-test opportunity cost recovered"
          value={pct(data.bandit.regret_recovered_vs_ab_test, 0)}
          delta={{ text: "Thompson sampling vs a uniform split", good: null }}
          note="Unbiased replay on the real experiment log"
        />
        <StatTile
          label="Men's e-mail visit lift"
          value={pp(mensVisit.effect.value, 1)}
          delta={{ text: `${num(mensVisit.relative_lift * 100, 0)}% more visits than no e-mail`, good: true }}
          note={`95% CI ${pp(mensVisit.effect.ci_low, 1)} to ${pp(mensVisit.effect.ci_high, 1)}`}
        />
      </div>

      <Section
        id="brief"
        eyebrow="AI growth brief"
        title="This week's brief"
        lede="Claude writes from a fact sheet the pipeline computes; a guardrail checks that every number in the brief appears in that fact sheet before it ships."
      >
        <BriefPanel data={data} />
      </Section>

      <Section
        id="planner"
        eyebrow="Decision"
        title="How many customers to e-mail, and who"
        lede="Every strategy is scored on customers the models never saw, with doubly-robust estimates. Drag the budget, switch to profit, and change the unit economics."
      >
        <BudgetPlanner data={data} palette={palette} />
        <RobustnessCard data={data} palette={palette} />
      </Section>

      <Section
        id="experiment"
        eyebrow="Evidence"
        title="The randomised experiment"
        lede="Before any model: did the campaigns work, and for whom? These numbers come straight from the randomised test."
      >
        <ExperimentPanel data={data} palette={palette} />
      </Section>

      <Section
        id="segments"
        eyebrow="Targeting"
        title="Segments, campaigns and copy"
        lede="An interpretable rulebook the CRM team can audit, with an e-mail for each segment."
      >
        <SegmentsPanel data={data} palette={palette} />
      </Section>

      <Section
        id="learning"
        eyebrow="Automation"
        title="Always-on learning"
        lede="A fixed A/B/n test spends two-thirds of its traffic on arms it will later drop. A bandit shifts traffic while it learns."
      >
        <BanditPanel data={data} palette={palette} />
      </Section>

      <Section
        id="models"
        eyebrow="MLOps"
        title="Models, checks and governance"
        lede="Four meta-learners compete; a champion/challenger gate decides what serves; data contracts and drift checks guard every run."
      >
        <ModelsPanel data={data} palette={palette} />
      </Section>

      <footer className="mt-6 border-t border-line pt-6 text-xs leading-relaxed text-ink-2">
        <p>
          Data: Kevin Hillstrom's MineThatData E-Mail Analytics Challenge (2008), 64,000 customers randomised
          to a men's e-mail, a women's e-mail or no e-mail. Generated by GrowthPilot {data.meta.version} in{" "}
          {num(Object.values(data.timings_seconds).reduce((a, b) => a + b, 0), 0)} s
          {data.meta.fast_mode ? " (fast mode)" : ""}; bootstrap draws: {data.meta.bootstrap_samples.toLocaleString("en-US")}.
        </p>
      </footer>
    </>
  );
}
