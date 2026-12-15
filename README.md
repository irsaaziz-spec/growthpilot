<div align="center">

# GrowthPilot

**Causal AI that decides who to e-mail, what to say, and keeps learning.**

[![CI](https://github.com/irsaaziz-spec/growthpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/irsaaziz-spec/growthpilot/actions/workflows/ci.yml)
[![Growth autopilot](https://github.com/irsaaziz-spec/growthpilot/actions/workflows/growth-autopilot.yml/badge.svg)](https://github.com/irsaaziz-spec/growthpilot/actions/workflows/growth-autopilot.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)
![Typed: mypy strict](https://img.shields.io/badge/typed-mypy%20strict-2A6DB2)
![Claude API](https://img.shields.io/badge/LLM-Claude%20Opus%205.5-D97757)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[**Live dashboard**](https://irsaaziz-spec.github.io/growthpilot/) · [Methodology](docs/methodology.md) · [Model card](docs/model_card.md) · [Latest growth brief](reports/growth_brief.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/dashboard-dark.png">
  <img alt="GrowthPilot dashboard: headline results" src="docs/images/dashboard.png" width="100%">
</picture>

</div>

Classic targeting scores customers by how likely they are to buy, so it spends the
budget on people who would have bought anyway. GrowthPilot targets **uplift**, the
change an e-mail *causes*. It runs as one automated pipeline on a real 64,000-customer
randomised experiment:

1. **Decide who.** Four causal meta-learners (S, T, X and DR on LightGBM) estimate each
   customer's uplift from each campaign. A shallow *honest* policy tree turns them into an
   auditable targeting rulebook, and unit economics decide who is worth an e-mail at all.
2. **Decide what to say.** Claude writes one e-mail per segment and a weekly growth brief
   from a fact sheet the pipeline computes. Guardrails check that every number in the
   brief appears in that fact sheet and that the copy passes brand and compliance rules.
3. **Keep learning.** Thompson sampling replaces the fixed A/B/n split. It is evaluated
   offline by unbiased replay on the real experiment log.
4. **Ship it.** A FastAPI decision service, a champion/challenger gate, data contracts,
   drift monitoring, a weekly GitHub Actions autopilot, and a React dashboard.

## Results

Two levels of evidence, both measured on customers the models never saw:

- **The published split** (seed 42): 19,200 held-out customers, doubly-robust estimates and
  paired bootstrap confidence intervals (2,000 draws). The dashboard, brief and API use it.
- **20 fresh random splits**: the whole protocol (model selection, segmentation, evaluation)
  re-run from scratch to see which gains replicate ([robustness report](reports/robustness.md)).

| Question | Published split (95% CI) | Across 20 random splits |
|---|---|---|
| E-mail the top 10%: GrowthPilot vs random targeting | **+89%** incremental visits: 15.2 vs 8.0 per 1,000 customers (CI +24% to +158%) | **Holds up**: median **+100%**, better in **18 of 20** |
| ...vs a classic response model | +70%: 15.2 vs 8.9 (CI +24% to +113%) | Smaller: median +23%, better in 17 of 20 |
| ...vs ranking customers one by one by predicted uplift | +60%: 15.2 vs 9.5 (CI +19% to +103%) | Smaller: median +20%, better in 18 of 20 |
| E-mail half the base: vs a response model | +40%: 47.5 vs 33.9 (CI +17% to +63%) | **Did not replicate**: median +1% |
| E-mail everyone: segment routing vs the best single campaign | +5.9 visits per 1,000 (CI +1% to +14%), i.e. +$14 profit per 1,000 | **Did not replicate**: median +0.7, significant in 0 of 20 |
| Thompson sampling vs a uniform A/B/n test (net visits per 1,000 decisions) | **140.8 vs 120.5**: recovers **91%** of the gap to the best campaign in hindsight (142.9) | Replayed over 20 orderings of the full log: 139.8–141.6 vs 119.1–123.9 (5th–95th pct) |

**The takeaway:** uplift targeting pays off when the contact budget is small. The best
segments respond about twice as much as the average customer, so a 10% send aimed at them
roughly doubles the incremental visits of a random one. As the send grows towards the whole
base, every sensible strategy converges, and picking the right campaign (here the men's
e-mail) captures nearly all the value. The brief says exactly this: it leads with the
replicated finding and marks the published split's personalisation gain as unproven.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/budget_curve-dark.png">
  <img alt="Incremental visits by contact budget for four targeting strategies" src="docs/images/budget_curve.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/robustness-dark.png">
  <img alt="Gains of GrowthPilot over each baseline across 20 random splits" src="docs/images/robustness.png" width="100%">
</picture>

**What did not win**, reported with the same rigour:

- At a **25% budget**, GrowthPilot beats random targeting in 17 of 20 splits, but the
  difference is significant in only 4.
- Against a response model or per-customer uplift ranking, the edge is small beyond a 10%
  send and averages out over all budgets (median +1.3 and +0.1 visits per 1,000).
- Personalisation lifts **visits**, but its effect on **purchases** (+14%, CI −6% to +35%)
  and **revenue** (+3%, CI −23% to +26%) is not significant on the published split.
- The contextual bandit (one sampler per purchase profile) did **not** beat the plain one
  (139.5 vs 140.8). Its extra parameters cost more exploration than the context saved.
- The champion learner (X-Learner, picked on validation Qini) is not the best on test
  Qini (S-Learner 0.046 vs 0.041). Selection never looks at the test set, so that gap stays
  visible. Across the 20 splits, validation picked X-Learner 14 times and S-Learner 6 times.

### Why it works: the experiment says who responds to what

The randomised test shows the effect is real (all six lifts are significant after Holm
correction) and **heterogeneous**: the women's e-mail lifts visits by +7.4 pp among
women's-line buyers but only +1.1 pp among men's-only buyers. The men's e-mail lifts
everyone, and customers who buy both lines most of all (+13.4 pp).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/heterogeneity-dark.png">
  <img alt="Visit lift of each campaign by purchase profile" src="docs/images/heterogeneity.png" width="100%">
</picture>

GrowthPilot turns that structure into **8 honest segments**. A depth-3 tree is distilled
from the champion model on training customers, and every segment's effect is then
re-estimated from cross-fitted doubly-robust scores, so the tree never grades its own
homework. The break-even lift (e-mail cost ÷ value of a visit) is 4.1 pp.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/segments-dark.png">
  <img alt="The targeting rulebook: visit lift of each segment's recommended campaign" src="docs/images/segments.png" width="100%">
</picture>

<details>
<summary><b>More charts: experiment readout and always-on learning</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/experiment_readout-dark.png">
  <img alt="Lift of each campaign on visits, purchases and spend" src="docs/images/experiment_readout.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bandit-dark.png">
  <img alt="Thompson sampling vs a uniform A/B/n test, replayed on the real log" src="docs/images/bandit.png" width="100%">
</picture>

</details>

## How it works

```mermaid
flowchart LR
    A["Hillstrom RCT<br/>64,000 customers"] --> B["Data contract<br/>schema · SRM · balance"]
    B --> C["Experiment readout<br/>+ heterogeneity scan"]
    B --> D["Uplift learners<br/>S · T · X · DR"]
    D --> E["Honest policy tree<br/>segments + DR effects"]
    E --> F["Off-policy evaluation<br/>doubly robust + bootstrap"]
    F --> G["Unit economics<br/>break-even · profit plan"]
    B --> H["Bandit replay<br/>Thompson sampling"]
    G --> I["Claude<br/>brief · copy · analyst agent"]
    C --> I
    H --> I
    I --> J{"Guardrails<br/>number grounding · copy lint<br/>SQL sandbox"}
    J --> K["Dashboard · decision API<br/>reports · model registry"]
```

| Stage | What happens | Why it matters |
|---|---|---|
| Data contract | Checksum, schema and domain rules, sample-ratio-mismatch test (p = 0.90), covariate balance (max \|SMD\| 0.009) | Broken randomisation silently invalidates everything downstream |
| Readout and heterogeneity | Welch tests with Holm correction; per-segment effects with Cochran's Q | Establishes *that* and *for whom* the campaigns work, model-free |
| Uplift learners | S, T, X and DR meta-learners on LightGBM; champion picked by validation Qini | Ranks customers by the change an e-mail causes, not by propensity |
| Honest segmentation | Tree distilled from the champion's effects; leaf effects from cross-fitted DR scores | Interpretable, auditable rules with unbiased per-segment estimates |
| Policy evaluation | Doubly-robust value of every strategy at every budget; paired bootstrap CIs | The only fair way to compare targeting policies offline |
| Economics | Value per visit = margin × revenue per visit; e-mail only where lift > break-even | Turns statistics into a send / don't-send decision |
| Always-on learning | Beta-Bernoulli Thompson sampling, replay-evaluated (Li et al., 2011) | Stops paying for fixed A/B splits while tests run |
| AI layer | Claude writes the brief and per-segment copy; an analyst agent answers questions with SQL | Closes the loop from model output to a decision a CRM team can act on |
| Governance | PSI drift, champion/challenger promotion gate, versioned model bundles | Safe weekly retraining without a human babysitting it |

### The Claude layer

- **Model and request settings.** `claude-opus-5-5` with an explicit `effort` (configurable).
  Brief and copy use **structured outputs** (`client.beta.messages.parse` with Pydantic
  schemas). Server-side **refusal fallbacks** are enabled, and `stop_reason` is checked
  before any output is read.
- **Numeric grounding guardrail.** Claude only sees a fact sheet of pre-computed numbers.
  Every number in its draft is extracted and matched against that fact sheet, allowing for
  display rounding. Any unmatched number triggers one self-correction round, and any number
  still unmatched after that is flagged in the dashboard.
- **Copy guardrails.** A linter enforces three subject lines with distinct angles (so the
  bandit can learn which one works), length limits, and no prices, statistics, urgency
  language or ALL-CAPS. A violation triggers one repair round.
- **Analyst agent.** `growthpilot ask "…"` runs a manual tool-use loop with two strict
  tools: `run_sql` and `get_fact_sheet`. SQL runs in DuckDB, where a parser allow-list
  permits a single `SELECT`, the engine blocks file, network and extension access, and
  results have a row cap and a timeout.
- **Free by default.** The AI layer runs offline unless you opt in: a deterministic writer
  produces the same schema and passes through the same guardrails. CI, the weekly run and
  the demo stay free and reproducible, and the committed brief and copy were produced this way.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (Python 3.11+) and Node 22 for the dashboard.

```bash
git clone https://github.com/irsaaziz-spec/growthpilot.git && cd growthpilot
uv sync
uv run growthpilot run            # full pipeline, ~45 s; downloads the 443 KB dataset
```

```bash
uv run growthpilot serve          # decision API: http://127.0.0.1:8000/docs
```

```bash
cd dashboard && npm ci && npm run dev
```

Everything above is free. Claude is optional and is the only paid part (Anthropic API,
billed per use). To have it write the brief and copy, and to use the analyst agent, sign in
with the Anthropic CLI (`ant auth login`) or set `ANTHROPIC_API_KEY`, then opt in:

```bash
uv run growthpilot run --llm claude
```

```bash
uv run growthpilot ask "Which segments should get the women's e-mail, and how sure are we?"
```

With Docker, `docker compose up` runs the pipeline once and then serves its model.

### Decision API

```bash
curl -s localhost:8000/v1/decide -H 'content-type: application/json' -d '{
  "customer_id": "c-1024", "recency": 2, "history": 310.5, "mens": 1, "womens": 1,
  "newbie": 0, "zip_code": "Urban", "channel": "Web"}'
```

```json
{
  "customer_id": "c-1024",
  "action": "mens_email",
  "action_label": "Men's e-mail",
  "segment": "Segment A",
  "segment_rule": "buys both lines, 12-month spend >$200",
  "segment_rank": 1,
  "segment_visit_lift": { "value": 0.1268, "ci_low": 0.096, "ci_high": 0.1576 },
  "individual_uplift": { "mens_email": 0.10349, "womens_email": 0.05336 },
  "break_even_uplift": 0.0412,
  "reason": "Segment A (buys both lines, 12-month spend >$200): the men's e-mail lifts visits by 12.7 pp (95% CI 9.6 to 15.8), above the 4.1 pp break-even."
}
```

Other endpoints: `POST /v1/decide/batch` (up to 10,000 customers), `GET /v1/policy`
(the rulebook), `GET /v1/campaigns`, `GET /v1/brief` and `GET /health`.

## Automation

| Workflow | Trigger | What it does |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | push, pull request | ruff, mypy (strict), 88 tests including an end-to-end run on the real data, dashboard build, Docker image + compose smoke test |
| [`growth-autopilot.yml`](.github/workflows/growth-autopilot.yml) | every Monday, or manually | re-runs the robustness study, retrains, re-evaluates, applies the promotion gate, regenerates brief, copy and charts, commits them, redeploys the dashboard |
| [`pages.yml`](.github/workflows/pages.yml) | push to `dashboard/` | builds and deploys the dashboard to GitHub Pages |

All three workflows are free for a public repository, and the weekly run never calls a
paid API: it always uses the offline writer. To try Claude there, add an
`ANTHROPIC_API_KEY` repository secret and start the workflow by hand with `claude`. To
publish the dashboard, set **Settings → Pages → Source** to **GitHub Actions**.

## Project layout

```
src/growthpilot/
  data/         dataset download + checksum, data contract, features (one path for training and serving)
  causal/       meta-learners, Qini / uplift@k, DR policy evaluation, honest policy tree, budget policies
  experiments/  Thompson sampling and replay evaluation
  llm/          Claude client, fact sheet, grounding guardrail, brief, copywriter, analyst agent, SQL sandbox
  monitoring/   PSI drift
  reporting/    charts (light and dark PNGs) and the Markdown brief
  api/          FastAPI decision service
  pipeline.py   the autopilot, stage by stage
  robustness.py the protocol re-run on many random splits
  cli.py        growthpilot run | ask | brief | robustness | serve | download
dashboard/      React 19 + TypeScript + Tailwind 4 + Recharts (static, GitHub Pages)
tests/          88 tests: metrics vs scikit-uplift, learner recovery, unbiasedness, API, CLI, agent loop, end to end
```

## Engineering notes

- **Verified metrics.** Qini and uplift@k match scikit-uplift 0.5.1 exactly, including on
  tied scores (`tests/fixtures/sklift_reference_cases.json`).
- **Tested statistics.** IPW and DR estimators are tested for unbiasedness with a
  deliberately wrong outcome model. Each learner must recover known heterogeneous effects
  on synthetic data.
- **Reproducible.** The dataset is checksummed, all seeds are fixed, and models are chosen
  on a validation split. The test split is used once, for the final report.
- **Stable charts.** The Inter font ships with the package (SIL OFL 1.1), so charts look the
  same everywhere, and a hash of each chart's numbers is stored beside the images: the
  weekly run re-renders and commits them only when the numbers change.
- **Robustness-checked.** A 20-split study re-runs the protocol end to end. Its results flow
  into the fact sheet, so the brief can only call a gain robust if it replicated.
- **AI layer tested offline.** The AI layer runs against a scripted fake client: a repair
  round, a refusal, a max-tokens stop, rejected SQL, the turn cap, and the rule that all
  tool results return in one user message.
- **Typed throughout.** `mypy --strict` passes on `src/`, the dashboard uses strict
  TypeScript, and ruff enforces linting and formatting.

## Development

```bash
uv sync                       # Python dependencies, including dev tools
uvx pre-commit install        # ruff, formatting and file hygiene on every commit
make check                    # ruff + mypy --strict + unit tests
make test-all                 # also the end-to-end run on the real dataset
uv run growthpilot robustness # re-run the protocol on 20 random splits (~4 min)
```

Dependabot keeps GitHub Actions, Python and dashboard dependencies current.

## Data

Kevin Hillstrom's [MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
(2008): 64,000 customers who bought in the last 12 months, randomised into a men's e-mail,
a women's e-mail or no e-mail, with visits, purchases and spend tracked for two weeks.
See [docs/methodology.md](docs/methodology.md) for design details and limitations.

## License

[MIT](LICENSE)
