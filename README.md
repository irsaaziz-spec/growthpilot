<div align="center">

# GrowthPilot

**Causal AI that decides who to e-mail, what to say, and keeps learning.**

[![CI](https://github.com/OWNER/growthpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/growthpilot/actions/workflows/ci.yml)
[![Growth autopilot](https://github.com/OWNER/growthpilot/actions/workflows/growth-autopilot.yml/badge.svg)](https://github.com/OWNER/growthpilot/actions/workflows/growth-autopilot.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)
![Typed: mypy strict](https://img.shields.io/badge/typed-mypy%20strict-2A6DB2)
![Claude API](https://img.shields.io/badge/LLM-Claude%20Opus%205.5-D97757)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[**Live dashboard**](https://OWNER.github.io/growthpilot/) · [Methodology](docs/methodology.md) · [Model card](docs/model_card.md) · [Latest growth brief](reports/growth_brief.md)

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

All results are measured on **19,200 held-out customers** the models never saw, using
doubly-robust off-policy estimates with paired bootstrap confidence intervals (2,000 draws).
Every run regenerates them (`artifacts/latest/results.json`, summarised in the
[growth brief](reports/growth_brief.md)).

| Question | Answer (95% CI) |
|---|---|
| E-mail only 10% of customers: how much better than random targeting? | **+89% more incremental visits**: 15.2 vs 8.0 per 1,000 customers (CI +24% to +158%) |
| ...than a classic response model (rank by likelihood to visit)? | **+70%**: 15.2 vs 8.9 (CI +24% to +113%) |
| ...than ranking customers one by one by their predicted uplift? | **+60%**: 15.2 vs 9.5 (CI +19% to +103%) |
| E-mail half the base: GrowthPilot vs a response model? | **+40%**: 47.5 vs 33.9 visits per 1,000 customers (CI +17% to +63%) |
| E-mail everyone: segment routing vs the best single campaign? | **+5.9 visits per 1,000 customers** (+7.7%, CI +1% to +14%) |
| ...in profit, at $0.10 per e-mail and a 35% margin? | **+$14 per 1,000 customers**: $100 vs $86 (CI +$1 to +$27) |
| Thompson sampling vs a uniform A/B/n test, net visits per 1,000 decisions | **140.8 vs 120.5**: recovers **91%** of the gap to the best campaign in hindsight (142.9) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/budget_curve-dark.png">
  <img alt="Incremental visits by contact budget for four targeting strategies" src="docs/images/budget_curve.png" width="100%">
</picture>

**What did not win**, reported with the same rigour:

- At a **25% budget** none of the differences are significant (vs random: +25%, CI −19% to +69%).
- Averaged over **all budgets**, GrowthPilot beats the response model (+17%, CI +4% to +30%),
  but its edge over random targeting is not significant (+13%, CI −2% to +26%).
- Personalisation lifts **visits** significantly, but its effect on **purchases** (+14%, CI −6% to +35%)
  and **revenue** (+3%, CI −23% to +26%) is not significant. The data cannot tell yet,
  and the brief says so.
- The contextual bandit (one sampler per purchase profile) did **not** beat the plain one
  (139.5 vs 140.8). Its extra parameters cost more exploration than the context saved.
- The champion learner (X-Learner, picked on validation Qini) is not the best on test
  Qini (S-Learner 0.046 vs 0.041). Selection never looks at the test set, so that gap stays visible.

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
- **Offline mode.** Without credentials, a deterministic writer produces the same schema
  and passes through the same guardrails. CI and the demo stay fully reproducible, and the
  committed brief and copy in this repository were produced this way.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (Python 3.11+) and Node 22 for the dashboard.

```bash
git clone https://github.com/OWNER/growthpilot.git && cd growthpilot
uv sync
uv run growthpilot run            # full pipeline, ~45 s; downloads the 443 KB dataset
```

```bash
uv run growthpilot serve          # decision API: http://127.0.0.1:8000/docs
```

```bash
cd dashboard && npm ci && npm run dev
```

To have Claude write the brief and copy, and to use the analyst agent, sign in with the
Anthropic CLI (`ant auth login`) or set `ANTHROPIC_API_KEY`, then:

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
| [`ci.yml`](.github/workflows/ci.yml) | push, pull request | ruff, mypy (strict), 78 tests including an end-to-end run on the real data, dashboard build |
| [`growth-autopilot.yml`](.github/workflows/growth-autopilot.yml) | every Monday, or manually | retrains, re-evaluates, applies the promotion gate, regenerates brief, copy and charts, commits them, redeploys the dashboard |
| [`pages.yml`](.github/workflows/pages.yml) | push to `dashboard/` | builds and deploys the dashboard to GitHub Pages |

To use Claude in the weekly run, add an `ANTHROPIC_API_KEY` repository secret. To publish
the dashboard, set **Settings → Pages → Source** to **GitHub Actions**.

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
  cli.py        growthpilot run | ask | brief | serve | download
dashboard/      React 19 + TypeScript + Tailwind 4 + Recharts (static, GitHub Pages)
tests/          78 tests: metrics vs scikit-uplift, learner recovery, unbiasedness, API, agent loop, end to end
```

## Engineering notes

- **Verified metrics.** Qini and uplift@k match scikit-uplift 0.5.1 exactly, including on
  tied scores (`tests/fixtures/sklift_reference_cases.json`).
- **Tested statistics.** IPW and DR estimators are tested for unbiasedness with a
  deliberately wrong outcome model. Each learner must recover known heterogeneous effects
  on synthetic data.
- **Reproducible.** The dataset is checksummed, all seeds are fixed, and models are chosen
  on a validation split. The test split is used once, for the final report.
- **AI layer tested offline.** The AI layer runs against a scripted fake client: a repair
  round, a refusal, a max-tokens stop, rejected SQL, the turn cap, and the rule that all
  tool results return in one user message.
- **Typed throughout.** `mypy --strict` passes on `src/`, the dashboard uses strict
  TypeScript, and ruff enforces linting and formatting.

## Data

Kevin Hillstrom's [MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
(2008): 64,000 customers who bought in the last 12 months, randomised into a men's e-mail,
a women's e-mail or no e-mail, with visits, purchases and spend tracked for two weeks.
See [docs/methodology.md](docs/methodology.md) for design details and limitations.

## License

[MIT](LICENSE)
