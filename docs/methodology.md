# Methodology

This document describes what GrowthPilot estimates, how it estimates it, and where the
estimates can mislead. Numbers quoted here come from the run committed in this repository
(`reports/growth_brief.md`). Each scheduled run regenerates them.

## 1. Data and design

The [MineThatData E-Mail Analytics Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
(Hillstrom, 2008) contains 64,000 customers who bought in the previous 12 months. Each was
randomly assigned with probability 1/3 to receive a **men's merchandise e-mail**, a
**women's merchandise e-mail**, or **no e-mail**. Three outcomes are tracked for two weeks:
a site **visit**, a **conversion** (purchase) and **spend** in USD.

Pre-treatment attributes: months since last purchase (`recency`, 1–12), 12-month spend
(`history`), whether the customer bought men's or women's merchandise, whether they are
new, area type (urban, suburban, rural) and purchase channel (phone, web, multichannel).

The primary outcome is **visit**. It is the most frequent outcome, so it has the most
statistical power. Conversion and spend are reported alongside it.

Splits are stratified by treatment × visit:

| Split | Share | Customers | Used for |
|---|---|---|---|
| fit | 52.5% | 33,600 | training candidate models during selection |
| validation | 17.5% | 11,200 | choosing the champion learner |
| train (fit + validation) | 70% | 44,800 | refitting the champion, the policy tree, outcome models |
| test | 30% | 19,200 | every reported policy result, used once |

## 2. Data contract

The pipeline refuses to run if any of these checks fails:

- the file's SHA-256 checksum matches the published dataset;
- the schema matches, with no nulls and every value inside its domain;
- conversion implies a visit, and spend > 0 exactly when there is a conversion;
- no **sample-ratio mismatch**: a χ² test of the arm counts against 1/3 each
  (p = 0.90 here; the run fails if p < 0.001);
- **covariate balance**: every pre-treatment covariate has |standardised mean difference|
  below 0.1 between each e-mail arm and control (max 0.009 here).

## 3. Experiment readout and heterogeneity

For each outcome and campaign, the effect is a difference in means with a Welch standard
error. Holm–Bonferroni correction is applied across all six tests. All six lifts are
significant.

The heterogeneity scan repeats the readout within segments (purchase profile, recency,
12-month spend, channel, new customer, area type) and applies **Cochran's Q** test of
equal effects. Both campaigns' effects differ by purchase profile (p < 0.001). The
women's e-mail barely moves men's-only buyers (+1.1 pp, 95% CI +0.2 to +2.0) but lifts
women's-line buyers by +7.4 pp.

## 4. Uplift models

For campaign *k* and customer features *x*, the target is the **conditional average
treatment effect** τ_k(x) = E[Y(k) − Y(0) | X = x]. Four multi-treatment meta-learners
are built on LightGBM (Künzel et al., 2019; Kennedy, 2023):

| Learner | Idea |
|---|---|
| S-Learner | one outcome model with the campaign as a feature |
| T-Learner | one outcome model per arm; τ_k = μ_k − μ_0 |
| X-Learner | imputed individual effects from the other arm's model, regressed on x and blended by propensity |
| DR-Learner | cross-fitted doubly-robust pseudo-outcomes, regressed on x |

Outcome models use moderately regularised boosting (300 trees, 15 leaves). The final
effect regressions use very coarse trees (3 leaves, at least 3,000 samples per leaf). The
effect signal in this dataset is real but low-dimensional and noisy, and coarse trees
generalised best on the validation split.

**Model selection.** Each learner is fitted on *fit* and scored on *validation* by the
normalised Qini coefficient, averaged over both campaigns. The champion (the highest
validation Qini, X-Learner here) is refitted on all of *train*. The test split is used
only to report the leaderboard and evaluate policies.

**Metrics.** The Qini coefficient and uplift@k are implemented to match scikit-uplift
0.5.1 exactly, ties included. A regression test checks this against reference values
computed with scikit-uplift.

## 5. Honest causal segmentation (policy tree)

Per-customer uplift estimates are noisy, and a CRM team needs rules it can read. The
pipeline therefore:

1. **Distils** the champion's effect estimates (both campaigns) into a depth-3 regression
   tree on the training customers. Each leaf holds at least 3% of customers.
2. **Re-estimates each leaf honestly.** Cross-fitted doubly-robust scores are computed for
   every training customer and arm:
   Γ_a = μ̂_a(x) + 1[T = a] · (Y − μ̂_a(x)) / e_a,
   where μ̂ comes from 5-fold cross-fitted T-learners (no customer scores itself) and e_a
   is the known assignment probability. The mean of Γ_k − Γ_0 within a leaf is an unbiased
   estimate of that leaf's effect, with a normal 95% CI. The model that drew the leaf
   borders is never used to estimate the leaf's effect.
3. **Ranks segments** by the larger of their two campaign effects and recommends that
   campaign. Under a budget, segments are contacted in rank order. Inside a segment, the
   individual estimate only breaks ties.

## 6. Policy evaluation (off-policy, doubly robust)

A *strategy* assigns every test customer a priority and a campaign. At budget *b*, the top
*b* share by priority gets their campaign and everyone else gets nothing. Four strategies
are compared:

- **GrowthPilot segments**: the honest policy tree above.
- **Per-customer uplift ranking**: the champion's individual τ̂ estimates.
- **Response model**: rank by predicted visit probability if e-mailed. This is classic
  propensity targeting, and it ignores what would have happened anyway.
- **Random targeting**: random customers receive the best average campaign.

The value of each strategy on the test customers is estimated with the **doubly-robust**
estimator

V̂(π) = mean[ μ̂_π(x)(x) + 1[T = π(x)] · (Y − μ̂_T(x)) / e_T ],

where the outcome models μ̂ are trained on the training split only. Because the
propensities are known by design, V̂ is unbiased whatever the quality of μ̂ (a test
checks this with a deliberately wrong outcome model). Better outcome models only tighten
the intervals. Reported values are incremental: V̂(π) − V̂(e-mail nobody).

- Each curve point has a normal 95% CI from the per-customer DR terms.
- Comparisons between strategies use a **paired percentile bootstrap** (2,000 draws) of
  the per-customer difference, at budgets of 10%, 25% and 50%, and over the area under
  the whole budget curve (21 budgets from 0% to 100%).

## 7. Unit economics

- Revenue per visit = total spend ÷ total visits on training customers ($6.94).
- Value of a visit = gross margin (35%) × revenue per visit = $2.43.
- Break-even visit lift = cost per e-mail ($0.10) ÷ value of a visit = **4.1 pp**.

The **profit-optimal plan** e-mails a segment only if its honest lift is above break-even.
Here all eight segments clear the bar, so the plan e-mails everyone with their segment's
best campaign. Profit per 1,000 customers is $100 (95% CI $71 to $129), against $86 for
sending the best single campaign to everyone. The paired difference is +$14 (95% CI +$1
to +$27). Costs and margin are configuration, and the dashboard lets readers change them.

## 8. Always-on learning (bandit replay)

A fixed A/B/n test keeps sending losing variants until it ends. GrowthPilot uses
**Beta-Bernoulli Thompson sampling**. Each decision samples a visit rate for every arm
from its posterior, subtracts the e-mail's cost expressed in visits (0.04), and sends the
best arm.

The bandit is evaluated **offline without a simulator** by the replay method (Li et al.,
2011). The logged arms were assigned uniformly at random, so walking through the log and
keeping only the events where the bandit's choice matches the logged arm gives an
unbiased estimate of the bandit's online reward. The pipeline repeats this over 20 random
orderings of the 64,000 events. Because the log is uniform, every policy matches about a
third of the events (about 21,300 per ordering).

| Policy | Net visits per 1,000 decisions |
|---|---|
| Uniform A/B/n test | 120.5 |
| Thompson sampling | 140.8 |
| Thompson sampling per purchase profile | 139.5 |
| Best single campaign, chosen in hindsight | 142.9 |
| Best campaign per profile, chosen in hindsight | 144.3 |

Thompson sampling recovers (140.8 − 120.5) / (142.9 − 120.5) = **91%** of the
opportunity cost of the uniform test. The contextual variant learns too slowly to beat it
on a log this size.

## 9. Robustness across random splits

Every number above comes from one split, and a single split can be lucky.
`growthpilot robustness` therefore repeats the full protocol on 20 fresh random 70/30
splits (seeds 1001–1020): champion selection on that split's validation data, a new
honest policy tree, new evaluation models, and doubly-robust evaluation on that split's
held-out customers. Comparisons use normal 95% CIs on paired per-customer differences.
Seed 42 reproduces the published numbers exactly, which checks the harness.

| Comparison (extra visits per 1,000 customers) | Median [p10, p90] | Better in | Significant in | Published split |
|---|---|---|---|---|
| 10% send vs random targeting | +6.5 [+1.3, +8.9] | 18/20 | 11/20 | +7.2 |
| 25% send vs random targeting | +6.2 [−0.6, +9.4] | 17/20 | 4/20 | +4.3 |
| 50% send vs random targeting | +3.4 [−3.7, +7.4] | 16/20 | 1/20 | +9.8 |
| 10% send vs a response model | +2.3 [−2.6, +4.0] | 17/20 | 2/20 | +6.2 |
| 50% send vs a response model | +0.3 [−5.6, +4.7] | 11/20 | 0/20 | +13.5 |
| 10% send vs per-customer uplift ranking | +2.0 [−0.1, +3.2] | 18/20 | 2/20 | +5.7 |
| E-mail everyone vs the best single campaign | +0.7 [−3.0, +4.0] | 12/20 | 0/20 | +5.9 |

The small-budget gain over random targeting replicates. The published split's large gains
over the response model at 50% and from personalising a send to everyone do not: on those
comparisons the published split sits near the top of the distribution. The study's
summary is attached to every run, and the brief's wording and confidence follow it.

## 10. Monitoring and governance

- **Drift**: the Population Stability Index for every feature, comparing the scored batch
  with training (max 0.001 here; status flips to "drift" above 0.2).
- **Promotion gate**: a retrained challenger replaces the serving champion only if its
  test Qini is at least 98% of the champion's. Every decision is appended to
  `artifacts/registry.json`.
- **Bundles**: the learner, policy tree, feature list and metadata are versioned together
  (`joblib`). The API loads only bundles this project produced, because joblib uses pickle.

## 11. The AI layer

- **Fact sheet.** The pipeline converts results into a compact JSON of human-unit numbers
  (percentage points, USD, per-1,000 rates, pre-computed ratios), so the model never does
  arithmetic.
- **Grounding guardrail.** Every number in the generated brief is parsed and must match a
  fact-sheet value up to display rounding. Small structural numbers (0–12, 100, 1,000) are
  exempt. Ungrounded numbers trigger one repair round with the offending values listed. Any
  that remain are surfaced in the dashboard, not silently shipped.
- **Copy guardrails.** Exactly three subject lines with distinct angles (benefit,
  curiosity, relevance), length limits, a CTA of at most four words, no prices,
  percentages, urgency or discount language, and no ALL-CAPS words.
- **Analyst agent.** A manual Messages-API tool loop with two strict tools: read-only SQL
  over the run's tables, and the fact sheet. The full assistant content is appended
  unchanged each turn, all tool results return in one user message, and turns are capped.
  SQL goes through a parser allow-list (exactly one `SELECT`) and a locked DuckDB
  connection (external access disabled, configuration locked), with a row cap and a
  timeout.
- **Failure handling.** Refusals (`stop_reason == "refusal"`) and truncation raise typed
  errors, and server-side refusal fallbacks are enabled. If Claude is unavailable, the
  pipeline falls back to the deterministic offline writer and records why.

## 12. Limitations

- **One campaign, one period.** The experiment is a single two-week send. Effects can
  differ by season, by creative and with repeated sends (fatigue), so re-validate before
  scaling.
- **Visits are not revenue.** Personalisation significantly lifts visits, but its effects
  on conversions and spend are not significant on this sample.
- **The test split was seen during development.** The final protocol never uses the test
  split for selection. However, the design choices (coarse effect trees, honest segments,
  the 3% minimum leaf share) were made while exploring the full dataset. The 20-split study
  (section 9) shows how much this matters: the small-budget gain holds, while several
  published-split gains were at the lucky end of the distribution.
- **Unit economics are assumptions.** Margin and e-mail cost are configurable placeholders,
  not measurements. Revenue per visit is measured.
- **Replay is not production.** Replay assumes a stationary environment. In production,
  novelty effects and delayed outcomes complicate bandits.
- **Fairness.** The features contain no protected attributes, but purchase history can
  correlate with them. Review segment rules before using them for anything beyond
  marketing e-mail.

## References

- Hillstrom, K. (2008). *The MineThatData E-Mail Analytics and Data Mining Challenge.*
- Künzel, S., Sekhon, J., Bickel, P., & Yu, B. (2019). Metalearners for estimating
  heterogeneous treatment effects using machine learning. *PNAS*, 116(10).
- Kennedy, E. H. (2023). Towards optimal doubly robust estimation of heterogeneous causal
  effects. *Electronic Journal of Statistics*, 17(2).
- Athey, S., & Wager, S. (2021). Policy learning with observational data. *Econometrica*, 89(1).
- Dudík, M., Langford, J., & Li, L. (2011). Doubly robust policy evaluation and learning. *ICML*.
- Li, L., Chu, W., Langford, J., & Wang, X. (2011). Unbiased offline evaluation of
  contextual-bandit-based news article recommendation algorithms. *WSDM*.
- Radcliffe, N. (2007). Using control groups to target on predicted lift. *Direct
  Marketing Analytics Journal*.
