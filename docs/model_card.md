# Model card: GrowthPilot targeting policy

## Overview

| | |
|---|---|
| **Task** | Decide which marketing e-mail (men's, women's or none) each existing customer should receive, to maximise incremental site visits net of e-mail cost |
| **Model** | Champion uplift meta-learner (X-Learner in the committed run) on LightGBM, distilled into a depth-3 policy tree with honest doubly-robust segment estimates |
| **Output** | Segment, recommended action, the segment's visit lift with a 95% CI, per-customer uplift for each campaign, and a plain-language reason |
| **Serving** | `POST /v1/decide`, `POST /v1/decide/batch` (FastAPI); bundle at `artifacts/serving/model.joblib` |
| **Retraining** | Weekly GitHub Actions run, with a champion/challenger promotion gate on held-out Qini |

## Intended use

- Ranking and routing customers for a **marketing e-mail** in a retailer with a similar
  customer base and similar campaigns.
- Planning a contact budget with the budget curve and its confidence intervals.

**Out of scope:** credit, pricing, employment or any eligibility decision; customers who
have not bought in the last 12 months; campaigns unlike the two in the experiment.

## Training data

The Hillstrom (2008) randomised e-mail experiment: 64,000 customers, 1/3 per arm, with
two-week outcomes. 70% of customers are used for training (with a 25% validation hold-out
for model selection) and 30% (19,200) for evaluation.

Features: months since last purchase, 12-month spend, whether the customer bought men's
or women's merchandise, new-customer flag, area type and purchase channel. The features
include no protected attributes.

## Evaluation (held-out customers, doubly-robust, 95% CIs)

| Metric | Value |
|---|---|
| Validation Qini (champion, mean of campaigns) | 0.046 |
| Test Qini (champion) | 0.041 |
| Incremental visits per 1,000 customers at a 10% send | 15.2, vs 8.0 random and 8.9 response model |
| Gain vs random targeting at a 10% send | +89% (+24% to +158%) |
| Gain vs best single campaign when e-mailing everyone | +5.9 visits per 1,000 (+7.7%, +1% to +14%) |
| Profit gain vs best single campaign | +$14 per 1,000 customers (+$1 to +$27) |
| Not significant | gains in conversions and revenue |
| **Across 20 random splits** | 10% send beats random targeting in 18 of 20 (median +6.5 visits per 1,000, +100%); the gain from personalising a send to everyone did not replicate (median +0.7, significant in 0 of 20) |

## Ethical considerations and risks

- **Contact fatigue.** Optimising for visits can increase send volume. The break-even rule
  stops e-mailing segments whose lift does not pay for the e-mail, and the frequency
  experiment proposed in the brief tests fatigue directly.
- **Proxy discrimination.** Purchase history can correlate with protected
  characteristics. Segment rules are human-readable so they can be reviewed.
- **Generated copy.** Claude-written copy passes a compliance linter (no prices,
  statistics, urgency or discount language) and keeps a mandatory unsubscribe footer.
  A human should still approve campaigns before they are sent.

## Caveats

- The data cover a single two-week campaign from 2008. Re-estimate effects on your own
  randomised holdout before relying on them.
- Design choices were made with access to the full dataset during development. The
  repeated-split study ([methodology, section 9](methodology.md#9-robustness-across-random-splits))
  shows which results replicate.
- Margin and e-mail cost are configurable assumptions.
