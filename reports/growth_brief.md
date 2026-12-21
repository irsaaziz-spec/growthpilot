# GrowthPilot growth brief

**Run** `20261221-153138` · **generated** 2026-12-21T15:32:39+00:00 · **written by** deterministic offline writer (no API key configured)
**Numeric grounding:** ✅ all 80 numbers trace to the run's fact sheet

> **Target the top 10% by causal segment: 152 visits per 1,000 e-mails vs 80 for random sends, and the gain held in 18 of 20 random splits.**

The randomised test on 64,000 customers is clean (SRM p = 0.9) and both campaigns work: the men's e-mail adds 7.66pp visits and 0.68pp conversions, the women's e-mail adds 4.52pp visits. The women's e-mail only works for some customers: 7.4pp visit lift for women's-line buyers but 1.11pp for men's-only buyers. Re-running the whole protocol on 20 random splits confirms the small-budget targeting gain (median +6.5 visits per 1,000 customers) but not the gain from personalising a send to everyone (median +0.7, significant in 0 of 20 splits). Always-on Thompson sampling recovered 91% of the opportunity cost of a classic A/B/n test on the same log.

## Key metrics

| Metric | Value | Context |
| --- | --- | --- |
| Men's e-mail: visit lift | +7.66pp (+72.1%) | 95% CI 7.0pp to 8.32pp; significant after Holm correction. |
| Women's e-mail: visit lift | +4.52pp (+42.6%) | 95% CI 3.89pp to 5.16pp; effect concentrated in women's buyers. |
| Targeting efficiency at a 10% budget | 152 visits per 1,000 e-mails | vs 80 for random targeting (gain 89.0%, significant). |
| Robustness of the 10% targeting gain | 18 of 20 random splits | Median gain +6.5 visits per 1,000 customers (+100%) over random targeting, with selection and evaluation re-run on every split. |
| Men's e-mail: revenue per customer | +$0.77 (+117.9%) | 95% CI 0.49 to 1.05 USD over the two-week window. |
| Experimentation cost recovered by the bandit | 91% | Replay on the real experiment log, versus a uniform A/B/n split. |

## Recommendations

### 1. If capacity is capped, spend it on the top segments first

- **Action:** For a 10% send, contact segments in rank order starting with Segment A (buys both lines, 12-month spend >$200).
- **Evidence:** Segment A shows the largest honest lift (12.7pp); the small-budget gain over random targeting held in 18 of 20 random splits.
- **Expected impact:** 15.2 incremental visits per 1,000 customers vs 8.0 random and 8.9 with a response model (across splits the median edge over a response model is +2.3).
- **Confidence:** high

### 2. Make testing always-on

- **Action:** Ship every campaign with three subject-line variants and let Thompson sampling allocate traffic instead of a fixed A/B split.
- **Evidence:** On the replayed log it recovered 91% of the visits a uniform test leaves on the table.
- **Expected impact:** Fewer wasted sends while tests run; winners found automatically.
- **Confidence:** medium

### 3. Route each segment to the campaign that moves it, but test it first

- **Action:** Send the women's e-mail to Segment D and the men's e-mail to every other segment worth e-mailing, inside a randomised holdout.
- **Evidence:** Segment-level uplift estimates are cross-fitted and honest; the women's e-mail barely moves men's-only buyers.
- **Expected impact:** 5.9 extra visits per 1,000 customers vs the best single campaign on this split (95% CI 0.7 to 10.8), but across 20 random splits the median is +0.7: unproven.
- **Confidence:** low

## Risks and caveats

- This run's gain from personalising a send to everyone (+5.9 visits per 1,000, worth $14 profit) did not replicate: across 20 random splits the median is +0.7 and it was significant in 0 of 20.
- Revenue and conversion gains from personalisation are smaller and noisier than visit gains; treat them as directional until a dedicated holdout confirms them.
- The experiment is a single two-week send; effects can decay with novelty and seasonality, so re-validate before scaling.
- Feature drift is stable (max PSI 0.001); retrain if new customers look different.

## Next experiments

| Hypothesis | Design | Success metric |
| --- | --- | --- |
| Segment routing beats the best single campaign on revenue, not just visits. | Randomise customers 50/50 between GrowthPilot routing and the best single campaign; run two sends; analyse with CUPED on 12-month spend. | Incremental revenue per 1,000 customers (primary), visits (secondary). |
| Low-lift segments can be e-mailed less often without losing visits. | In segments near the 4.1pp break-even, randomise weekly vs fortnightly sends for four weeks. | Net visits per 1,000 e-mails, unsubscribe rate as guardrail. |

## Segment playbook

Honest segment effects: the policy tree draws the borders on training customers and each segment's lift is re-estimated from cross-fitted doubly-robust scores. Break-even lift: **4.1 pp** (e-mail cost $0.10 ÷ value of a visit $2.43).

| Segment | Who | Share | Send | Visit lift [95% CI] | Visits without e-mail |
| --- | --- | ---: | --- | ---: | ---: |
| Segment A | buys both lines, 12-month spend >$200 | 10.1% | Men's e-mail | +12.7 pp [+9.6, +15.8] | 19.2% |
| Segment B | no women's purchases, 12-month spend >$244, last purchase ≤4 months ago | 7.2% | Men's e-mail | +9.9 pp [+6.7, +13.0] | 12.3% |
| Segment C | buys women's, 12-month spend ≤$200, last purchase ≤4 months ago | 10.4% | Men's e-mail | +8.4 pp [+5.9, +10.8] | 10.4% |
| Segment D | buys women's, 12-month spend ≤$200, last purchase ≥5 months ago | 18.6% | Women's e-mail | +8.1 pp [+6.4, +9.7] | 7.3% |
| Segment E | no women's purchases, 12-month spend ≤$244, last purchase ≤4 months ago | 11.6% | Men's e-mail | +7.2 pp [+4.8, +9.6] | 11.6% |
| Segment F | buys women's, no men's purchases, 12-month spend >$200 | 15.7% | Men's e-mail | +7.1 pp [+5.1, +9.1] | 11.6% |
| Segment G | no women's purchases, 12-month spend >$244, last purchase ≥5 months ago | 5.9% | Men's e-mail | +6.4 pp [+3.3, +9.6] | 10.3% |
| Segment H | no women's purchases, 12-month spend ≤$244, last purchase ≥5 months ago | 20.5% | Men's e-mail | +5.6 pp [+4.0, +7.1] | 7.9% |

## Campaign copy

### Segment A: High-value steady cross-category shoppers → Men's e-mail

*Outfit pairing across both lines, led by the men's edit.* (source: offline-template; brand and compliance lint: ✅ passed)

| Angle | Subject line | Preheader |
| --- | --- | --- |
| benefit | New men's pieces that pair with what you own | Easy combinations from this season's arrivals. |
| curiosity | Something new just landed in men's | Take a first look before everyone else does. |
| relevance | Picked for you: this season in men's | A short edit based on the styles you shop most. |

> Your favourite styles have some new company. Our men's collection has just been refreshed with new fits, fabrics and colours for the season ahead. Many of the new pieces are designed to work across both lines, so building a complete look is simple. Everything in this edit was chosen to be easy to wear and easy to style, from weekday staples to weekend layers. Take a few minutes to browse the arrivals and save the pieces you love. We think you will find something that feels made for you.
>
> **[Shop new men's]**

### Segment B: High-value recent men's-line shoppers → Men's e-mail

*Curated men's arrivals for an engaged customer.* (source: offline-template; brand and compliance lint: ✅ passed)

| Angle | Subject line | Preheader |
| --- | --- | --- |
| benefit | The new men's edit is here | Considered pieces in the fits you come back for. |
| curiosity | Something new just landed in men's | Take a first look before everyone else does. |
| relevance | Picked for you: this season in men's | A short edit based on the styles you shop most. |

> Thanks for shopping with us recently. Our men's collection has just been refreshed with new fits, fabrics and colours for the season ahead. Everything in this edit was chosen to be easy to wear and easy to style, from weekday staples to weekend layers. Take a few minutes to browse the arrivals and save the pieces you love. We think you will find something that feels made for you.
>
> **[Shop new men's]**

### Segment C: Recent women's-line shoppers → Men's e-mail

*Gifting: they shop the other line, so lead with men's pieces to give.* (source: offline-template; brand and compliance lint: ✅ passed)

| Angle | Subject line | Preheader |
| --- | --- | --- |
| benefit | Gift ideas from the new men's edit | Thoughtful picks for someone on your list. |
| curiosity | Shopping for someone else? Start here | A short men's edit that makes choosing easy. |
| relevance | New in men's, picked to give | Easy-to-love pieces for the people you shop for. |

> Thanks for shopping with us recently. This time we put together something a little different: a short edit of new men's arrivals that make easy, thoughtful gifts. Every piece was chosen to be simple to choose and easy to love, from soft knits to everyday layers that work with almost any wardrobe. Browse the edit, save a few favourites, and find something for the people on your list. We think it will make choosing the right piece feel easy.
>
> **[Shop men's gifts]**

### Segment D: Lapsing women's-line shoppers → Women's e-mail

*What's new in women's since their last visit.* (source: offline-template; brand and compliance lint: ✅ passed)

| Angle | Subject line | Preheader |
| --- | --- | --- |
| benefit | A lot has changed in women's since you last looked | Fresh fits and fabrics, picked for the season. |
| curiosity | Something new just landed in women's | Take a first look before everyone else does. |
| relevance | Picked for you: this season in women's | A short edit based on the styles you shop most. |

> It's been a little while, so we wanted to show you what's new. Our women's collection has just been refreshed with new fits, fabrics and colours for the season ahead. Everything in this edit was chosen to be easy to wear and easy to style, from weekday staples to weekend layers. Take a few minutes to browse the arrivals and save the pieces you love. We think you will find something that feels made for you.
>
> **[Shop new women's]**

### Segment E: Recent men's-line shoppers → Men's e-mail

*Curated men's arrivals for an engaged customer.* (source: offline-template; brand and compliance lint: ✅ passed)

| Angle | Subject line | Preheader |
| --- | --- | --- |
| benefit | The new men's edit is here | Considered pieces in the fits you come back for. |
| curiosity | Something new just landed in men's | Take a first look before everyone else does. |
| relevance | Picked for you: this season in men's | A short edit based on the styles you shop most. |

> Thanks for shopping with us recently. Our men's collection has just been refreshed with new fits, fabrics and colours for the season ahead. Everything in this edit was chosen to be easy to wear and easy to style, from weekday staples to weekend layers. Take a few minutes to browse the arrivals and save the pieces you love. We think you will find something that feels made for you.
>
> **[Shop new men's]**

### Segment F: High-value steady women's-line shoppers → Men's e-mail

*Gifting: they shop the other line, so lead with men's pieces to give.* (source: offline-template; brand and compliance lint: ✅ passed)

| Angle | Subject line | Preheader |
| --- | --- | --- |
| benefit | Gift ideas from the new men's edit | Thoughtful picks for someone on your list. |
| curiosity | Shopping for someone else? Start here | A short men's edit that makes choosing easy. |
| relevance | New in men's, picked to give | Easy-to-love pieces for the people you shop for. |

> Your favourite styles have some new company. This time we put together something a little different: a short edit of new men's arrivals that make easy, thoughtful gifts. Every piece was chosen to be simple to choose and easy to love, from soft knits to everyday layers that work with almost any wardrobe. Browse the edit, save a few favourites, and find something for the people on your list. We think it will make choosing the right piece feel easy.
>
> **[Shop men's gifts]**

### Segment G: High-value lapsing men's-line shoppers → Men's e-mail

*What's new in men's since their last visit.* (source: offline-template; brand and compliance lint: ✅ passed)

| Angle | Subject line | Preheader |
| --- | --- | --- |
| benefit | A lot has changed in men's since you last looked | Fresh fits and fabrics, picked for the season. |
| curiosity | Something new just landed in men's | Take a first look before everyone else does. |
| relevance | Picked for you: this season in men's | A short edit based on the styles you shop most. |

> It's been a little while, so we wanted to show you what's new. Our men's collection has just been refreshed with new fits, fabrics and colours for the season ahead. Everything in this edit was chosen to be easy to wear and easy to style, from weekday staples to weekend layers. Take a few minutes to browse the arrivals and save the pieces you love. We think you will find something that feels made for you.
>
> **[Shop new men's]**

### Segment H: Lapsing men's-line shoppers → Men's e-mail

*What's new in men's since their last visit.* (source: offline-template; brand and compliance lint: ✅ passed)

| Angle | Subject line | Preheader |
| --- | --- | --- |
| benefit | A lot has changed in men's since you last looked | Fresh fits and fabrics, picked for the season. |
| curiosity | Something new just landed in men's | Take a first look before everyone else does. |
| relevance | Picked for you: this season in men's | A short edit based on the styles you shop most. |

> It's been a little while, so we wanted to show you what's new. Our men's collection has just been refreshed with new fits, fabrics and colours for the season ahead. Everything in this edit was chosen to be easy to wear and easy to style, from weekday staples to weekend layers. Take a few minutes to browse the arrivals and save the pieces you love. We think you will find something that feels made for you.
>
> **[Shop new men's]**

## Appendix: the evidence behind this brief

### Experiment readout

| Outcome | Campaign | No e-mail | E-mailed | Lift [95% CI] | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| Site visit | Men's e-mail | 10.62% | 18.28% | +7.66 pp [+7.00, +8.32] | 1.6e-112 |
| Site visit | Women's e-mail | 10.62% | 15.14% | +4.52 pp [+3.89, +5.16] | 9.7e-44 |
| Purchase | Men's e-mail | 0.57% | 1.25% | +0.68 pp [+0.50, +0.86] | 5.9e-13 |
| Purchase | Women's e-mail | 0.57% | 0.88% | +0.31 pp [+0.15, +0.47] | 0.00031 |
| Spend | Men's e-mail | $0.65 | $1.42 | +0.770 [+0.485, +1.055] USD | 3.5e-07 |
| Spend | Women's e-mail | $0.65 | $1.08 | +0.424 [+0.169, +0.680] USD | 0.0011 |

### Incremental visits per 1,000 held-out customers, by contact budget

| Budget | GrowthPilot segments | Per-customer uplift | Response model | Random | GrowthPilot vs random [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | 15.2 | 9.5 | 8.9 | 8.0 | +89% [+24%, +158%] |
| 25% | 21.6 | 19.1 | 19.6 | 17.3 | +25% [-19%, +69%] |
| 50% | 47.5 | 41.1 | 33.9 | 37.6 | +26% [+2%, +50%] |
| 100% | 82.4 | 81.0 | 74.2 | 76.5 | n/a |

### Always-on learning (replay on the experiment log)

| Policy | Net visits per 1,000 decisions | 5th–95th percentile |
| --- | ---: | ---: |
| Uniform random (A/B/n) | 120.5 | 119.1 – 123.9 |
| Thompson sampling | 140.8 | 139.8 – 141.6 |
| Contextual Thompson sampling | 139.5 | 137.0 – 142.0 |
| Hindsight: Men's e-mail to all | 142.9 | 142.9 – 142.9 |
| Hindsight: best campaign per profile | 144.3 | 144.3 – 144.3 |

### Robustness across 20 random splits

The whole protocol re-run on fresh random train/test splits ([full report](robustness.md)). Gains are extra visits per 1,000 customers.

| Comparison | Median gain [p10, p90] | Better in | Significant in | This run |
| --- | ---: | ---: | ---: | ---: |
| 10% send vs random targeting | +6.5 [+1.3, +8.9] | 18/20 | 11/20 | +7.2 |
| 25% send vs random targeting | +6.2 [-0.6, +9.4] | 17/20 | 4/20 | +4.3 |
| 50% send vs random targeting | +3.4 [-3.7, +7.4] | 16/20 | 1/20 | +9.8 |
| All budgets vs random targeting | +3.1 [-0.6, +5.8] | 17/20 | 2/20 | +4.9 |
| 10% send vs a response model | +2.3 [-2.6, +4.0] | 17/20 | 2/20 | +6.2 |
| 25% send vs a response model | -0.2 [-4.7, +4.3] | 9/20 | 1/20 | +2.1 |
| 50% send vs a response model | +0.3 [-5.6, +4.7] | 11/20 | 0/20 | +13.5 |
| All budgets vs a response model | +1.3 [-1.7, +3.2] | 15/20 | 2/20 | +6.3 |
| 10% send vs per-customer uplift ranking | +2.0 [-0.1, +3.2] | 18/20 | 2/20 | +5.7 |
| 25% send vs per-customer uplift ranking | +0.2 [-1.0, +2.2] | 11/20 | 0/20 | +2.5 |
| 50% send vs per-customer uplift ranking | -0.6 [-5.1, +2.1] | 8/20 | 0/20 | +6.4 |
| All budgets vs per-customer uplift ranking | +0.1 [-1.8, +1.8] | 10/20 | 0/20 | +2.4 |
| E-mail everyone vs the best single campaign to everyone | +0.7 [-3.0, +4.0] | 12/20 | 0/20 | +5.9 |

### Uplift model leaderboard

| Learner | Validation Qini | Test Qini | Policy AUC (visits / 1,000) | Champion |
| --- | ---: | ---: | ---: | --- |
| S-Learner | 0.0237 | 0.0457 | 40.9 |  |
| T-Learner | 0.0069 | 0.0359 | 38.4 |  |
| X-Learner | 0.0460 | 0.0410 | 41.6 | ✓ |
| DR-Learner | 0.0326 | 0.0398 | 42.3 |  |

---

*Generated by GrowthPilot 1.0.0 from `artifacts/runs/20261221-153138/results.json`. Data: MineThatData E-Mail Analytics Challenge (Hillstrom, 2008).*
