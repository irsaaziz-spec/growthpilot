# Robustness: GrowthPilot across random splits

The published results come from one train/test split (seed 42). This study repeats the whole protocol on **20 fresh random splits**. For each seed: stratified 70/30 train/test split; champion learner chosen by validation Qini on a 25% hold-out of train; honest policy tree on train; doubly-robust evaluation on test; normal 95% CIs on paired differences.

Gains are extra visits per 1,000 held-out customers (GrowthPilot segments minus the baseline). The range is the 10th to 90th percentile across splits.

| Comparison | Median gain [p10, p90] | Median relative | Above 0 | Significantly better | Significantly worse | Published split |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% send vs random targeting | +6.5 [+1.3, +8.9] | +100% | 18/20 | 11/20 | 0/20 | +7.2 |
| 25% send vs random targeting | +6.2 [-0.6, +9.4] | +34% | 17/20 | 4/20 | 1/20 | +4.3 |
| 50% send vs random targeting | +3.4 [-3.7, +7.4] | +10% | 16/20 | 1/20 | 1/20 | +9.8 |
| All budgets vs random targeting | +3.1 [-0.6, +5.8] | +9% | 17/20 | 2/20 | 1/20 | +4.9 |
| 10% send vs a response model | +2.3 [-2.6, +4.0] | +23% | 17/20 | 2/20 | 0/20 | +6.2 |
| 25% send vs a response model | -0.2 [-4.7, +4.3] | -1% | 9/20 | 1/20 | 0/20 | +2.1 |
| 50% send vs a response model | +0.3 [-5.6, +4.7] | +1% | 11/20 | 0/20 | 1/20 | +13.5 |
| All budgets vs a response model | +1.3 [-1.7, +3.2] | +3% | 15/20 | 2/20 | 1/20 | +6.3 |
| 10% send vs per-customer uplift ranking | +2.0 [-0.1, +3.2] | +20% | 18/20 | 2/20 | 0/20 | +5.7 |
| 25% send vs per-customer uplift ranking | +0.2 [-1.0, +2.2] | +1% | 11/20 | 0/20 | 0/20 | +2.5 |
| 50% send vs per-customer uplift ranking | -0.6 [-5.1, +2.1] | -1% | 8/20 | 0/20 | 2/20 | +6.4 |
| All budgets vs per-customer uplift ranking | +0.1 [-1.8, +1.8] | +0% | 10/20 | 0/20 | 1/20 | +2.4 |
| E-mail everyone vs the best single campaign to everyone | +0.7 [-3.0, +4.0] | +1% | 12/20 | 0/20 | 0/20 | +5.9 |

Champion learner chosen on validation data: S-Learner 6×, X-Learner 14×. Top segment driver: womens 20×.

![Robustness across splits](../docs/images/robustness.png)
