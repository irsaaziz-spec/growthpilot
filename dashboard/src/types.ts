// Shapes of the pipeline's results document (dashboard/public/data/growthpilot.json).

export type ArmKey = "control" | "mens_email" | "womens_email";
export type Outcome = "visit" | "conversion" | "spend";

export interface Estimate {
  value: number;
  ci_low: number;
  ci_high: number;
}

export interface ReadoutRow {
  outcome: Outcome;
  arm: ArmKey;
  control_mean: number;
  treated_mean: number;
  effect: Estimate;
  relative_lift: number;
  p_value: number;
  p_value_holm: number;
}

export interface HeterogeneitySegment {
  segment: string;
  size: number;
  baseline: number;
  mens_email: Estimate;
  womens_email: Estimate;
}

export interface HeterogeneityDimension {
  dimension: string;
  label: string;
  segments: HeterogeneitySegment[];
  q_test_p: Record<"mens_email" | "womens_email", number>;
}

export interface LeaderboardRow {
  learner: string;
  description: string;
  val_qini_mean: number;
  test_qini_mean: number;
  test_qini: Record<string, number>;
  test_uplift_at_30: Record<string, number>;
  policy_auc_visits_per_1000: number;
  seconds: number;
  champion: boolean;
}

export interface Segment {
  code: string;
  rank: number;
  rule: string;
  size: number;
  share: number;
  baseline_visit_rate: number;
  uplift: Record<"mens_email" | "womens_email", Estimate>;
  recommended_arm: "mens_email" | "womens_email";
  recommended_label: string;
  priority: number;
  profile: Record<string, number>;
}

export interface CurvePoint {
  budget: number;
  arm_mix: Record<ArmKey, number>;
  visit: Estimate;
  conversion: Estimate;
  spend: Estimate;
}

export interface Curve {
  key: string;
  label: string;
  description: string;
  points: CurvePoint[];
}

export interface Comparison {
  a: string;
  b: string;
  budget: number | null;
  outcome: Outcome;
  a_value: number;
  b_value: number;
  difference: Estimate;
  relative: number;
  relative_ci: [number, number] | null;
  significant: boolean;
}

export interface EconomicsSummary {
  email_share: number;
  incremental_visits_per_1000: Estimate;
  incremental_revenue_per_1000: Estimate;
  profit_per_1000: Estimate;
}

export interface Policy {
  budgets: number[];
  best_single_campaign: ArmKey;
  curves: Curve[];
  blast: Record<string, Record<Outcome, Estimate>>;
  comparisons: Comparison[];
  champion_learner: string;
  economics: {
    gross_margin: number;
    revenue_per_visit: number;
    value_per_visit: number;
    cost_per_email: number;
    break_even_uplift: number;
    segments_contacted: string[];
    profit_optimal: EconomicsSummary;
    blast_best_campaign: EconomicsSummary;
    profit_gain_vs_blast_per_1000: Estimate;
  };
}

export interface BanditPolicy {
  key: string;
  name: string;
  checkpoints: number[];
  mean_reward: number[];
  band_low: number[];
  band_high: number[];
  final: number;
  final_low: number;
  final_high: number;
  accepted: number;
  arm_share: number[];
}

export interface KeyMetric {
  label: string;
  value: string;
  context: string;
}

export interface Recommendation {
  title: string;
  action: string;
  rationale: string;
  expected_impact: string;
  confidence: "high" | "medium" | "low";
}

export interface Campaign {
  segment_code: string;
  rule: string;
  campaign: "mens_email" | "womens_email";
  campaign_label: string;
  source: string;
  persona: string;
  strategy: string;
  variants: { subject: string; preheader: string; angle: string }[];
  body: string;
  cta: string;
  footer: string;
  lint_issues: string[];
}

export interface Results {
  meta: {
    project: string;
    version: string;
    run_id: string;
    generated_at: string;
    dataset: {
      name: string;
      customers: number;
      train: number;
      test: number;
      arms: string[];
      primary_outcome: Outcome;
    };
    fast_mode: boolean;
    bootstrap_samples: number;
    bandit_replays: number;
  };
  data_contract: {
    rows: number;
    arm_counts: Record<ArmKey, number>;
    srm_p_value: number;
    max_abs_smd: number;
    checks: Record<string, boolean>;
  };
  readout: ReadoutRow[];
  heterogeneity: HeterogeneityDimension[];
  leaderboard: LeaderboardRow[];
  segments: Segment[];
  uplift_drivers: Record<string, number>;
  policy: Policy;
  bandit: {
    reward: string;
    contact_cost_in_visits: number;
    stream_size: number;
    contexts: string[];
    policies: BanditPolicy[];
    regret_recovered_vs_ab_test: number;
  };
  drift: {
    metric: string;
    threshold: number;
    features: Record<string, number>;
    max_feature: string;
    max_psi: number;
    status: "stable" | "drift";
  };
  governance: {
    run_id: string;
    decided_at: string;
    promoted: boolean;
    reason: string;
    previous_champion: string | null;
  };
  ai: {
    mode: "claude" | "offline";
    model: string | null;
    effort: string | null;
    brief: {
      headline: string;
      summary: string;
      key_metrics: KeyMetric[];
      recommendations: Recommendation[];
      risks: string[];
      next_experiments: { hypothesis: string; design: string; success_metric: string }[];
    };
    grounding: { checked_numbers: number; ungrounded: string[]; repaired: boolean; passed: boolean };
    campaigns: Campaign[];
    notes: string[];
  };
  robustness: Robustness | null;
  timings_seconds: Record<string, number>;
}

export interface RobustnessRow {
  key: string;
  label: string;
  median: number;
  p10: number;
  p90: number;
  median_relative: number;
  splits_better: number;
  splits_significantly_better: number;
  splits_significantly_worse: number;
  published: number | null;
  values: number[];
}

export interface Robustness {
  n_splits: number;
  protocol: string;
  champion_counts: Record<string, number>;
  rows: RobustnessRow[];
}
