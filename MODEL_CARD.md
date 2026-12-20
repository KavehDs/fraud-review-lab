# Model card · Bounded monthly ranking

**Status** · Retrospective research candidate for a synthetic fraud benchmark. Keep the existing ranking as the comparison policy. The candidate has no approval, rejection or real-time decision function.

## Task and inputs

Rank a complete monthly batch of applications for human review. The input contains the original 30 BAF fields and a month index of 6 or later. Exclude the target. Preserve row order for deterministic tie handling. The output contains row position, month, priority and a review flag. Priority has no probability interpretation and is meaningful only within a batch. Features such as traffic percentiles depend on the complete month.

## Rule and training

- The original LightGBM ranker uses months 0–4. A refit and newer models use months 0–5. The historic configuration was tuned on month 5, so comparisons that use it for development have that prior knowledge.
- Each score becomes a within-month normal score using the inverse normal CDF of (average rank − 0.5) divided by batch size. XGBoost combines two such scores from seeds 13 and 73. The age-excluded branch removes the age column. The original and refitted LightGBM still use age.
- Let **A** be the original score, **R** the refit and **X** the age-excluded XGBoost score. The selected priority is `A + 0.15 × clip(0.25 × R + 0.75 × X − A, −0.35, 0.35)`. The maximum move in score units is 0.0525. Rank positions have no fixed bound.
- Within each month, select the largest floor(0.05 × n) scores. Equal scores retain input order. All applicants share one queue.
- Earlier ensemble components are also computed for diagnostic comparisons. ExtraTrees and the binned logistic model have no direct weight in the final rule.

## Selection and evidence

Forward validation compared 22 earlier rank combinations, followed by 72 bounded rules under five lag scenarios covering three months. Candidates had to reduce the age gap and replace at most 2.5% of the baseline queue in each scenario. The objective rewards mean recall change with equal weight per month and subtracts half the standard deviation of the five changes. The turnover limit is a development constraint. Future turnover is unconstrained.

The selected zero-based grid index was 42. Omitting months 3, 4 and 5 from selection yielded indices 42, 42 and 46. These sensitivity checks reuse predictions. The five scenarios overlap. The original project examined months 6 and 7 before this study. Model selection for this update used only the development months. There is no independent prospective evaluation.

| Outcome in months 6–7 | Original | Update |
|---|---:|---:|
| Flagged frauds / 2,878 | 1,524 | 1,530 |
| False positives / 202,133 | 8,726 | 8,720 |
| Precision at 10,250 slots | 14.87% | 14.93% |
| Under 50, frauds flagged / 1,889 | 860 | 872 |
| 50+, frauds flagged / 989 | 664 | 658 |
| Under 50, false positives / 169,343 | 5,357 | 5,423 |
| 50+, false positives / 32,790 | 3,369 | 3,297 |

The estimated change was +6 fraud flags (conditional 95% interval −4 to +16). The absolute false-positive gap fell by 0.26 percentage points (conditional reduction interval 0.18–0.34 points). A smaller gap coexisted with 66 extra false alerts among younger applicants and six fewer fraud flags among older applicants. The earlier ensemble had the smallest observed gap, 6.07 points, with 1,513 flags.

## Limits and monitoring

A single age split cannot establish fairness or compliance. Age proxies remain. Monitor age-specific recall, false-positive rates, batch size, queue churn, input shifts, missing codes and label delay. Verify availability of every feature at review time. Test on future months with complete labels and predeclared subgroup safeguards. Reassess workload, review quality and actual losses separately. Do not infer savings from the number of fraud labels flagged.

[Reproduction](docs/reproduction.md) · [Error analysis](docs/error-analysis.md) · [Evidence](reports/results.json)
