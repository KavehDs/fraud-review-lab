# Numerical audit

## Follow the denominator

- **Dataset.** BAF Base contains 1,000,000 synthetic applications and 11,029 fraud labels. The evaluation subset contains 205,011 applications, of which 2,878 are labeled fraudulent. Rates in the main comparison use the evaluation population.
- **Capacity.** Apply integer flooring to each month separately. Month 6 contributes 5,408 of 108,168. Month 7 contributes 4,842 of 96,843. The combined share is approximately 5%. An FPR constraint would use a different denominator.
- **Confusion matrix.** The updated queue contains 1,530 frauds and 8,720 legitimate applications. Outside the queue are 1,348 frauds and 193,413 legitimate applications. All four cells sum to 205,011.
- **Recall.** 1,530 / 2,878 gives 53.16%. The original value is 1,524 / 2,878 or 52.95%. The absolute difference is 0.21 percentage points. Neither value measures how often an investigator confirms or prevents fraud.
- **Precision.** 1,530 / 10,250 gives 14.93%. A majority of reviews remain false alerts.
- **Age disparity.** The updated FPR gap is the absolute value of 3,297 / 32,790 minus 5,423 / 169,343, or 6.85 percentage points. The change from 7.11 is a reduction of 0.26 points. Rounding occurs after subtraction. Group labels refer to age below 50 and age at least 50.
- **Paired comparison.** 228 reviews changed hands. Fifteen new frauds entered, nine previously detected frauds left. The update gained one in month 6 and five in month 7. It gained 12 in the younger group and lost six in the older group. The gains across months and ages describe the same cases and must never be added together.

## What remains uncertain

The paired bootstrap resamples discordant and concordant fraud outcomes with fixed queue assignments. It separately resamples legitimate cases by age group to obtain a gap interval. With seed 42 and 10,000 draws, the central 95% interval for additional flags was −4 to +16. These intervals omit model refitting, queue recomputation, unknown label delays, search over alternatives and temporal dependence. The sample covers only two evaluation months. A previous exploratory search saw those same months. The six additional flags are an observed difference, not evidence of a guaranteed gain.

## Claims deliberately excluded

An earlier threshold-based run used more than 10,250 slots. Its recall does not belong in this comparison. The earlier exploratory best count of 1,533 came from searching evaluation outcomes and is excluded from selection. Dollar savings based on assumed review and loss costs, legal compliance claims, operational readiness claims and synthetic-to-real extrapolation are excluded.

## Checks performed for this release

1. Reconverted Base.csv and compared all 32 fields with the historical processed file. No cell mismatches were observed at the stored precision. Exact duplicate rows and null counts were zero. There were 712,920 missing previous-address codes and 488 valid credit scores equal to −1.
2. Matched the original LightGBM rank ordering on all 205,011 evaluation cases using the rebuilt month-4 model. Ranking needs no historical serialized calibration bundle.
3. Refit the two reference windows and final alternative learners. The publication replay reused saved predictions for earlier development folds, reran selection and recomputed the evaluation. The exported aggregate snapshot matched the published JSON byte for byte. A complete cold run of every fold with the refactored package remains a separate check.
4. The aggregate checker recomputes counts and rates. A negative-control test alters a true-positive count and expects verification to fail. The dashboard reads these same aggregate values.

[Aggregate results](../reports/results.json) · [Data profile](../reports/profile.json) · [Model card](../MODEL_CARD.md)
