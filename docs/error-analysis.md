# Where the validation gain went

The original ranker and the refitted ranker answer different comparison questions. Refitting replaced 1,084 of 10,250 slots. It gained 56 frauds but lost 67 relative to the original. The earlier ensemble then replaced 855 slots relative to the refit. It gained 54 and lost 54. This accounts for the difference between 1,524 and 1,513. It does not isolate a causal effect of adding month 5.

## Count the switches

These rows compare the earlier ensemble with the corresponding expanding-window refit. Each switch adds one application and removes one from the same month.

| Month | Phase | Slots replaced | Frauds gained | Frauds lost | Net |
|---|---|---:|---:|---:|---:|
| 3 | Validation | 702 | 40 | 24 | +16 |
| 4 | Validation | 587 | 34 | 35 | −1 |
| 5 | Validation | 517 | 31 | 27 | +4 |
| 6 | Evaluation | 450 | 31 | 28 | +3 |
| 7 | Evaluation | 405 | 23 | 26 | −3 |

Month 3 supplied 16 of 19 extra frauds in validation. In evaluation the earlier ensemble gained 12 among applicants under 50 and lost 12 among applicants aged 50 and above. Of the 108 changed fraud labels, 78 ranked between the top 4% and 6% of the refitted queue. The operational decision was sensitive to small movements around the cutoff.

## Traffic shifted. How much does that explain?

Fraud prevalence rose from 1.07% in months 3–5 to 1.40% in months 6–7. Mean four-week velocity fell from 4,637 to 3,753. The share of applications below the first validation tertile of velocity rose from 33.3% to 84.1%. Population Stability Index for this feature was 2.282 using validation deciles. That large value measures distributional distance. It cannot identify the cause of the performance change.

The earlier ensemble's pooled recall advantage fell by 0.447 percentage points. For each grouping below, hold the validation advantage within each fraud stratum fixed, then substitute evaluation shares. The remaining change comes from the within-stratum differences at the new weights. Components are rounded independently.

| Fraud strata | Mix effect (pp) | Within strata (pp) |
|---|---:|---:|
| Age | +0.023 | −0.470 |
| Age, home phone validity and other cards | +0.019 | −0.465 |
| Age and four-week velocity tertile | +0.218 | −0.664 |
| Age and reference rank band | −0.098 | −0.348 |

Mix alone would have predicted an improvement under the age and velocity grouping. Changing the grouping changes that estimate. These are descriptive decompositions, with some small cells. They cannot establish concept drift. See [the audit code](../fraudlab/audit.py).

## The bounded correction

It exchanged 117 slots in month 6 and 111 in month 7. Gains were 6 and 9 frauds, losses were 5 and 4. Both months improved on the original by small counts. All 24 changed fraud labels were near the original cutoff. The smallest age gap still belongs to the earlier ensemble.

The next useful experiment is a frozen shadow comparison on new months. Define the minimum acceptable recall in each age group before looking at outcomes. Evaluate only when fraud labels have had enough time to mature.
