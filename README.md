# Fraud Review Lab

**[Launch interactive demo ↗](https://kavehds.github.io/fraud-review-lab/)** · [Demo source and tests](demo/)

**Kaveh Kazemi** · Bank account fraud detection · Python, LightGBM and XGBoost

**Which applications should reviewers see when they can check only 5% of each month's queue?**

I evaluated a change to an account-opening fraud ranker on the synthetic [BAF Base dataset](DATA.md). Across 205,011 applications, the update replaced 228 review slots. It picked up 15 frauds the original missed and dropped nine the original caught. **The net gain was six. The paired 95% interval runs from four fewer to 16 more.**

[Decision brief](docs/decision-brief.pdf) · [Executed notebook](notebooks/01_review_capacity.ipynb) · [Dashboard file](reports/dashboard.html) · [Model card](MODEL_CARD.md) · [Reproduction guide](docs/reproduction.md)

## The decision

Keep the original ranking in place while evaluating both on fresh, fully labeled months. The update narrowed the false-positive gap between age groups. It also flagged **six fewer frauds among applicants aged 50 and above**. That is a material trade-off even though the total improved.

| Ranking | Flagged frauds | Missed frauds | False alerts | Recall | Age gap |
|---|---:|---:|---:|---:|---:|
| Original LightGBM | 1,524 | 1,354 | 8,726 | 52.95% | 7.11 pp |
| Refitted LightGBM | 1,513 | 1,365 | 8,737 | 52.57% | 6.57 pp |
| Earlier ensemble | 1,513 | 1,365 | 8,737 | 52.57% | 6.07 pp |
| Bounded update | 1,530 | 1,348 | 8,720 | 53.16% | 6.85 pp |

All rankings used **10,250 reviews** across months 6 and 7. There were 2,878 fraud labels. The gap is the absolute difference in false-positive rates for applicants under 50 and those aged 50 or above, in percentage points. A slot in the queue means a referral. No financial loss prevention was measured.

**Evidence boundary.** I chose the update on months 0–5 and froze the rule before this replay. Earlier experiments had already examined months 6 and 7. Treat these results as retrospective. The dataset is synthetic and the review capacity is a scenario assumption.

## Explore in two minutes

1. [Try the live demo](https://kavehds.github.io/fraud-review-lab/). Compare the age groups, then test your own criteria in **Decision test**. For the offline report, download [dashboard.html](reports/dashboard.html) and open it locally. It works offline and needs no credentials. Compare either month or both, and switch rankings to see the cases gained and lost.
2. Open the [EDA notebook](notebooks/01_review_capacity.ipynb) on GitHub to inspect missing codes, prevalence, shifting traffic and subgroup outcomes.
3. From the repository root, run `python scripts/verify.py`. This standard-library check reconciles counts, rates, paired changes and age groups against [the aggregate snapshot](reports/results.json).

For a containerized dashboard, run `docker compose up --build dashboard` and open [localhost:8080](http://localhost:8080). The [training instructions](docs/reproduction.md) cover local and Docker workflows.

## Why change only part of the ranking?

A first ensemble gained 19 frauds over a refit in validation. Month 3 contributed 16 of those. In the next two evaluation months the gain disappeared. I investigated queue turnover, score drift and the age breakdown before designing a smaller correction.

The selected rule starts from the original ranking and limits the influence of a refit and an XGBoost model trained without age. It changed 2.22% of the original queue, while the earlier ensemble changed 12.52%. [Read the error analysis](docs/error-analysis.md) for what the data support and where the evidence runs out.

![Data flow from earlier training months to a single fixed-capacity review queue and paired audit](assets/architecture.svg)

## What would change my recommendation?

At full capacity, every new referral displaces another application. That makes the 228 replacements the most informative part of this comparison. Both rankings agreed on the other 10,022 referrals. The question for the next evaluation is whether those swaps consistently bring more fraud into the queue than they remove.

I would run both rankings in parallel on new months and keep the original queue operational during the comparison. Before seeing outcomes, I would agree with reviewers on a minimum useful gain and a maximum acceptable increase in missed fraud for each age group. I would then report the following for each month after labels mature.

- **Capacity and yield** — enforce the same monthly cutoff and count frauds gained and lost on the exchanged applications.
- **Distribution of errors** — report missed fraud and false-positive rates for each age group alongside the gap. A smaller gap can still conceal worse outcomes for one group.
- **Label coverage** — check how outcomes become known outside the review queue. If only reviewed applications receive labels, estimate performance using an independently audited sample before making a rollout decision.

## Repository guide

| Path | Purpose |
|---|---|
| [fraudlab](fraudlab/) | Data contracts, training, rank aggregation, selection, scoring and error analysis |
| [reports](reports/) | Public aggregate data and offline dashboard |
| [tests](tests/) | Fabricated inputs, temporal guards and negative controls for reported counts |
| [scripts](scripts/) | Rebuild reports, check metrics and screen tracked files |
| [CI workflow](.github/workflows/ci.yml) | Python checks, container builds, dashboard smoke test and downloadable artifact |

[Data terms and attribution](DATA.md) · [Numerical audit](docs/numerical-audit.md) · [Source licensing](NOTICE.md)

This is a research portfolio project. It includes no customer records, model binaries, live scoring endpoints or automated account decisions.
