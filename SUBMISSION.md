# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

**What the label records.** `exam_result` is the group's recorded outcome of a *closed*
examination: `change` (the examination changed the tax) or `no change`. An empty value means the
examination had not closed when the extract was made; it is neither outcome (rule 4), so those
returns are left out of both learning and judging. The model's label is `actual_change` = 1 for
`change`, 0 for `no change`. A score built on it ranks returns for an examiner to open first; it
is not a finding about any taxpayer.

**Counts before training** (`closed_returns`, version 34; notebook section 1, label-count table):

| Tax year | Change | No change | Empty (not closed, excluded) | Total | Change rate among closed |
| --- | --- | --- | --- | --- | --- |
| 2020 | 62 | 588 | 50 | 700 | 9.5% |
| 2021 | 77 | 573 | 50 | 700 | 11.8% |
| 2022 | 53 | 647 | 50 | 750 | 7.6% |
| 2023 | 95 | 905 | 60 | 1,060 | 9.5% |
| Total | 287 | 2,713 | 210 | 3,210 | 9.6% |

About 1 closed examination in 10 ended with a change, so the two outcomes are far from balanced.

**The accuracy every candidate must beat** (notebook section 1, baseline table). The majority
class was learned from the 2,000 eligible (closed-result) returns of tax years 2020 to 2022: it
is `no change`, which is right on 90.4% of them. Measured on the 1,000 eligible 2023 returns,
always predicting `no change` is right on **90.5%** (905 of 1,000). Each candidate must beat 90.5%
on those same 1,000 returns. Because this baseline finds no change at all, accuracy alone is a
weak guide here; the candidates are also compared by the errors that matter to the group
(see "Which error costs more for this group, and the list").

## What the model learns from

Each feature kept: its source field, its reason, its timing. The columns left out, in one line.
How empty amounts were handled.

## Two candidates, from the record

<!-- Replace both run IDs and every number below with the values from the final evidence run. -->

Two candidates of different model types, each recorded as its own MLflow run in the task's
experiment (notebook section 3; `outputs/runs.csv`):

| Run name | Run ID | Model type | Settings |
| --- | --- | --- | --- |
| `logistic_regression` | `2f50dbb0822f4f3dabe09be6a8f32571` | LogisticRegression | signed log of the 7 dollar columns, then scaling; C = 10, balanced class weights |
| `random_forest` | `3c9001532adf42cbae0a22bca51aa359` | RandomForestClassifier | 300 trees, depth 4, at least 25 returns per leaf, balanced class weights, seed 42 |

**How the settings were chosen.** Inside the training years only: each option was fitted on the
1,300 eligible 2020-2021 returns and scored on the 700 eligible 2022 returns, with 28 flags
(4 per 100). The option that found the most changes within those 28 won, with average precision
as the tiebreaker. The logistic regression was offered raw or log-scaled dollars and four
regularisation strengths; log-scaled dollars found 12 changes on 2022 against 10 with raw dollars.
All nine forest options found 12, so average precision decided. Each winner was then refitted on
all 2,000 eligible 2020-2022 returns. The 2023 returns were used once, to judge, and trained
nothing (rule 5).

**What each run recorded.** Parameters: model type, settings, how they were chosen, the training
and holdout splits, the feature list, the handling of empty withholding, the measure (top 4 per
100 scored), the tie rule, the seed, the input table versions and the scikit-learn version.
Metrics on the 1,000 eligible 2023 returns, from each candidate's final flags: `tn`, `fp`, `fn`,
`tp`, `precision`, `recall`, `accuracy`, `baseline_accuracy`, `average_precision`, `roc_auc`, the
capacity cutoff and the counts above, equal to and flagged at it, and the 2022 validation result.

**How they compare** (read back from the runs):

| Measure on 2023 | Logistic regression | Random forest | Baseline (always `no change`) |
| --- | --- | --- | --- |
| Accuracy | 0.921 | 0.919 | 0.905 |
| Changes found in 40 flags (TP) | 28 | 27 | 0 |
| Average precision (ranking, no cutoff) | 0.434 | 0.435 | |
| ROC AUC | 0.815 | 0.814 | |

Both candidates beat the 0.905 accuracy they must beat. With exactly 40 flags, accuracy is
(865 + 2 × TP) / 1,000, so beating the baseline means finding at least 21 of the 95 changes. The
two candidates rank the returns almost equally well: they differ by one change found within
capacity and by 0.001 in average precision. The choice between them is made in the next section,
by which error costs the group more.

## Which error costs more for this group, and the list

<!-- Your own words: expand the cost sentence below with your full reasons. Replace all numbers with the evidence run's. -->

False negatives cost more. Each false negative is a missed change: a return that could potentially have posted much more than the cost of the examiner to perform the work. Based on data from 2020-2022, closed examinations that found a change posted an average adjustment of about $900. According to the group manager, an examination that closes with no change takes about 6 hours of examiner labor. If we assume an examiner costs $30/hr, a no-change examination (a false positive) costs about $180, while a missed change (a false negative) loses about $900 on average. If an examiner costs $150/hr, it's a break-even. However, if an examiner costs more than $150/hr, then the answer changes and, in dollars, the cost of a false positive is more than the cost of a false negative. The director's yearly report also counts every missed change, whatever its amount. 

**Each candidate on the 2023 returns** (1,000 eligible returns, 95 changes; each candidate flags
its top 40; notebook section 4, confusion table; the same counts are in `outputs/runs.csv` and
recount from `outputs/holdout_predictions.csv`):

| Candidate | Run ID | TP | FP | FN | TN | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `logistic_regression` | `2f50dbb0822f4f3dabe09be6a8f32571` | 28 | 12 | 67 | 893 | 0.700 | 0.295 |
| `random_forest` | `3c9001532adf42cbae0a22bca51aa359` | 27 | 13 | 68 | 892 | 0.675 | 0.284 |

TP = a flagged return whose exam found a change; FP = a flagged return closed with no change (a
wasted exam); FN = a change the list did not reach (a missed change); TN = correctly left off.

**How the sentence decided the candidate and threshold.** Because a missed change costs the group
more, the list uses the group's full capacity: a stricter cutoff would leave slots empty,
trading fewer wasted exams for more missed changes, the costlier error. With the list size fixed, every slot holds either a change found or an
exam wasted, so the candidate that finds more changes within capacity is also the one with fewer
misses and fewer wasted exams. The logistic regression found 28 changes in its 40 flags against
27 for the random forest, so it is the chosen candidate (run `2f50dbb0822f4f3dabe09be6a8f32571`). The two
are close: one change apart, with almost the same ranking quality (average precision 0.434 against
0.435). Had they tied on changes found, the higher average precision would have decided.

**Capacity and the threshold for each year's eligible batch.** Capacity is 4 returns for every
100 scored. On the 1,000 eligible 2023 returns that is 40; on the 500 new 2024 returns it is 20.
The capacity threshold is the score of the last return that fits: 0.92085 for the chosen
candidate on 2023 (0.84629 for the random forest) and 0.92448 on 2024. No stricter cutoff is
used, so the final list is read exactly at the capacity threshold.

**Returns sharing the score at the cut.** In each batch exactly one return has the cutoff score
and none share it, so no tie had to be broken. The rule, written in the notebook and recorded in
both runs, is: highest score first; between equal scores, the lower return ID first. The list
therefore never holds more than the capacity.

**The 2024 list.** 20 of the 500 new returns are on the list (`selected = 1`) in
`outputs/new_returns_list.csv`, which holds all 500 in score order under the tie rule. The list
is a ranking for examiners; an examiner decides whether to open each case.

### Checks from the submitted notebook

Produced by notebook section 4 (the Outcome 4 cell), which counts every value below from the
exported files `outputs/holdout_predictions.csv` and `outputs/new_returns_list.csv`. The baseline
rows come from section 1 and are displayed again by the same cell.

| Step | Tax years | Eligible rows | Majority class | Accuracy |
| --- | --- | --- | --- | --- |
| Learn the majority class | 2020-2022 | 2,000 | `no change` | 0.904 |
| Measure it on the holdout | 2023 | 1,000 | `no change` | 0.905 |

| Step | Run ID | Batch size | Capacity | Capacity-score cutoff | Above cutoff | Equal to cutoff | Flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `logistic_regression` on 2023 | `2f50dbb0822f4f3dabe09be6a8f32571` | 1,000 | 40 | 0.9208539603249645 | 39 | 1 | 40 |
| `random_forest` on 2023 | `3c9001532adf42cbae0a22bca51aa359` | 1,000 | 40 | 0.8462874329286302 | 39 | 1 | 40 |
| `logistic_regression` on 2024 | `2f50dbb0822f4f3dabe09be6a8f32571` | 500 | 20 | 0.9244804856610983 | 19 | 1 | 20 |

## Why a return is on the list

The top 2024 return, explained in two sentences an
examiner can read. Give its return ID as it appears in the new list. Refer to the model's
calculated contributions for that return and describe the main features and directions.

## Groups A and B

For each group, report selected / eligible closed-result returns in the 2023 holdout, its rate, and the gap in percentage points. Explain what the comparison tells the examiner and what remains unknown.

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

### Letters about paying over time, sent to one of three teams

## Files and limits

The files under `outputs/` that belong to this report (not practice files). What
you could not check. Give the full notebook source commit SHA and chosen MLflow run ID.
List both pinned input versions, effective Python and model-library versions, seeds and tie rule,
and the Databricks steps/settings to regenerate the three CSVs from scratch.
