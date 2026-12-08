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
| `logistic_regression` | `7644165966cb4d30ba7462fe30737921` | LogisticRegression | signed log of the 7 dollar columns, then scaling; C = 10, balanced class weights |
| `random_forest` | `2b383e79e0374d898f73c66a99502c24` | RandomForestClassifier | 300 trees, depth 4, at least 25 returns per leaf, balanced class weights, seed 42 |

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
| `logistic_regression` | `7644165966cb4d30ba7462fe30737921` | 28 | 12 | 67 | 893 | 0.700 | 0.295 |
| `random_forest` | `2b383e79e0374d898f73c66a99502c24` | 27 | 13 | 68 | 892 | 0.675 | 0.284 |

TP = a flagged return whose exam found a change; FP = a flagged return closed with no change (a
wasted exam); FN = a change the list did not reach (a missed change); TN = correctly left off.

**How the sentence decided the candidate and threshold.** Because a missed change costs the group
more, the list uses the group's full capacity: a stricter cutoff would leave slots empty,
trading fewer wasted exams for more missed changes, the costlier error. With the list size fixed, every slot holds either a change found or an
exam wasted, so the candidate that finds more changes within capacity is also the one with fewer
misses and fewer wasted exams. The logistic regression found 28 changes in its 40 flags against
27 for the random forest, so it is the chosen candidate (run `7644165966cb4d30ba7462fe30737921`). The two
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
| `logistic_regression` on 2023 | `7644165966cb4d30ba7462fe30737921` | 1,000 | 40 | 0.9208539603249645 | 39 | 1 | 40 |
| `random_forest` on 2023 | `2b383e79e0374d898f73c66a99502c24` | 1,000 | 40 | 0.8462874329286302 | 39 | 1 | 40 |
| `logistic_regression` on 2024 | `7644165966cb4d30ba7462fe30737921` | 500 | 20 | 0.9244804856610983 | 19 | 1 | 20 |

## Why a return is on the list

<!-- Replace the run ID and numbers with the evidence run's. -->

Return `HN-2024-0429` is first on the 2024 list (score 0.996, chosen candidate run
`7644165966cb4d30ba7462fe30737921`) mainly because of low reported income alongside a large
deduction: wages of $16,100, AGI of $19,230 and no total tax reported each pushed its score up
(+2.32, +1.30 and +1.12 in log-odds), and its $48,530 deduction, about twice the typical
2020-2022 claim and more than its AGI, added +0.91. A prior-year amendment (+0.38) and last year's
$63,680 in wages (+0.34) added smaller upward pushes, while the one-year wage drop on its own
pulled slightly down (-0.19); these show what moved the model's score, not a finding about the
filer, and an examiner decides whether to open the case.

(Contributions from the given `pushes` cell, notebook section 5, against the 2020-2022 training
returns; in log-odds, largest first.)

## Groups A and B

<!-- Replace the numbers with the evidence run's. -->

The chosen candidate's final flags on the 1,000 eligible (closed-result) 2023 returns, by
`synthetic_group` (notebook section 5, group table; flags read from
`outputs/holdout_predictions.csv`). The group column was used for this comparison only, never as
a feature (rule 3).

| Group | Selected / eligible | Selection rate |
| --- | --- | --- |
| A | 30 / 663 | 4.52% |
| B | 10 / 337 | 2.97% |

**Gap: 1.56 percentage points**, with group A selected more often than group B.

**What it tells the examiner.** The list does not pick the two groups at the same rate: a group A
return was about one and a half times as likely to be flagged as a group B return. For context,
the groups' closed examinations found a change at similar rates (A 9.8%, 65 of 663;
B 8.9%, 30 of 337), but the flags fared very differently within them: 25 of A's 30 flags were
changes (83%), against 3 of B's 10 (30%), and the list reached 25 of A's 65 changes but only 3 of
B's 30. So the model's ranking worked noticeably less well for group B returns.

**What remains unknown.** The comparison alone cannot tell Harbor why the rates differ. The
groups may differ in the filed amounts the model reads, the past exams it learned from may have
selected and recorded the groups differently, or the gap may be partly chance: group B had only
10 flags and 30 changes, so its rates would move noticeably with a few returns. The labels exist
only for examined returns, so how the model would treat returns that were never examined is also
unknown. The groups are synthetic; an examiner decides whether to open each case.

## Two tasks: trained model or prompting

<!-- DRAFT: these choices must be your own. Change the choice or reasons wherever you would decide differently, and reword in your own words. -->

### The cover-sheet summary

**Choice: prompting** a language model, with the examiner reviewing every summary before it goes
on the cover sheet.

**Labelled data.** Harbor keeps no past summaries marked good or bad, so there is nothing to train
a model on or to measure one against. Training would first mean having examiners write and grade
hundreds of summaries, which is the work Harbor is trying to save.

**Cost.** To build: low. Writing and testing a prompt on a few made-up cases takes days, not a
labelling project. To run: a model call per case, small against an examiner's time.

**Harm of a wrong summary.** A summary that leaves out or misstates a fact can mislead the
examiner who relies on it, and one that reads like a conclusion about the taxpayer would break
rule 8 (a score is never a finding). The prompt should ask for a factual summary of the case file
only, with no judgment about the taxpayer.

**Who checks the output.** The examiner working the case, who knows the file, reads and corrects
the summary before signing the cover sheet. The model drafts; the examiner decides what it says.

**Data handling.** Send the model only what the summary needs (need-to-know): no filer name,
address or other identifiers beyond the case file's own fields, through a model service the course
approves, never a public chatbot. Prompts and outputs stay inside the group's systems.

### Letters about paying over time, sent to one of three teams

**Choice: a trained model** (a text classifier with three classes, one per team).

**Labelled data.** The mail room has 6,000 past letters, each marked with the team that answered
it. That is enough to train a classifier and, more importantly, to measure it: part of the 6,000
can be held back to count how often it sends a letter to the right team before anyone relies on it.

**Cost.** To build: moderate, a standard text classifier trained once on the 6,000 letters and
retrained when the teams' work changes. To run: very low, about 40 letters a week, each classified
in a fraction of a second, with no per-letter model fee.

**Harm of a wrong route.** Small and recoverable: a misrouted letter waits until the wrong team
sends it on. That is a delay for the taxpayer, not a lost letter or a decision about their case,
so a model that is right most of the time is acceptable if its errors are caught and forwarded.

**Who checks the output.** The team that receives a letter: it sees at once whether the letter is
its own and forwards it if not. The mail room can also review the letters the model was least sure
about, and count forwarded letters to see whether accuracy holds.

**Data handling.** Letters contain taxpayer details, so the classifier is trained and run inside
the group's own environment; nothing is sent to an outside service.

## Files and limits

<!-- Fill in the source commit SHA and the run IDs from the evidence run; confirm the Python version from the notebook's version line. -->

**Files that belong to this report** (all written by `notebook.py` in the evidence run):

- `outputs/runs.csv`: both candidates' MLflow runs, read back by the given export helper.
- `outputs/holdout_predictions.csv`: 2,000 rows, one per eligible 2023 return per candidate
  (`run_id,return_id,change_score,selected,actual_change`).
- `outputs/new_returns_list.csv`: the 500 new 2024 returns in score order with the tie rule
  (`return_id,change_score,selected`); 20 have `selected = 1`.

`outputs/connection-practice.json` is the ungraded practice file from START_HERE.md and is not
part of this report.

**Source and runs**

| Item | Value |
| --- | --- |
| Notebook source commit (full SHA) | `<SOURCE_COMMIT_SHA>` |
| Chosen candidate | `logistic_regression`, run `7644165966cb4d30ba7462fe30737921` |
| Other candidate | `random_forest`, run `2b383e79e0374d898f73c66a99502c24` |
| MLflow experiment | the task experiment named by the setup cell (`week-04-challenge` in my user folder) |

**Inputs, versions and settings**

| Item | Value |
| --- | --- |
| `training.to6_challenge4_inputs.closed_returns` | Delta version 34 |
| `training.to6_challenge4_inputs.new_returns` | Delta version 13 |
| Environment | assigned serverless environment, Python 3.12 (exact version printed in notebook section 3) |
| Libraries | scikit-learn 1.7.2, MLflow 3.12.0, SHAP 0.49.1 (pinned install), pandas 2.3.3, numpy 2.3.4 |
| Row order | both tables sorted by `return_id` after reading |
| Seed | 42 (random forest; the logistic regression's solver is deterministic) |
| Tie rule | highest score first; between equal scores, the lower `return_id` first |
| Capacity | 4 returns for every 100 scored, rounded down (40 on 2023, 20 on 2024) |

**To regenerate the three CSVs from scratch**

1. Fork the repository, create a Git folder from the fork in Databricks, and check out the source
   commit above.
2. Open `notebook.py`, attach the assigned serverless Python 3.12 environment, and confirm access to
   both input tables at the versions above (time travel must still reach them).
3. Run the notebook top to bottom: the runtime check, the `%pip install shap==0.49.1` cell, the
   restart cell, then every cell in order. No widgets or parameters need setting.
4. The run creates two new MLflow runs and writes the three CSVs to `outputs/`. Run IDs will differ
   on a replay; match the candidates by run name, then compare return IDs, scores, flags and
   metrics. The numbers should match this report exactly.

**What I could not check**

- **Examiner cost.** Harbor gives no hourly cost, so the cost comparison rests on an assumed rate;
  the conclusion holds below about $150 an hour.
- **Posted is not collected.** `posted_adjustment_amt` is what was posted to accounts, not what was
  collected, so the dollar comparison may overstate what a found change is worth.
- **Whether the list catches larger changes.** The model ranks by the chance of a change, not by
  its size; I did not test whether its flagged changes are larger or smaller than average.
- **Returns never examined.** Labels exist only for closed examinations, so the model learned which
  examined returns changed; how it ranks returns of a kind Harbor rarely examined is unknown.
- **Why groups A and B differ.** The comparison shows a 1.56-point gap and much weaker results for
  group B, but not its cause, and group B's counts are small.
- **Small validation year.** Settings were chosen on 2022's 700 returns (53 changes), so close
  options were separated by one or two changes.
- **The two technique choices.** They are recommendations; neither was built or tested here.
- **Input retention.** The pinned Delta versions can only be replayed while table history retains
  them.
