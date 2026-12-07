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

The two runs (names and IDs), what each recorded, and how they compare with each other and with
the accuracy they must beat.

## Which error costs more for this group, and the list

It looks like a missed change costs more: about $900 average loss per miss against $300–$600 per wasted exam, plus the director's report counts misses. For each candidate on the 2023
returns: the four counts, precision and recall. The candidate and threshold you chose and how
your sentence decided them; the group's capacity; whether returns share the score at the cut, and
how the group chooses between them so that the list holds no more than the capacity. The 2024
list: how many returns, and where it is. Give the capacity threshold for each year's eligible
batch. If you select fewer than capacity, report your stricter cutoff and use numbers from the 2023 results
to explain why a shorter list serves the group (for example, compare the errors at both cutoffs).

### Checks from the submitted notebook

Insert your notebook's table here. Show the actual years and eligible row counts for learning
and evaluating the majority baseline. For both candidates on 2023 and the chosen candidate on
2024, show batch size, capacity-score cutoff, counts above and equal to that cutoff, and the
final flagged count. Name the notebook cell that produced these values.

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
