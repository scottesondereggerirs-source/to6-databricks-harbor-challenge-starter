# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# Outcome 1: know the group's result (rule 4), plus a historical look at what an error costs.
import numpy as np
import pandas as pd

# --- Pinned inputs (CHALLENGE.md, "Reproduce the submitted results", step 1) ---
# Delta versions read from DESCRIBE HISTORY on 2026-12-07. Update these only on purpose and record them in SUBMISSION.md.
INPUT_VERSIONS = {CLOSED_TABLE: 34, NEW_TABLE: 13}
closed_pdf = (spark.read.option("versionAsOf", INPUT_VERSIONS[CLOSED_TABLE]).table(CLOSED_TABLE)
              .toPandas().sort_values("return_id").reset_index(drop=True))  # fixed row order
new_pdf = (spark.read.option("versionAsOf", INPUT_VERSIONS[NEW_TABLE]).table(NEW_TABLE)
           .toPandas().sort_values("return_id").reset_index(drop=True))
assert closed_pdf["return_id"].is_unique and new_pdf["return_id"].is_unique, "one row per return expected"
assert len(new_pdf) == 500, "START_HERE.md says new_returns has 500 rows"

# --- Rule 4: a result is only a closed examination's result ---
# exam_result records the group's outcome of a CLOSED examination: 'change' or 'no change'.
# An empty value means the examination had not closed; it is neither outcome, so it is not a label.
CLOSED_VALUES = {"change", "no change"}
unexpected = set(closed_pdf["exam_result"].dropna().unique()) - CLOSED_VALUES
assert not unexpected, f"unexpected exam_result values: {unexpected}"

closed_pdf["is_closed"] = closed_pdf["exam_result"].isin(CLOSED_VALUES)
eligible = closed_pdf[closed_pdf["is_closed"]].copy()
eligible["actual_change"] = (eligible["exam_result"] == "change").astype(int)  # 1 = closed with change
print(f"closed_returns rows: {len(closed_pdf)}; eligible (closed result): {len(eligible)}; "
      f"excluded as not closed: {(~closed_pdf['is_closed']).sum()}")

# --- Label counts before training, by tax year ---
label_counts = (closed_pdf.assign(exam_result=closed_pdf["exam_result"].fillna("(empty: not closed)"))
                .pivot_table(index="tax_year", columns="exam_result", values="return_id",
                             aggfunc="count", fill_value=0, margins=True, margins_name="total"))
label_counts["change rate (closed only)"] = (
    label_counts["change"] / (label_counts["change"] + label_counts["no change"])).round(4)
display(label_counts.reset_index())

# --- Rule 5 splits on eligible rows only ---
train_elig = eligible[eligible["tax_year"].between(2020, 2022)]
hold_elig = eligible[eligible["tax_year"] == 2023]

# --- Majority-class baseline: learned on 2020-2022, measured on 2023 ---
majority_label = int(train_elig["actual_change"].mode().iloc[0])  # 0 = 'no change'
baseline = pd.DataFrame([
    {"step": "learn majority class", "tax_years": "2020-2022", "eligible_rows": len(train_elig),
     "majority_label": majority_label, "accuracy": (train_elig["actual_change"] == majority_label).mean()},
    {"step": "measure on holdout", "tax_years": "2023", "eligible_rows": len(hold_elig),
     "majority_label": majority_label, "accuracy": (hold_elig["actual_change"] == majority_label).mean()},
])
BASELINE_ACCURACY = float(baseline.loc[1, "accuracy"])  # every candidate must beat this on 2023
display(baseline)

# --- Historical look at the cost of each error (2020-2022 only; 2023 stays untouched for judging) ---
# posted_adjustment_amt is written when a case closes, so it is NEVER a model feature (rule 1).
# Here it is used only to size what a missed change is worth, from past closed cases.
assert (train_elig.loc[train_elig["actual_change"] == 0, "posted_adjustment_amt"] == 0).all(), \
    "a 'no change' case posted an amount: the column does not mean what we assume"
change_amts = train_elig.loc[train_elig["actual_change"] == 1, "posted_adjustment_amt"]
print(f"2020-2022 'change' cases: {len(change_amts)}; with $0 posted: {(change_amts == 0).sum()}")

adj_by_year = (train_elig[train_elig["actual_change"] == 1].groupby("tax_year")["posted_adjustment_amt"]
               .describe(percentiles=[.25, .5, .75, .9]).round(0))
display(adj_by_year.reset_index())

# Break-even: a false positive costs about 6 examiner hours. The loaded hourly cost is an ASSUMPTION
# (CHALLENGE.md gives none); the range below shows how the answer moves with it.
EXAM_HOURS = 6
break_even = pd.DataFrame([
    {"assumed_hourly_cost": h, "false_positive_cost": h * EXAM_HOURS,
     "share_of_changes_worth_more": round((change_amts > h * EXAM_HOURS).mean(), 3),
     "median_change_amt": change_amts.median(), "mean_change_amt": round(change_amts.mean(), 0)}
    for h in (30, 50, 75, 100)
])
display(break_even)
# Not in the dollars above: the taxpayer's burden on a 'no change' exam, and the director's yearly
# report, which counts every missed change regardless of its amount.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# Outcome 2: choose what the model may learn from (rules 1 to 3).
# Every feature is built by one function, applied the same way to 2020-2022, 2023 and 2024.
# Nothing here is fitted to data (no medians, no scalers), so 2023 cannot leak into a fitted step (rule 5).

FEATURE_SPEC = pd.DataFrame([
    # feature, source field(s), reason, timing
    ("wages_amt", "wages_amt", "size of the main income line the return reports", "Form 1040 body, when filed"),
    ("wages_prior_year_amt", "wages_prior_year_amt", "last year's wages, a reference point for this year's", "previous year's Form 1040, before this return"),
    ("wages_change_amt", "wages_amt - wages_prior_year_amt", "a large move in wages from one year to the next", "both inputs known when filed"),
    ("agi_amt", "agi_amt", "total income after adjustments, beyond wages alone", "Form 1040 body, when filed"),
    ("deduction_amt", "deduction_amt", "size of the deduction claimed against that income", "Form 1040 body, when filed"),
    ("total_tax_amt", "total_tax_amt", "tax the return reports as owed", "Form 1040 body, when filed"),
    ("withholding_amt", "withholding_amt, empty set to 0", "tax already withheld, compared with tax reported", "Form 1040 body, when filed"),
    ("withholding_missing", "withholding_amt is empty", "keeps 'no amount in the extract' apart from a true $0", "known when the extract is made"),
    ("prior_year_amended", "prior_year_amended", "the filer corrected last year's return", "filing records, before this return is filed"),
], columns=["feature", "source_field", "reason", "timing"])
FEATURES = FEATURE_SPEC["feature"].tolist()

EXCLUDED = {
    "return_id": "identifies the return (rule 2); kept only as the row index",
    "filer_zip": "where the filer lives (rule 2)",
    "synthetic_group": "for the group question only (rule 3)",
    "posted_adjustment_amt": "written when a case closes, after scoring (rule 1); it is the result in dollars",
    "exam_result": "the label itself",
    "tax_year": "2024 lies outside the 2020-2022 training years, so a year feature would only extrapolate",
}
print("Left out: " + "; ".join(f"{c} ({why})" for c, why in EXCLUDED.items()) + ".")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs for one batch of returns, indexed by return_id, columns in FEATURES order."""
    X = pd.DataFrame(index=pd.Index(df["return_id"], name="return_id"))
    X["wages_amt"] = df["wages_amt"].to_numpy(dtype=float)
    X["wages_prior_year_amt"] = df["wages_prior_year_amt"].to_numpy(dtype=float)
    X["wages_change_amt"] = X["wages_amt"] - X["wages_prior_year_amt"]
    X["agi_amt"] = df["agi_amt"].to_numpy(dtype=float)
    X["deduction_amt"] = df["deduction_amt"].to_numpy(dtype=float)
    X["total_tax_amt"] = df["total_tax_amt"].to_numpy(dtype=float)
    # Empty withholding: the flag records that the amount is missing; the amount column gets a constant 0
    # so models can read it. A true $0 has withholding_missing = 0, so the two cases stay different.
    missing = df["withholding_amt"].isna().to_numpy()
    X["withholding_missing"] = missing.astype(int)
    X["withholding_amt"] = df["withholding_amt"].fillna(0).to_numpy(dtype=float)
    X["prior_year_amended"] = df["prior_year_amended"].to_numpy(dtype=int)
    return X[FEATURES]


hold_elig = eligible[eligible["tax_year"] == 2023]
X_train, y_train = build_features(train_elig), train_elig["actual_change"].to_numpy()
X_hold, y_hold = build_features(hold_elig), hold_elig["actual_change"].to_numpy()
X_2024 = build_features(new_pdf)

# --- Checks ---
for name, X, src in [("2020-2022", X_train, train_elig), ("2023", X_hold, hold_elig), ("2024", X_2024, new_pdf)]:
    assert list(X.columns) == FEATURES and not set(EXCLUDED) & set(X.columns), f"{name}: wrong columns"
    assert X.notna().all().all(), f"{name}: empty values reached the model inputs"
    assert len(X) == len(src) and X.index.is_unique, f"{name}: row count or index"
    n_missing, n_true_zero = int(src["withholding_amt"].isna().sum()), int((src["withholding_amt"] == 0).sum())
    assert X["withholding_missing"].sum() == n_missing, f"{name}: missing flag count"
    assert ((X["withholding_amt"] == 0) & (X["withholding_missing"] == 0)).sum() == n_true_zero, f"{name}: true zeros lost"
    print(f"{name}: {len(X)} rows, withholding empty {n_missing}, true $0 {n_true_zero}")
assert len(X_train) == 2000 and len(X_hold) == 1000 and len(X_2024) == 500

# Evidence from training years only: how each feature differs between 'change' and 'no change'.
evidence = (X_train.assign(actual_change=y_train).groupby("actual_change")[FEATURES].median().T
            .rename(columns={0: "median_no_change_2020_22", 1: "median_change_2020_22"}))
evidence["change_rate_when_1_2020_22"] = [
    round(y_train[X_train[f] == 1].mean(), 3) if f in ("withholding_missing", "prior_year_amended") else None
    for f in evidence.index]
display(FEATURE_SPEC.merge(evidence, left_on="feature", right_index=True))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# Your work here.

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# Your work here.