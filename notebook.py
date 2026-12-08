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
    ("wages_amt", "wages_amt", "Amount of wages paid by employer", "Form 1040 body, when filed"),
    ("wages_prior_year_amt", "wages_prior_year_amt", "Prior year's wages, a reference point for this year's", "previous year's Form 1040, before this return"),
    ("wages_change_amt", "wages_amt - wages_prior_year_amt", "change in wages from one year to the next", "both inputs known when filed"),
    ("agi_amt", "agi_amt", "Adjusted Gross Income -- total income after pre-tax deductions and adjustments", "Form 1040 body, when filed"),
    ("deduction_amt", "deduction_amt", "Deduction amount withheld claimed to be withheld", "Form 1040 body, when filed"),
    ("total_tax_amt", "total_tax_amt", "Total tax amount", "Form 1040 body, when filed"),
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

# Outcome 3: train and record two candidates of different model types (rules 5 and 6).
# Settings are chosen inside the training years (fit 2020-2021, check on 2022); each candidate is then
# refit on all 2,000 eligible 2020-2022 returns. 2023 is used only once, to judge them.
import mlflow
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

SEED = 42
CAPACITY_PER_100 = 4
TIE_RULE = "score descending, then return_id ascending"


def capacity_flags(scores: np.ndarray, return_ids: np.ndarray, per_100: int = CAPACITY_PER_100):
    """Flag at most the capacity (per_100 returns for every 100 scored), highest score first.

    Ties at the cut are broken by TIE_RULE, so the list never holds more than the capacity.
    Returns the 0/1 flags (in the input order) and the numbers the check table needs.
    """
    n = len(scores)
    capacity = n * per_100 // 100                      # 1,000 -> 40; 500 -> 20
    order = np.lexsort((return_ids, -scores))           # primary: -score; secondary: return_id
    flags = np.zeros(n, dtype=int)
    flags[order[:capacity]] = 1
    cutoff = float(scores[order[capacity - 1]])          # the capacity-score cutoff
    info = {"batch_size": n, "capacity": capacity, "capacity_cutoff": cutoff,
            "n_above_cutoff": int((scores > cutoff).sum()), "n_equal_cutoff": int((scores == cutoff).sum()),
            "n_flagged": int(flags.sum())}
    assert info["n_flagged"] == capacity <= n
    return flags, info


SETTING_KEYS = ("C", "class_weight", "max_iter", "n_estimators", "max_depth", "min_samples_leaf", "random_state")


def settings_of(model) -> str:
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    settings = {k: v for k, v in estimator.get_params().items() if k in SETTING_KEYS}
    if hasattr(model, "steps"):
        settings["log_amounts"] = "log" in model.named_steps
    return str(settings)


LOG_COLUMNS = ["wages_amt", "wages_prior_year_amt", "wages_change_amt", "agi_amt",
               "deduction_amt", "total_tax_amt", "withholding_amt"]


def log_amounts(X: pd.DataFrame) -> pd.DataFrame:
    """Signed log of the dollar columns: sign(x) * log(1 + |x|). $0 stays 0, a negative change keeps its sign.
    A fixed formula, not fitted to data. Flags (withholding_missing, prior_year_amended) are left as 0/1."""
    Z = X.copy()
    Z[LOG_COLUMNS] = np.sign(Z[LOG_COLUMNS]) * np.log1p(np.abs(Z[LOG_COLUMNS]))
    return Z


def logistic_pipeline(c: float, log: bool) -> Pipeline:
    steps = [("log", FunctionTransformer(log_amounts, feature_names_out="one-to-one"))] if log else []
    # Both steps keep the feature names and order, which the given pushes() cell needs.
    return Pipeline(steps + [("scale", StandardScaler()),
                             ("model", LogisticRegression(C=c, class_weight="balanced", max_iter=1000))])


# Options to try. Both model types work with the given pushes() cell (scaling keeps feature names).
SEARCH = {
    # Raw dollars and log-scaled dollars are both offered; 2022 decides between them.
    "logistic_regression": [logistic_pipeline(c, log) for log in (False, True) for c in (0.01, 0.1, 1.0, 10.0)],
    "random_forest": [
        RandomForestClassifier(n_estimators=300, max_depth=d, min_samples_leaf=leaf,
                               class_weight="balanced", random_state=SEED, n_jobs=-1)
        for d in (4, 6, 8) for leaf in (10, 25, 50)
    ],
}

# --- Choose settings inside the training years (rule 5): fit 2020-2021, check on 2022 ---
fit_mask = train_elig["tax_year"].between(2020, 2021).to_numpy()
val_mask = (train_elig["tax_year"] == 2022).to_numpy()
X_fit, y_fit, X_val, y_val = X_train[fit_mask], y_train[fit_mask], X_train[val_mask], y_train[val_mask]
assert len(X_fit) == 1300 and len(X_val) == 700

val_rows, tuning, CANDIDATE_SPECS = [], {}, {}
for name, options in SEARCH.items():
    best_key = None
    for option in options:
        m = clone(option).fit(X_fit, y_fit)
        s = m.predict_proba(X_val)[:, list(m.classes_).index(1)]
        f, i = capacity_flags(s, X_val.index.to_numpy())
        row = {"candidate": name, "settings": settings_of(m), "val_capacity": i["capacity"],
               "val_tp": int((f * y_val).sum()), "val_average_precision": average_precision_score(y_val, s)}
        val_rows.append(row)
        # The group's measure first (changes found within capacity), ranking quality second;
        # on a full tie the earlier, simpler option is kept.
        key = (row["val_tp"], row["val_average_precision"])
        if best_key is None or key > best_key:
            best_key, CANDIDATE_SPECS[name], tuning[name] = key, clone(option), row
display(pd.DataFrame(val_rows).round(4))
print("Chosen on 2022:", {n: r["settings"] for n, r in tuning.items()})

mlflow.set_experiment(EXPERIMENT)
hold_ids = X_hold.index.to_numpy()
candidates = {}
for run_name, model in CANDIDATE_SPECS.items():
    model.fit(X_train, y_train)                         # 2020-2022 only (rule 5)
    change_col = list(model.classes_).index(1)
    scores = model.predict_proba(X_hold)[:, change_col]  # full precision positive-class score
    flags, info = capacity_flags(scores, hold_ids)
    tn, fp, fn, tp = confusion_matrix(y_hold, flags, labels=[0, 1]).ravel()
    metrics = {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": (tp + tn) / len(y_hold),
        "baseline_accuracy": BASELINE_ACCURACY,
        "average_precision": average_precision_score(y_hold, scores),  # ranking quality, no cutoff
        "roc_auc": roc_auc_score(y_hold, scores),
        **{k: v for k, v in info.items()},
        "val_tp_2022": tuning[run_name]["val_tp"],
        "val_average_precision_2022": tuning[run_name]["val_average_precision"],
    }
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    params = {
        "model_type": type(estimator).__name__,
        "settings": settings_of(model),
        "tuning": "settings chosen by changes found within capacity on 2022 (fit on 2020-2021), "
                  "then average precision; refit on 2020-2022",
        "scaling": ("signed log of dollar columns, then StandardScaler" if "log" in model.named_steps
                    else "StandardScaler") if hasattr(model, "steps") else "none",
        "train_split": f"tax years 2020-2022, {len(X_train)} eligible returns",
        "holdout_split": f"tax year 2023, {len(X_hold)} eligible returns",
        "features": ",".join(FEATURES),
        "missing_amounts": "withholding_amt empty -> 0 plus withholding_missing flag",
        "measure": f"flags = top {CAPACITY_PER_100} per 100 scored; confusion counts on those flags",
        "tie_rule": TIE_RULE,
        "seed": SEED,
        "input_versions": str({t.split('.')[-1]: v for t, v in INPUT_VERSIONS.items()}),
        "sklearn_version": sklearn.__version__,
    }
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    candidates[run_name] = {"run_id": run.info.run_id, "model": model, "scores": scores, "flags": flags,
                            "info": info, "metrics": metrics}

# Compare the two candidates from what the runs recorded, beside the baseline.
recorded = pd.DataFrame([
    {"run_name": name, "run_id": c["run_id"],
     **{k: mlflow.get_run(c["run_id"]).data.metrics[k]
        for k in ("accuracy", "baseline_accuracy", "tp", "fp", "fn", "tn", "precision", "recall",
                  "average_precision", "roc_auc", "capacity_cutoff", "n_above_cutoff", "n_equal_cutoff", "n_flagged")}}
    for name, c in candidates.items()
])
display(recorded)
import platform
import shap
print(f"Python {platform.python_version()}, mlflow {mlflow.__version__}, scikit-learn {sklearn.__version__}, "
      f"shap {shap.__version__}, pandas {pd.__version__}, numpy {np.__version__}")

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

# DBTITLE 1,Export this execution's two runs to outputs/runs.csv
# Write outputs/runs.csv from this execution's two run IDs, then read it back to check it.
RUN_IDS = {name: c["run_id"] for name, c in candidates.items()}
export_candidate_runs(RUN_IDS["logistic_regression"], RUN_IDS["random_forest"])

runs_csv = pd.read_csv(OUTPUTS / "runs.csv")
assert set(runs_csv["run_id"]) == set(RUN_IDS.values()) and len(runs_csv) == 2
required = [f"metrics.{m}" for m in ("tn", "fp", "fn", "tp", "precision", "recall")]
assert all(c in runs_csv.columns for c in required), "runs.csv is missing a required metric"
assert not runs_csv.astype(str).apply(lambda s: s.str.contains("@|/Users/|/Workspace/")).any().any(), \
    "runs.csv must not hold a user name or notebook path"
display(runs_csv[["run_id", "run_name"] + required])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# Outcome 4: set the group's list (rule 7).
# Cost decision (written in full in SUBMISSION.md): a missed change costs this group more than a
# 'no change' exam. So the list uses the FULL capacity (no stricter cutoff), and the candidate is the
# one that finds the most changes within capacity on 2023; on a tie, the higher average precision.

# --- Each candidate on 2023: the four counts, precision and recall, from its final flags ---
confusion = pd.DataFrame([
    {"run_name": name, "run_id": c["run_id"], **{k: c["metrics"][k] for k in
     ("tp", "fp", "fn", "tn", "precision", "recall", "accuracy", "average_precision")}}
    for name, c in candidates.items()
])
display(confusion)

CHOSEN = max(candidates, key=lambda n: (candidates[n]["metrics"]["tp"], candidates[n]["metrics"]["average_precision"]))
chosen = candidates[CHOSEN]
print(f"Chosen candidate: {CHOSEN} (run {chosen['run_id']}), full capacity, tie rule: {TIE_RULE}")

# --- Score 2024 with the chosen candidate (already fitted on 2020-2022) and read the list ---
chosen_model = chosen["model"]
scores_2024 = chosen_model.predict_proba(X_2024)[:, list(chosen_model.classes_).index(1)]
ids_2024 = X_2024.index.to_numpy()
flags_2024, info_2024 = capacity_flags(scores_2024, ids_2024)

# --- Exports, written straight from the arrays used to evaluate and serve (full precision) ---
holdout_predictions = pd.concat([
    pd.DataFrame({"run_id": c["run_id"], "return_id": hold_ids, "change_score": c["scores"],
                  "selected": c["flags"].astype(int), "actual_change": y_hold.astype(int)})
    for c in candidates.values()
], ignore_index=True)
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False)

order_2024 = np.lexsort((ids_2024, -scores_2024))            # score order with the tie rule
new_returns_list = pd.DataFrame({"return_id": ids_2024[order_2024], "change_score": scores_2024[order_2024],
                                 "selected": flags_2024[order_2024].astype(int)})
new_returns_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False)

# --- Checks: read the files back and make them agree with the runs and the decision ---
# round_trip: pandas' default fast parser can differ from the written value in the last digit.
hp = pd.read_csv(OUTPUTS / "holdout_predictions.csv", float_precision="round_trip")
nl = pd.read_csv(OUTPUTS / "new_returns_list.csv", float_precision="round_trip")
assert list(hp.columns) == ["run_id", "return_id", "change_score", "selected", "actual_change"]
assert list(nl.columns) == ["return_id", "change_score", "selected"]
assert len(hp) == 2 * len(X_hold) and len(nl) == len(X_2024) == 500 and nl["return_id"].is_unique
assert set(hp["selected"]) <= {0, 1} and set(hp["actual_change"]) <= {0, 1} and set(nl["selected"]) <= {0, 1}
assert np.array_equal(nl["change_score"].to_numpy(), new_returns_list["change_score"].to_numpy()), "precision lost"
assert np.array_equal(hp["change_score"].to_numpy(), holdout_predictions["change_score"].to_numpy()), "precision lost"
assert nl["selected"].iloc[:info_2024["capacity"]].eq(1).all() and nl["selected"].iloc[info_2024["capacity"]:].eq(0).all()

check_rows = []
for name, c in candidates.items():
    rows = hp[hp["run_id"] == c["run_id"]]
    tp = int(((rows.selected == 1) & (rows.actual_change == 1)).sum()); fp = int(((rows.selected == 1) & (rows.actual_change == 0)).sum())
    fn = int(((rows.selected == 0) & (rows.actual_change == 1)).sum()); tn = int(((rows.selected == 0) & (rows.actual_change == 0)).sum())
    logged = mlflow.get_run(c["run_id"]).data.metrics
    assert (tp, fp, fn, tn) == tuple(int(logged[k]) for k in ("tp", "fp", "fn", "tn")), f"{name}: export and run disagree"
    assert np.isclose(logged["precision"], tp / (tp + fp)) and np.isclose(logged["recall"], tp / (tp + fn))
    cut = c["info"]["capacity_cutoff"]
    check_rows.append({"step": f"{name} on 2023 holdout", "run_id": c["run_id"], "batch_size": len(rows),
                       "capacity": c["info"]["capacity"], "capacity_cutoff": cut,
                       "n_above_cutoff": int((rows.change_score > cut).sum()), "n_equal_cutoff": int((rows.change_score == cut).sum()),
                       "n_flagged": int(rows.selected.sum())})
cut = info_2024["capacity_cutoff"]
check_rows.append({"step": f"{CHOSEN} on 2024 new returns", "run_id": chosen["run_id"], "batch_size": len(nl),
                   "capacity": info_2024["capacity"], "capacity_cutoff": cut,
                   "n_above_cutoff": int((nl.change_score > cut).sum()), "n_equal_cutoff": int((nl.change_score == cut).sum()),
                   "n_flagged": int(nl.selected.sum())})
check_table = pd.DataFrame(check_rows)
assert (check_table["n_flagged"] == check_table["capacity"]).all(), "list must hold exactly the capacity"
print("Baseline:"); display(baseline)
print("Check table (counted from the exported files):"); display(check_table)
display(new_returns_list.head(25))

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

# Outcome 5a: explain the return at the top of the 2024 list (rule 8: what moved the score, never a finding).
# The top return is read from the exported list itself, so the explanation matches the file the group gets.
top_return_id = nl.loc[0, "return_id"]
assert nl.loc[0, "selected"] == 1 and nl.loc[0, "change_score"] == nl["change_score"].max()
print(f"Top 2024 return: {top_return_id}, change_score {nl.loc[0, 'change_score']:.5f}, "
      f"chosen candidate {CHOSEN} (run {chosen['run_id']})")

# The chosen candidate, the rows it learned from (2020-2022), and the one return, same columns and order.
explanation = pushes(chosen_model, X_train, X_2024.loc[[top_return_id], X_train.columns])

# Context for the examiner: how this return's values compare with the training years.
explanation["median_2020_22_no_change"] = explanation["feature"].map(evidence["median_no_change_2020_22"])
explanation["median_2020_22_change"] = explanation["feature"].map(evidence["median_change_2020_22"])
explanation["direction"] = np.where(explanation["push"] > 0, "raised the score",
                                    np.where(explanation["push"] < 0, "lowered the score", "no effect"))
display(explanation)

# COMMAND ----------

# DBTITLE 1,Outcome 5b: compare selection rates for groups A and B on 2023
# Outcome 5b: groups A and B (rule 3: synthetic_group is used here only, never as a feature).
# The chosen candidate's final 2023 flags, read from the exported holdout file, joined to each return's group.
groups_2023 = hold_elig[["return_id", "synthetic_group"]]
chosen_rows = (hp[hp["run_id"] == chosen["run_id"]]
               .merge(groups_2023, on="return_id", how="left", validate="one_to_one"))
assert len(chosen_rows) == len(X_hold) and chosen_rows["synthetic_group"].notna().all()
assert chosen_rows["selected"].sum() == chosen["info"]["capacity"]

chosen_rows["selected_change"] = chosen_rows["selected"] * chosen_rows["actual_change"]
group_rates = (chosen_rows.groupby("synthetic_group")
               .agg(eligible=("return_id", "count"), selected=("selected", "sum"),
                    actual_changes=("actual_change", "sum"), selected_changes=("selected_change", "sum"))
               .reset_index())
group_rates["selection_rate"] = group_rates["selected"] / group_rates["eligible"]
# Context only: how often each group's closed exams found a change, and how the flags fared within it.
group_rates["change_rate"] = group_rates["actual_changes"] / group_rates["eligible"]
group_rates["precision_in_group"] = group_rates["selected_changes"] / group_rates["selected"]
group_rates["recall_in_group"] = group_rates["selected_changes"] / group_rates["actual_changes"]
assert group_rates["eligible"].sum() == len(X_hold) and group_rates["selected"].sum() == chosen["info"]["capacity"]

rates = group_rates.set_index("synthetic_group")["selection_rate"]
GROUP_GAP_PP = (rates.max() - rates.min()) * 100
display(group_rates.round(4))
print(f"Selection-rate gap: {GROUP_GAP_PP:.2f} percentage points "
      f"({rates.idxmax()} higher than {rates.idxmin()}). The comparison alone does not show what caused it.")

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