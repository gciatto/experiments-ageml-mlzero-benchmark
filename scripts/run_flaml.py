#!/usr/bin/env python3
"""FLAML baseline under the AGE-ML evaluation protocol (hamlet_cv, ageml-evaluation-v3).

For each of the nine datasets and each of five repetitions, FLAML searches for the best
model within at most 30 iterations (trials) and one hour, using the same ten fixed
cross-validation folds as AGE-ML and MLZero, with seed 42 + (repetition - 1), i.e. 42-46.
The selection metric is balanced accuracy for classification and RMSE for regression.

Inputs (read-only), from this repository:
    artifacts/datasets-cv/<dataset>/<id>/data.csv.gz           exact AGE-ML exported CSV
    artifacts/datasets-cv/<dataset>/<id>/cv_contract.json[.gz] the ten folds of AGE-ML
The contract's folds and split identity are identical to those in
age-ml/experiments/results/<campaign>/splits/<dataset>.json.

Protocol:
  * folds: the contract's ten train/validation partitions, passed to FLAML as a splitter
    object (no shuffling, no augmentation, no subsampling), so every trial is a full
    ten-fold evaluation on the AGE-ML folds;
  * budget: max_iter = 30 trials and time_budget = 3600 s per run; a run whose search
    exceeds the budget (plus a 30 s grace, as for MLZero) has no eligible model;
  * seed: 42 + (repetition - 1), i.e. 42, 43, 44, 45, 46 (FLAML seed, Python and NumPy), so that the
    repetitions measure the variability of FLAML's search (AGE-ML and MLZero use 42 in every repetition);
  * data: passed as they are (FLAML's own data transformer handles types);
  * score: after the search, the selected configuration is re-fitted on each fold's
    training rows (FLAML's data transformer fitted on those rows only) and scored on the
    fold's validation rows, exactly as in evaluate_cv.py; the reported score is the mean
    over the ten folds (selection score; there is no independent test set).
    FLAML's own best cross-validated score is recorded for comparison.

Outputs (default: artifacts/campaigns/flaml-hamlet-cv-s42-46-1h-30it/):
    runs/<dataset>/rep-<r>/record.json   one record per run (resumable: existing records are skipped)
    runs/<dataset>/rep-<r>/flaml.log     FLAML trial log (one line per trial)
    report/flaml_runs.csv                one row per run
    report/summary.csv                   per dataset: eligible runs, mean +- sd (and nRMSE for regression)

Requirements: Python >= 3.10, pip install "flaml[automl]==2.8.0" pandas scikit-learn

Usage (from the repository root):
    python scripts/run_flaml.py                         # all 9 datasets x 5 repetitions
    python scripts/run_flaml.py --datasets wilt adult   # a subset
    python scripts/run_flaml.py --report-only           # rebuild the report from existing records
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import platform
import random
import statistics as st
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, mean_squared_error

DATASETS = ["wilt", "texture", "madelon", "har", "adult", "mnist_784",
            "california_housing", "ames_housing", "auto_mpg"]
REPETITIONS = [1, 2, 3, 4, 5]
SEED = 42
MAX_ITER = 30
TIME_BUDGET = 3600
GRACE = 30
ESTIMATORS = {
    "classification": ["lgbm", "rf", "xgboost", "extra_tree", "xgb_limitdepth", "lrl1"],
    "regression": ["lgbm", "rf", "xgboost", "extra_tree", "xgb_limitdepth"],
}


# --------------------------------------------------------------------------- data
def load_dataset(root, dataset):
    folder = next((root / "artifacts" / "datasets-cv" / dataset).iterdir())
    contract_path = next(p for p in folder.iterdir() if p.name.startswith("cv_contract.json"))
    raw = contract_path.read_bytes()
    contract = json.loads(gzip.decompress(raw) if contract_path.suffix == ".gz" else raw)
    data = gzip.decompress((folder / "data.csv.gz").read_bytes())
    if hashlib.sha256(data).hexdigest() != contract["source_sha256"]:
        raise ValueError(f"{dataset}: CSV checksum mismatch")
    frame = pd.read_csv(io.BytesIO(data))
    if len(frame) != contract["source_row_count"] or len(contract["cv_folds"]) != 10:
        raise ValueError(f"{dataset}: unexpected contract")
    return frame, contract


class ContractSplit:
    """The contract's ten folds as a scikit-learn splitter (order preserved, no shuffling)."""

    shuffle = False  # read by FLAML: keep the training rows in the contract's order

    def __init__(self, folds):
        self.folds = [(np.asarray(f["train"]), np.asarray(f["validation"])) for f in folds]

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(self.folds)

    def split(self, X=None, y=None, groups=None):
        yield from self.folds


def fold_score(task, y_true, y_pred):
    if task == "classification":
        return float(balanced_accuracy_score(y_true, y_pred))
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def balanced_accuracy_loss(X_val, y_val, estimator, labels, X_train, y_train, *args, **kwargs):
    """FLAML custom metric: 1 - balanced accuracy (FLAML minimises)."""
    score = balanced_accuracy_score(y_val, estimator.predict(X_val))
    return 1 - score, {"balanced_accuracy": score}


def rmse_of_mean_predictor(frame, contract):
    """Ten-fold RMSE of predicting the training-fold mean (for nRMSE)."""
    y = frame[contract["target_column"]].to_numpy(dtype=float)
    return float(np.mean([math.sqrt(np.mean((y[f["validation"]] - y[f["train"]].mean()) ** 2))
                          for f in contract["cv_folds"]]))


# --------------------------------------------------------------------------- one run
def seed_of(repetition):
    return SEED + repetition - 1


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def refit_cv(automl, frame, contract, n_jobs, seed):
    """Ten-fold score of the selected configuration on the contract's folds (fold-safe preprocessing)."""
    from flaml.automl.data import DataTransformer

    task, target = contract["task"], contract["target_column"]
    learner = automl._state.learner_classes[automl.best_estimator]
    config = {k: v for k, v in automl.best_config.items() if k != "FLAML_sample_size"}
    scores = []
    for fold in contract["cv_folds"]:
        seed_everything(seed)
        train, validation = frame.iloc[fold["train"]], frame.iloc[fold["validation"]]
        transformer = DataTransformer()
        X_train, y_train = transformer.fit_transform(train.drop(columns=[target]), train[target], task)
        model = learner(task=task, n_jobs=n_jobs, **config)
        model.fit(X_train, y_train)
        prediction = np.asarray(model.predict(transformer.transform(validation.drop(columns=[target]))))
        if task == "classification" and transformer.label_transformer is not None:
            prediction = transformer.label_transformer.inverse_transform(prediction)
        score = fold_score(task, validation[target], prediction)
        if not math.isfinite(score):
            raise ValueError("non-finite fold score")
        scores.append(score)
    return scores


def run_one(root, out, dataset, repetition, args):
    from flaml import AutoML
    import flaml

    run_dir = out / "runs" / dataset / f"rep-{repetition}"
    record_path = run_dir / "record.json"
    if record_path.exists() and not args.force:
        return json.loads(record_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    frame, contract = load_dataset(root, dataset)
    task, target = contract["task"], contract["target_column"]
    record = {
        "system": "flaml", "flaml_version": flaml.__version__, "python": platform.python_version(),
        "dataset": dataset, "repetition": repetition, "task": task,
        "protocol": f"{contract['protocol_version']}/{contract['evaluation_protocol']}",
        "split_identity": contract["split_identity"], "source_sha256": contract["source_sha256"],
        "seed": seed_of(repetition), "max_iter": args.max_iter, "time_budget_s": args.time_budget,
        "metric": "balanced_accuracy" if task == "classification" else "rmse",
        "estimator_list": ESTIMATORS[task], "n_jobs": args.n_jobs,
        "score_role": "selection_cv_not_independent_test",
    }
    seed_everything(seed_of(repetition))
    automl = AutoML()
    start = time.monotonic()
    try:
        automl.fit(
            X_train=frame.drop(columns=[target]), y_train=frame[target],
            task=task,
            metric=balanced_accuracy_loss if task == "classification" else "rmse",
            eval_method="cv", n_splits=10, split_type=ContractSplit(contract["cv_folds"]),
            max_iter=args.max_iter, time_budget=args.time_budget,
            estimator_list=ESTIMATORS[task],
            seed=seed_of(repetition), n_jobs=args.n_jobs, n_concurrent_trials=1,
            sample=False, auto_augment=False, retrain_full=False, early_stop=False,
            log_file_name=str(run_dir / "flaml.log"), log_type="all", verbose=0,
        )
        search_wall = time.monotonic() - start
        trials = [t for t in (json.loads(line) for line in (run_dir / "flaml.log").read_text().splitlines() if line.strip()) if "learner" in t]
        record.update(search_wall_s=search_wall, n_trials=len(trials),
                      n_successful_trials=sum(math.isfinite(t.get("validation_loss", float("inf"))) for t in trials),
                      learners_tried=sorted({t["learner"] for t in trials}))
        if automl.best_estimator is None:
            record.update(status="no_model", termination_reason="no successful trial")
        elif search_wall > args.time_budget + GRACE:
            record.update(status="over_budget", termination_reason="search exceeded the time budget")
        else:
            flaml_best = 1 - automl.best_loss if task == "classification" else automl.best_loss
            record.update(best_estimator=automl.best_estimator,
                          best_config=json.loads(json.dumps(automl.best_config, default=str)),
                          flaml_best_cv_score=float(flaml_best))
            t0 = time.monotonic()
            scores = refit_cv(automl, frame, contract, args.n_jobs, seed_of(repetition))
            record.update(status="completed", termination_reason="max_iter or time budget",
                          cv_fold_scores=scores, cv_score=float(np.mean(scores)),
                          refit_wall_s=time.monotonic() - t0)
    except Exception as error:  # a failed run has no eligible model
        record.update(status="failed", termination_reason=repr(error), traceback=traceback.format_exc(),
                      search_wall_s=time.monotonic() - start)
    record["finished_at"] = time.time()
    record_path.write_text(json.dumps(record, indent=1, sort_keys=True, default=str))
    return record


# --------------------------------------------------------------------------- report
def write_report(root, out, datasets):
    rows, summary = [], []
    for dataset in datasets:
        frame, contract = load_dataset(root, dataset)
        rmse0 = rmse_of_mean_predictor(frame, contract) if contract["task"] == "regression" else None
        scores = []
        for repetition in REPETITIONS:
            path = out / "runs" / dataset / f"rep-{repetition}" / "record.json"
            if not path.exists():
                continue
            r = json.loads(path.read_text())
            rows.append({k: r.get(k) for k in ("dataset", "repetition", "status", "termination_reason", "cv_score",
                                                "flaml_best_cv_score", "best_estimator", "n_trials",
                                                "search_wall_s", "refit_wall_s")}
                        | {"cv_fold_scores": json.dumps(r.get("cv_fold_scores"))})
            if r.get("status") == "completed":
                scores.append(r["cv_score"])
        entry = {"dataset": dataset, "task": contract["task"], "eligible_runs": len(scores),
                 "mean": st.mean(scores) if scores else None,
                 "sd": st.stdev(scores) if len(scores) > 1 else (0.0 if scores else None)}
        if rmse0:
            entry |= {"rmse0": rmse0,
                      "nrmse_mean": entry["mean"] / rmse0 if scores else None,
                      "nrmse_sd": entry["sd"] / rmse0 if scores else None}
        summary.append(entry)
    (out / "report").mkdir(parents=True, exist_ok=True)
    for name, table in (("flaml_runs.csv", rows), ("summary.csv", summary)):
        if table:
            fields = sorted({k for row in table for k in row}, key=lambda k: list(table[0]).index(k)
                            if k in table[0] else 99)
            with open(out / "report" / name, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(table)
    for e in summary:
        if e["mean"] is None:
            print(f"{e['dataset']:20s} no eligible run")
        elif e["task"] == "regression":
            print(f"{e['dataset']:20s} nRMSE {e['nrmse_mean']:.4f} +- {e['nrmse_sd']:.4f} ({e['eligible_runs']}/5)")
        else:
            print(f"{e['dataset']:20s} BA    {e['mean']:.4f} +- {e['sd']:.4f} ({e['eligible_runs']}/5)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="repository root")
    p.add_argument("--out", type=Path, default=None, help="campaign folder")
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument("--repetitions", nargs="+", type=int, default=REPETITIONS)
    p.add_argument("--max-iter", type=int, default=MAX_ITER)
    p.add_argument("--time-budget", type=int, default=TIME_BUDGET)
    p.add_argument("--n-jobs", type=int, default=16)
    p.add_argument("--force", action="store_true", help="re-run runs that already have a record")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    out = args.out or args.root / "artifacts" / "campaigns" / "flaml-hamlet-cv-s42-46-1h-30it"
    if not args.report_only:
        for dataset in args.datasets:
            for repetition in args.repetitions:
                r = run_one(args.root, out, dataset, repetition, args)
                print(f"{dataset} rep-{repetition}: {r['status']} {r.get('cv_score', '')} "
                      f"({r.get('n_trials', '?')} trials, {r.get('search_wall_s', 0):.0f} s)", flush=True)
    write_report(args.root, out, args.datasets)


if __name__ == "__main__":
    sys.exit(main())
