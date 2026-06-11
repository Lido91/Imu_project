#!/usr/bin/env python3
"""Small APDM CSV baseline for binary patient-vs-normal classification.

This script intentionally avoids pandas/sklearn because they are not installed
in the current environment. It uses extracted Walk_trials.csv files only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


LOCAL_DATA_ROOT = Path("/Users/lido/Data/HSC Data")
REMOTE_DATA_ROOT = Path("/data/hwu/HSC Data")
DEFAULT_DATA_ROOT = LOCAL_DATA_ROOT if LOCAL_DATA_ROOT.exists() else REMOTE_DATA_ROOT
DEFAULT_NORMAL_ROOT = DEFAULT_DATA_ROOT / "Yi_BSWAID APDM IMU Files"
DEFAULT_PATIENT_ROOT = DEFAULT_DATA_ROOT / "Yi_CIPN-F APDM IMU Files"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "binary_patient_results"

NON_FEATURE_COLUMNS = {
    "CSV.5 | Subject Group",
    "Subject Public ID",
    "Subject First Name",
    "Subject Last Name",
    "Subject Date of Birth",
    "Record Date/Time",
    "Condition",
    "File Name",
    "Trial Notes",
    "Analysis Log",
    "Analysis Version",
}


@dataclass
class TrialRecord:
    subject_id: str
    source_group: str
    label: int
    condition: str
    condition_group: str
    file_name: str
    csv_path: str
    values: dict[str, float]


def canonical_subject_id(raw: str) -> str:
    match = re.match(r"^(BSNC|CIP)0*(\d+)$", raw)
    if not match:
        return raw
    prefix, num = match.groups()
    return f"{prefix}{int(num):03d}"


def subject_number(subject_id: str) -> int | None:
    match = re.match(r"^(?:BSNC|CIP)0*(\d+)$", subject_id)
    return int(match.group(1)) if match else None


def find_subject_id(path: Path, row: dict[str, str]) -> str | None:
    row_subject = row.get("Subject Public ID", "").strip()
    if row_subject:
        return canonical_subject_id(row_subject)

    match = re.search(r"(BSNC0*\d+|CIP0*\d+)", str(path))
    if match:
        return canonical_subject_id(match.group(1))
    return None


def normalize_condition(condition: str) -> str:
    text = re.sub(r"\s+", " ", condition.strip().lower())
    if "wwht" in text or "horizon" in text:
        return "wwht"
    if "fast" in text:
        return "fast_walk"
    if "normal" in text:
        return "normal_walk"
    return "other_walk"


def parse_float(text: str) -> float:
    stripped = text.strip()
    if not stripped:
        return math.nan
    try:
        return float(stripped)
    except ValueError:
        return math.nan


def iter_walk_csvs(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("Walk_trials.csv")):
        if ".zip" in path.parts:
            continue
        yield path


def selected_subject(subject_id: str, subject_mode: str) -> bool:
    if subject_mode == "all-extracted":
        return True

    num = subject_number(subject_id)
    if num is None:
        return False
    if subject_id.startswith("BSNC"):
        return 27 <= num <= 36
    if subject_id.startswith("CIP"):
        return 1 <= num <= 10
    return False


def load_group(
    root: Path, label: int, source_group: str, subject_mode: str
) -> list[TrialRecord]:
    records: list[TrialRecord] = []
    for csv_path in iter_walk_csvs(root):
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                continue
            feature_names = [
                name for name in reader.fieldnames if name not in NON_FEATURE_COLUMNS
            ]
            for row in reader:
                subject_id = find_subject_id(csv_path, row)
                if not subject_id or not selected_subject(subject_id, subject_mode):
                    continue
                condition = row.get("Condition", "")
                values = {name: parse_float(row.get(name, "")) for name in feature_names}
                records.append(
                    TrialRecord(
                        subject_id=subject_id,
                        source_group=source_group,
                        label=label,
                        condition=condition,
                        condition_group=normalize_condition(condition),
                        file_name=row.get("File Name", ""),
                        csv_path=str(csv_path),
                        values=values,
                    )
                )
    return records


def build_feature_matrix(records: list[TrialRecord]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    all_features = sorted({name for record in records for name in record.values})
    columns: list[str] = []
    arrays: list[list[float]] = []
    for name in all_features:
        col = [record.values.get(name, math.nan) for record in records]
        if any(not math.isnan(value) for value in col):
            columns.append(name)
            arrays.append(col)

    if not arrays:
        raise ValueError("No numeric feature columns were found.")

    matrix = np.array(arrays, dtype=float).T
    labels = np.array([record.label for record in records], dtype=int)
    return matrix, labels, columns


def fit_preprocessor(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    medians = np.nanmedian(x_train, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    filled = np.where(np.isnan(x_train), medians, x_train)
    means = filled.mean(axis=0)
    stds = filled.std(axis=0)
    stds = np.where(stds < 1e-8, 1.0, stds)
    return medians, np.stack([means, stds])


def transform(x: np.ndarray, medians: np.ndarray, stats: np.ndarray) -> np.ndarray:
    means, stds = stats
    filled = np.where(np.isnan(x), medians, x)
    return np.clip((filled - means) / stds, -10.0, 10.0)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic_regression(
    x: np.ndarray,
    y: np.ndarray,
    *,
    learning_rate: float = 0.005,
    epochs: int = 2500,
    l2: float = 0.01,
) -> tuple[np.ndarray, float]:
    n_samples, n_features = x.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0

    counts = np.bincount(y, minlength=2).astype(float)
    if np.any(counts == 0):
        raise ValueError("Training fold has only one class.")
    class_weights = n_samples / (2.0 * counts)
    sample_weights = class_weights[y]

    for _ in range(epochs):
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            logits = x @ weights + bias
        if not np.isfinite(logits).all():
            raise FloatingPointError("Non-finite logistic-regression logits during training.")
        pred = sigmoid(logits)
        error = (pred - y) * sample_weights
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            grad_w = (x.T @ error) / n_samples + l2 * weights
        if not np.isfinite(grad_w).all():
            raise FloatingPointError("Non-finite logistic-regression gradient during training.")
        grad_b = error.mean()
        grad_norm = np.linalg.norm(grad_w)
        if grad_norm > 10.0:
            grad_w = grad_w * (10.0 / grad_norm)
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return weights, bias


def leave_one_subject_out(records: list[TrialRecord], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    subjects = sorted({record.subject_id for record in records})
    probabilities = np.full(len(records), math.nan, dtype=float)

    for subject in subjects:
        test_mask = np.array([record.subject_id == subject for record in records])
        train_mask = ~test_mask
        y_train = y[train_mask]
        if len(set(y_train.tolist())) < 2:
            continue
        medians, stats = fit_preprocessor(x[train_mask])
        x_train = transform(x[train_mask], medians, stats)
        x_test = transform(x[test_mask], medians, stats)
        weights, bias = fit_logistic_regression(x_train, y_train)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            test_logits = x_test @ weights + bias
        if not np.isfinite(test_logits).all():
            raise FloatingPointError(f"Non-finite logits for test subject {subject}.")
        probabilities[test_mask] = sigmoid(test_logits)

    return probabilities


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    return {
        "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
        "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
        "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
    }


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    positives = scores[y_true == 1]
    negatives = scores[y_true == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return None
    wins = 0.0
    total = len(positives) * len(negatives)
    for pos in positives:
        wins += float(np.sum(pos > negatives))
        wins += 0.5 * float(np.sum(pos == negatives))
    return wins / total


def compute_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
    valid = ~np.isnan(probabilities)
    y_eval = y_true[valid]
    p_eval = probabilities[valid]
    y_pred = (p_eval >= 0.5).astype(int)
    counts = confusion_counts(y_eval, y_pred)
    total = max(len(y_eval), 1)
    normal_total = counts["tn"] + counts["fp"]
    patient_total = counts["tp"] + counts["fn"]
    predicted_patient_total = counts["tp"] + counts["fp"]
    specificity = counts["tn"] / normal_total if normal_total else math.nan
    sensitivity = counts["tp"] / patient_total if patient_total else math.nan
    precision = counts["tp"] / predicted_patient_total if predicted_patient_total else math.nan
    f1 = (
        2.0 * precision * sensitivity / (precision + sensitivity)
        if precision + sensitivity > 0
        else math.nan
    )
    balanced_accuracy = np.nanmean([specificity, sensitivity])
    auc = roc_auc(y_eval, p_eval)
    return {
        "num_trials": int(len(y_true)),
        "num_evaluated_trials": int(len(y_eval)),
        "accuracy": float(np.sum(y_eval == y_pred) / total),
        "balanced_accuracy": float(balanced_accuracy),
        "roc_auc": None if auc is None else float(auc),
        "precision_patient": float(precision),
        "recall_patient": float(sensitivity),
        "f1_patient": float(f1),
        "confusion_matrix": counts,
        "specificity_normal_recall": float(specificity),
        "sensitivity_patient_recall": float(sensitivity),
    }


def flatten_metrics_for_wandb(metrics: dict[str, object]) -> dict[str, object]:
    payload = {key: value for key, value in metrics.items() if key != "confusion_matrix"}
    counts = metrics.get("confusion_matrix", {})
    if isinstance(counts, dict):
        payload.update(
            {
                "confusion_tn": counts.get("tn"),
                "confusion_fp": counts.get("fp"),
                "confusion_fn": counts.get("fn"),
                "confusion_tp": counts.get("tp"),
            }
        )
    return payload


def init_wandb(args: argparse.Namespace, config: dict[str, object]):
    if not args.wandb_project:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B logging requested but wandb is not installed. "
            "Install it with: python -m pip install wandb"
        ) from exc
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        config=config,
        tags=args.wandb_tags or None,
        mode=getattr(args, "wandb_mode", "online"),
    )


def write_features(path: Path, features: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature_index", "feature_name"])
        for idx, name in enumerate(features):
            writer.writerow([idx, name])


def write_trial_predictions(
    path: Path, records: list[TrialRecord], probabilities: np.ndarray
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "subject_id",
                "label",
                "true_class",
                "patient_probability",
                "predicted_label",
                "condition",
                "condition_group",
                "file_name",
                "source_group",
                "csv_path",
            ]
        )
        for record, probability in zip(records, probabilities):
            pred = "" if math.isnan(probability) else int(probability >= 0.5)
            writer.writerow(
                [
                    record.subject_id,
                    record.label,
                    "patient" if record.label else "normal",
                    "" if math.isnan(probability) else f"{probability:.8f}",
                    pred,
                    record.condition,
                    record.condition_group,
                    record.file_name,
                    record.source_group,
                    record.csv_path,
                ]
            )


def subject_summary(records: list[TrialRecord], probabilities: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for subject in sorted({record.subject_id for record in records}):
        idx = [i for i, record in enumerate(records) if record.subject_id == subject]
        probs = probabilities[idx]
        valid_probs = probs[~np.isnan(probs)]
        label = records[idx[0]].label
        mean_prob = float(valid_probs.mean()) if len(valid_probs) else math.nan
        rows.append(
            {
                "subject_id": subject,
                "label": label,
                "true_class": "patient" if label else "normal",
                "num_trials": len(idx),
                "num_evaluated_trials": int(len(valid_probs)),
                "mean_patient_probability": None if math.isnan(mean_prob) else mean_prob,
                "predicted_label": None if math.isnan(mean_prob) else int(mean_prob >= 0.5),
            }
        )
    return rows


def write_subject_predictions(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "subject_id",
            "label",
            "true_class",
            "num_trials",
            "num_evaluated_trials",
            "mean_patient_probability",
            "predicted_label",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary(path: Path, metrics: dict[str, object], records: list[TrialRecord]) -> None:
    subjects_by_label: dict[int, set[str]] = {0: set(), 1: set()}
    for record in records:
        subjects_by_label[record.label].add(record.subject_id)

    lines = [
        "# Binary Patient Classifier Run Summary",
        "",
        "This is a technical proof of concept, not a clinically validated model.",
        "",
        "## Data",
        "",
        f"- Normal subjects: {len(subjects_by_label[0])}",
        f"- Patient subjects: {len(subjects_by_label[1])}",
        f"- Trial samples: {len(records)}",
        "- Input files: extracted `Walk_trials.csv` only",
        "- Raw `.h5` files: not used",
        "",
        "## Metrics",
        "",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- Balanced accuracy: {metrics['balanced_accuracy']:.4f}",
        f"- ROC-AUC: {metrics['roc_auc']}",
        f"- Patient precision: {metrics['precision_patient']:.4f}",
        f"- Patient recall: {metrics['recall_patient']:.4f}",
        f"- Patient F1-score: {metrics['f1_patient']:.4f}",
        f"- Confusion matrix: {metrics['confusion_matrix']}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    records = []
    records.extend(
        load_group(
            args.normal_root,
            label=0,
            source_group="normal",
            subject_mode=args.subject_mode,
        )
    )
    records.extend(
        load_group(
            args.patient_root,
            label=1,
            source_group="patient",
            subject_mode=args.subject_mode,
        )
    )
    records.sort(key=lambda r: (r.subject_id, r.file_name, r.csv_path))

    if not records:
        raise ValueError("No records found for the selected subject subset.")

    subjects_by_label: dict[int, set[str]] = {0: set(), 1: set()}
    for record in records:
        subjects_by_label[record.label].add(record.subject_id)

    if len(subjects_by_label[0]) < args.min_subjects_per_class:
        raise ValueError(f"Too few normal subjects: {len(subjects_by_label[0])}")
    if len(subjects_by_label[1]) < args.min_subjects_per_class:
        raise ValueError(f"Too few patient subjects: {len(subjects_by_label[1])}")

    x, y, features = build_feature_matrix(records)
    wandb_run = init_wandb(
        args,
        {
            "baseline": "csv_features",
            "subject_mode": args.subject_mode,
            "normal_root": str(args.normal_root),
            "patient_root": str(args.patient_root),
            "output_dir": str(args.output_dir),
            "min_subjects_per_class": args.min_subjects_per_class,
            "num_trials": len(records),
            "num_features": len(features),
            "normal_subject_count": len(subjects_by_label[0]),
            "patient_subject_count": len(subjects_by_label[1]),
        },
    )
    probabilities = leave_one_subject_out(records, x, y)
    metrics = compute_metrics(y, probabilities)
    metrics["num_features"] = len(features)
    metrics["subject_mode"] = args.subject_mode
    metrics["normal_subjects"] = sorted(subjects_by_label[0])
    metrics["patient_subjects"] = sorted(subjects_by_label[1])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_features(args.output_dir / "features_used.csv", features)
    write_trial_predictions(args.output_dir / "trial_predictions.csv", records, probabilities)
    write_subject_predictions(
        args.output_dir / "subject_predictions.csv", subject_summary(records, probabilities)
    )
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    write_summary(args.output_dir / "run_summary.md", metrics, records)
    if wandb_run is not None:
        wandb_run.log(flatten_metrics_for_wandb(metrics))
        wandb_run.finish()
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/evaluate a small patient-vs-normal APDM CSV baseline."
    )
    parser.add_argument("--normal-root", type=Path, default=DEFAULT_NORMAL_ROOT)
    parser.add_argument("--patient-root", type=Path, default=DEFAULT_PATIENT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--subject-mode",
        choices=["small", "all-extracted"],
        default="small",
        help="Use the original small subset or every extracted subject found.",
    )
    parser.add_argument("--min-subjects-per-class", type=int, default=5)
    parser.add_argument(
        "--wandb-project",
        default=None,
        help="Enable W&B logging by setting the project name.",
    )
    parser.add_argument("--wandb-entity", default=None, help="Optional W&B entity/team.")
    parser.add_argument("--wandb-run-name", default=None, help="Optional W&B run name.")
    parser.add_argument(
        "--wandb-tags",
        nargs="*",
        default=None,
        help="Optional W&B tags, separated by spaces.",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online",
        help="W&B mode to use when --wandb-project is set.",
    )
    return parser.parse_args()


def main() -> None:
    metrics = run(parse_args())
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
