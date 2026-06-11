#!/usr/bin/env python3
"""Build trial-index CSVs for APDM raw-IMU walking experiments.

The raw deep-learning script consumes this index format:
subject_id,label,true_class,condition,condition_group,file_name,csv_path,h5_path

This builder supports:
- small: same subset as the first proof-of-concept
- all-extracted: every extracted Walk_trials.csv row with an existing raw H5

It does not unzip archives.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_DATA_ROOT = Path("/Users/lido/Data/HSC Data")
REMOTE_DATA_ROOT = Path("/data/hwu/HSC Data")
DEFAULT_DATA_ROOT = LOCAL_DATA_ROOT if LOCAL_DATA_ROOT.exists() else REMOTE_DATA_ROOT
DEFAULT_NORMAL_ROOT = DEFAULT_DATA_ROOT / "Yi_BSWAID APDM IMU Files"
DEFAULT_PATIENT_ROOT = DEFAULT_DATA_ROOT / "Yi_CIPN-F APDM IMU Files"
DEFAULT_OUTPUT = SCRIPT_DIR / "trial_index_all_extracted.csv"


@dataclass(frozen=True)
class IndexedTrial:
    subject_id: str
    label: int
    true_class: str
    condition: str
    condition_group: str
    file_name: str
    csv_path: Path
    h5_path: Path


def canonical_subject_id(raw: str) -> str:
    match = re.match(r"^(BSNC|CIP)0*(\d+)$", raw.strip())
    if not match:
        return raw.strip()
    prefix, number = match.groups()
    return f"{prefix}{int(number):03d}"


def subject_number(subject_id: str) -> int | None:
    match = re.match(r"^(?:BSNC|CIP)0*(\d+)$", subject_id)
    return int(match.group(1)) if match else None


def normalize_condition(condition: str) -> str:
    text = re.sub(r"\s+", " ", condition.strip().lower())
    if "wwht" in text or "horizon" in text:
        return "wwht"
    if "fast" in text:
        return "fast_walk"
    if "normal" in text:
        return "normal_walk"
    return "other_walk"


def subject_from_path_or_row(path: Path, row: dict[str, str]) -> str | None:
    row_subject = row.get("Subject Public ID", "").strip()
    if row_subject:
        return canonical_subject_id(row_subject)
    match = re.search(r"(BSNC0*\d+|CIP0*\d+)", str(path))
    if match:
        return canonical_subject_id(match.group(1))
    return None


def is_small_subject(subject_id: str) -> bool:
    number = subject_number(subject_id)
    if number is None:
        return False
    if subject_id.startswith("BSNC"):
        return 27 <= number <= 36
    if subject_id.startswith("CIP"):
        return 1 <= number <= 10
    return False


def find_h5_for_trial(csv_path: Path, file_name: str) -> Path | None:
    if not file_name:
        return None
    for parent in [csv_path.parent, *csv_path.parents]:
        candidate = parent / "rawData" / file_name
        if candidate.exists():
            return candidate
    return None


def iter_walk_trial_csvs(root: Path):
    for path in sorted(root.rglob("Walk_trials.csv")):
        if ".zip" in path.parts:
            continue
        yield path


def load_trials_for_group(root: Path, label: int, true_class: str, mode: str) -> list[IndexedTrial]:
    rows: list[IndexedTrial] = []
    for csv_path in iter_walk_trial_csvs(root):
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                subject_id = subject_from_path_or_row(csv_path, row)
                if not subject_id:
                    continue
                if mode == "small" and not is_small_subject(subject_id):
                    continue
                file_name = row.get("File Name", "").strip()
                h5_path = find_h5_for_trial(csv_path, file_name)
                if h5_path is None:
                    continue
                condition = row.get("Condition", "")
                rows.append(
                    IndexedTrial(
                        subject_id=subject_id,
                        label=label,
                        true_class=true_class,
                        condition=condition,
                        condition_group=normalize_condition(condition),
                        file_name=file_name,
                        csv_path=csv_path,
                        h5_path=h5_path,
                    )
                )
    return rows


def dedupe_trials(trials: list[IndexedTrial]) -> list[IndexedTrial]:
    seen: set[Path] = set()
    out: list[IndexedTrial] = []
    for trial in sorted(trials, key=lambda t: (t.subject_id, str(t.h5_path), str(t.csv_path))):
        resolved = trial.h5_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append(trial)
    return out


def write_index(path: Path, trials: list[IndexedTrial]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "subject_id",
                "label",
                "true_class",
                "condition",
                "condition_group",
                "file_name",
                "csv_path",
                "h5_path",
            ]
        )
        for trial in trials:
            writer.writerow(
                [
                    trial.subject_id,
                    trial.label,
                    trial.true_class,
                    trial.condition,
                    trial.condition_group,
                    trial.file_name,
                    trial.csv_path,
                    trial.h5_path,
                ]
            )


def print_summary(trials: list[IndexedTrial]) -> None:
    by_label = {0: set(), 1: set()}
    trial_counts = {0: 0, 1: 0}
    for trial in trials:
        by_label[trial.label].add(trial.subject_id)
        trial_counts[trial.label] += 1
    print("trial index summary")
    print(f"normal subjects: {len(by_label[0])}, trials: {trial_counts[0]}")
    print(f"patient subjects: {len(by_label[1])}, trials: {trial_counts[1]}")
    print(f"total subjects: {len(by_label[0] | by_label[1])}, trials: {len(trials)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build APDM walking-trial indexes.")
    parser.add_argument("--normal-root", type=Path, default=DEFAULT_NORMAL_ROOT)
    parser.add_argument("--patient-root", type=Path, default=DEFAULT_PATIENT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mode", choices=["small", "all-extracted"], default="all-extracted")
    parser.add_argument(
        "--allow-duplicate-h5",
        action="store_true",
        help="Keep duplicate rows that point to the same raw H5 file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trials = []
    trials.extend(load_trials_for_group(args.normal_root, label=0, true_class="normal", mode=args.mode))
    trials.extend(load_trials_for_group(args.patient_root, label=1, true_class="patient", mode=args.mode))
    if not args.allow_duplicate_h5:
        trials = dedupe_trials(trials)
    write_index(args.output, trials)
    print(f"wrote: {args.output}")
    print_summary(trials)


if __name__ == "__main__":
    main()
