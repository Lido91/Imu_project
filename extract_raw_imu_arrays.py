#!/usr/bin/env python3
"""Extract APDM raw IMU HDF5 trials into NumPy arrays.

Outputs:
  imu.npy: [num_trials, channels, time]
  gt.npy:  [num_trials]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from raw_imu_deep_classifier import (
    DEFAULT_ARRAY_DIR,
    DEFAULT_TRIAL_INDEX,
    load_sequences,
    load_trial_index,
    write_array_data,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract raw IMU arrays from APDM HDF5 files.")
    parser.add_argument("--trial-index", type=Path, default=DEFAULT_TRIAL_INDEX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARRAY_DIR)
    parser.add_argument("--target-len", type=int, default=512)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing imu.npy and gt.npy in the output directory.",
    )
    return parser.parse_args()


def write_label_summary(output_dir: Path, y: np.ndarray) -> None:
    counts = {
        "normal_0": int(np.sum(y == 0)),
        "patient_1": int(np.sum(y == 1)),
        "total": int(len(y)),
    }
    with (output_dir / "label_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(counts, handle, indent=2, sort_keys=True)


def main() -> None:
    args = parse_args()
    imu_path = args.output_dir / "imu.npy"
    gt_path = args.output_dir / "gt.npy"
    if not args.overwrite and (imu_path.exists() or gt_path.exists()):
        raise FileExistsError(
            f"{args.output_dir} already contains imu.npy or gt.npy. "
            "Pass --overwrite to replace them."
        )

    trials = load_trial_index(args.trial_index)
    x, channel_names = load_sequences(trials, args.target_len)
    y = np.array([trial.label for trial in trials], dtype=np.int64)
    write_array_data(args.output_dir, trials, x, y, channel_names, args.target_len)
    write_label_summary(args.output_dir, y)

    with (args.output_dir / "source.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["trial_index", "target_len"])
        writer.writerow([args.trial_index, args.target_len])

    print(f"wrote {imu_path} shape={x.shape}")
    print(f"wrote {gt_path} shape={y.shape}")


if __name__ == "__main__":
    main()
