#!/usr/bin/env python3
"""Check missing or suspicious raw IMU data for indexed walking trials."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import h5py


SENSOR_ORDER = [
    "LEFT_FOOT",
    "RIGHT_FOOT",
    "LUMBAR",
    "STERNUM",
    "LEFT_WRIST",
    "RIGHT_WRIST",
]
SIGNAL_NAMES = ["Accelerometer", "Gyroscope"]


def decode_attr(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    if hasattr(value, "decode"):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def sensor_label(sensor_group: h5py.Group) -> str | None:
    config = sensor_group.get("Configuration")
    if config is None:
        return None
    raw = config.attrs.get("Label 1") or config.attrs.get("Label 0")
    if raw is None:
        return None
    label = decode_attr(raw).strip().upper().replace(" ", "_")
    return label or None


def check_trial(row: dict[str, str], min_duration_sec: float) -> dict[str, object]:
    h5_path = Path(row["h5_path"])
    out: dict[str, object] = {
        "subject_id": row["subject_id"],
        "true_class": row["true_class"],
        "condition": row["condition"],
        "condition_group": row["condition_group"],
        "file_name": row["file_name"],
        "h5_path": str(h5_path),
        "h5_exists": h5_path.exists(),
        "status": "ok",
        "missing_sensors": "",
        "missing_signals": "",
        "sample_rate_values": "",
        "mean_samples": "",
        "estimated_duration_sec": "",
        "nan_values": 0,
        "inf_values": 0,
        "too_short": False,
        "notes": "",
    }
    if not h5_path.exists():
        out["status"] = "missing_h5"
        out["notes"] = "H5 file does not exist"
        return out

    try:
        with h5py.File(h5_path, "r") as handle:
            if "Sensors" not in handle:
                out["status"] = "missing_sensors_group"
                out["notes"] = "No Sensors group in H5 file"
                return out

            sensor_groups: dict[str, h5py.Group] = {}
            sample_rates: list[int] = []
            sample_lengths: list[int] = []
            missing_signals: list[str] = []

            for sensor_id in handle["Sensors"]:
                group = handle["Sensors"][sensor_id]
                label = sensor_label(group)
                if label in SENSOR_ORDER:
                    sensor_groups[label] = group
                    config = group.get("Configuration")
                    if config is not None and "Sample Rate" in config.attrs:
                        sample_rates.append(int(config.attrs["Sample Rate"]))

            missing_sensors = [sensor for sensor in SENSOR_ORDER if sensor not in sensor_groups]

            for sensor in SENSOR_ORDER:
                group = sensor_groups.get(sensor)
                if group is None:
                    continue
                for signal in SIGNAL_NAMES:
                    if signal not in group:
                        missing_signals.append(f"{sensor}:{signal}")
                        continue
                    data = group[signal]
                    if len(data.shape) == 0 or data.shape[0] == 0:
                        missing_signals.append(f"{sensor}:{signal}:empty")
                        continue
                    values = data[:]
                    out["nan_values"] = int(out["nan_values"]) + int((values != values).sum())
                    out["inf_values"] = int(out["inf_values"]) + int(
                        ((values == float("inf")) | (values == float("-inf"))).sum()
                    )
                    sample_lengths.append(int(data.shape[0]))
                    if len(data.shape) < 2 or data.shape[1] < 3:
                        missing_signals.append(f"{sensor}:{signal}:less_than_3_axes")

            mean_samples = statistics.mean(sample_lengths) if sample_lengths else 0.0
            sample_rate = statistics.mode(sample_rates) if sample_rates else 128
            duration_sec = mean_samples / sample_rate if sample_rate else 0.0

            out["missing_sensors"] = ";".join(missing_sensors)
            out["missing_signals"] = ";".join(missing_signals)
            out["sample_rate_values"] = ";".join(str(rate) for rate in sorted(set(sample_rates)))
            out["mean_samples"] = round(mean_samples, 2)
            out["estimated_duration_sec"] = round(duration_sec, 4)
            out["too_short"] = duration_sec < min_duration_sec

            issues = []
            if missing_sensors:
                issues.append("missing_sensor")
            if missing_signals:
                issues.append("missing_signal")
            if not sample_lengths:
                issues.append("no_signal_samples")
            if duration_sec < min_duration_sec:
                issues.append("too_short")
            if len(set(sample_rates)) > 1:
                issues.append("mixed_sample_rates")
            if int(out["nan_values"]) > 0:
                issues.append("nan_values")
            if int(out["inf_values"]) > 0:
                issues.append("inf_values")

            out["status"] = "ok" if not issues else ",".join(issues)
            return out
    except OSError as exc:
        out["status"] = "h5_read_error"
        out["notes"] = str(exc)
        return out


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    status_counts: dict[str, int] = {}
    for row in rows:
        for status in str(row["status"]).split(","):
            status_counts[status] = status_counts.get(status, 0) + 1

    durations = [
        float(row["estimated_duration_sec"])
        for row in rows
        if row["estimated_duration_sec"] not in ("", None)
    ]
    return {
        "num_trials": len(rows),
        "status_counts": status_counts,
        "num_trials_with_any_issue": sum(1 for row in rows if row["status"] != "ok"),
        "total_nan_values": sum(int(row["nan_values"]) for row in rows),
        "total_inf_values": sum(int(row["inf_values"]) for row in rows),
        "num_trials_with_nan": sum(1 for row in rows if int(row["nan_values"]) > 0),
        "num_trials_with_inf": sum(1 for row in rows if int(row["inf_values"]) > 0),
        "duration_sec_mean": statistics.mean(durations) if durations else None,
        "duration_sec_median": statistics.median(durations) if durations else None,
        "duration_sec_min": min(durations) if durations else None,
        "duration_sec_max": max(durations) if durations else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check raw IMU missing data.")
    parser.add_argument("--trial-index", type=Path, default=Path("trial_index_all_extracted.csv"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("raw_imu_data_quality"),
        help="Directory for missing-data report outputs.",
    )
    parser.add_argument(
        "--min-duration-sec",
        type=float,
        default=10.0,
        help="Trials shorter than this are flagged as suspicious.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.trial_index.open(newline="", encoding="utf-8") as handle:
        index_rows = list(csv.DictReader(handle))

    report_rows = [check_trial(row, args.min_duration_sec) for row in index_rows]
    summary = summarize(report_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "raw_imu_missing_data_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)

    summary_path = args.output_dir / "raw_imu_missing_data_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote: {report_path}")
    print(f"wrote: {summary_path}")


if __name__ == "__main__":
    main()
