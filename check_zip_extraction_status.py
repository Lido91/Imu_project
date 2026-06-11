#!/usr/bin/env python3
"""Report whether APDM zip archives appear to have been extracted."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path


LOCAL_DATA_ROOT = Path("/Users/lido/Data/HSC Data")
REMOTE_DATA_ROOT = Path("/data/hwu/HSC Data")
DEFAULT_DATA_ROOT = LOCAL_DATA_ROOT if LOCAL_DATA_ROOT.exists() else REMOTE_DATA_ROOT


def iter_archives(root: Path) -> list[Path]:
    if root.is_file():
        if root.suffix.lower() != ".zip":
            raise ValueError(f"Not a zip archive: {root}")
        return [root]
    return sorted(path for path in root.rglob("*.zip") if path.is_file())


def safe_members(archive: Path) -> list[str]:
    with zipfile.ZipFile(archive) as zf:
        members: list[str] = []
        for info in zf.infolist():
            if info.is_dir() or not info.filename:
                continue
            member = Path(info.filename)
            if member.is_absolute() or ".." in member.parts:
                continue
            members.append(info.filename)
        return members


def matching_existing_paths(archive: Path, members: list[str]) -> tuple[str, int, int]:
    destination = archive.parent
    stem_dir = destination / archive.stem
    stem_match_count = 0
    direct_match_count = 0

    for member in members:
        if (destination / member).exists():
            direct_match_count += 1
        if (stem_dir / member).exists():
            stem_match_count += 1

    if members and direct_match_count == len(members):
        return "extracted_direct", direct_match_count, len(members)
    if members and stem_match_count == len(members):
        return "extracted_stem_dir", stem_match_count, len(members)

    best_count = max(direct_match_count, stem_match_count)
    if best_count > 0:
        return "partially_extracted", best_count, len(members)
    return "not_extracted", 0, len(members)


def check_archive(archive: Path) -> dict[str, object]:
    row: dict[str, object] = {
        "archive": str(archive),
        "archive_exists": archive.exists(),
        "valid_zip": False,
        "status": "",
        "matched_members": 0,
        "total_members": 0,
        "notes": "",
    }
    if not archive.exists():
        row["status"] = "missing_archive"
        return row
    if not zipfile.is_zipfile(archive):
        row["status"] = "invalid_zip"
        row["notes"] = "zipfile.is_zipfile returned False"
        return row

    row["valid_zip"] = True
    try:
        members = safe_members(archive)
    except zipfile.BadZipFile as exc:
        row["status"] = "bad_zip"
        row["notes"] = str(exc)
        return row

    if not members:
        row["status"] = "empty_zip"
        return row

    status, matched, total = matching_existing_paths(archive, members)
    row["status"] = status
    row["matched_members"] = matched
    row["total_members"] = total
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check APDM zip extraction status.")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Dataset roots or individual .zip files. Defaults to the APDM dataset root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("zip_extraction_status"),
        help="Directory for extraction-status reports.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archives: list[Path] = []
    for root in args.paths or [DEFAULT_DATA_ROOT]:
        archives.extend(iter_archives(root))

    unique_archives = sorted({archive.resolve() for archive in archives})
    rows = [check_archive(archive) for archive in unique_archives]

    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row["status"])
        status_counts[status] = status_counts.get(status, 0) + 1

    summary = {
        "num_archives": len(rows),
        "status_counts": status_counts,
        "num_not_fully_extracted": sum(
            1
            for row in rows
            if row["status"] not in {"extracted_direct", "extracted_stem_dir"}
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "zip_extraction_status_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["archive"])
        writer.writeheader()
        writer.writerows(rows)

    summary_path = args.output_dir / "zip_extraction_status_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote: {report_path}")
    print(f"wrote: {summary_path}")


if __name__ == "__main__":
    main()
