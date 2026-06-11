#!/usr/bin/env python3
"""Extract zip archives under the APDM dataset roots.

By default this scans the same local/remote dataset roots used by
build_walk_trial_index.py and extracts each .zip next to the archive.
Use --dry-run first to preview what will be extracted.
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path


LOCAL_DATA_ROOT = Path("/Users/lido/Data/HSC Data")
REMOTE_DATA_ROOT = Path("/data/hwu/HSC Data")
DEFAULT_DATA_ROOT = LOCAL_DATA_ROOT if LOCAL_DATA_ROOT.exists() else REMOTE_DATA_ROOT


@dataclass(frozen=True)
class ExtractResult:
    archive: Path
    destination: Path
    extracted: bool
    reason: str


def is_safe_zip_member(name: str) -> bool:
    path = Path(name)
    return not path.is_absolute() and ".." not in path.parts


def iter_archives(root: Path) -> list[Path]:
    if root.is_file():
        if root.suffix.lower() != ".zip":
            raise ValueError(f"Not a zip archive: {root}")
        return [root]
    return sorted(path for path in root.rglob("*.zip") if path.is_file())


def archive_has_existing_output(archive: Path, destination: Path) -> bool:
    if (destination / archive.stem).exists():
        return True

    with zipfile.ZipFile(archive) as zf:
        members = [info.filename for info in zf.infolist() if info.filename and not info.is_dir()]
        if not members:
            return False
        return all((destination / member).exists() for member in members)


def extract_archive(
    archive: Path,
    *,
    destination: Path | None,
    overwrite: bool,
    dry_run: bool,
) -> ExtractResult:
    out_dir = destination if destination is not None else archive.parent

    if not archive.exists():
        return ExtractResult(archive, out_dir, False, "archive does not exist")

    if not zipfile.is_zipfile(archive):
        return ExtractResult(archive, out_dir, False, "not a valid zip file")

    with zipfile.ZipFile(archive) as zf:
        unsafe_names = [info.filename for info in zf.infolist() if not is_safe_zip_member(info.filename)]
        if unsafe_names:
            return ExtractResult(archive, out_dir, False, f"unsafe zip member: {unsafe_names[0]}")

        if not overwrite and archive_has_existing_output(archive, out_dir):
            return ExtractResult(archive, out_dir, False, "all archive members already exist")

        if dry_run:
            return ExtractResult(archive, out_dir, False, f"would extract {len(zf.infolist())} members")

        out_dir.mkdir(parents=True, exist_ok=True)
        zf.extractall(out_dir)

    return ExtractResult(archive, out_dir, True, "extracted")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unzip APDM dataset archives.")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Dataset roots or individual .zip files. Defaults to the APDM dataset root.",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=None,
        help="Extract all archives into this directory. Default: next to each archive.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Extract even when the archive appears to have already been extracted.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be extracted without writing files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Extract at most this many archives, useful for testing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = args.paths or [DEFAULT_DATA_ROOT]

    archives: list[Path] = []
    for root in roots:
        archives.extend(iter_archives(root))

    seen: set[Path] = set()
    unique_archives: list[Path] = []
    for archive in archives:
        resolved = archive.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_archives.append(archive)

    if args.limit is not None:
        unique_archives = unique_archives[: args.limit]

    print(f"archives found: {len(unique_archives)}")
    if shutil.which("unzip") is None:
        print("using Python zipfile extractor")

    extracted = 0
    skipped = 0
    for archive in unique_archives:
        result = extract_archive(
            archive,
            destination=args.destination,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
        status = "EXTRACTED" if result.extracted else "SKIPPED"
        print(f"{status}: {result.archive} -> {result.destination} ({result.reason})")
        if result.extracted:
            extracted += 1
        else:
            skipped += 1

    print(f"done: extracted={extracted}, skipped={skipped}")


if __name__ == "__main__":
    main()
