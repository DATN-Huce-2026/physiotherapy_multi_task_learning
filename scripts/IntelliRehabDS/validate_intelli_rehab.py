#!/usr/bin/env python3
"""Validate the IntelliRehabDS manifest, Method 2 targets, splits, and Kinect skeleton files without modifying source data."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rehab_mtl.datasets.intelli_rehab import validate_intelli_rehab_manifest  # noqa: E402

if sys.platform == "win32" and isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_manifest.csv",
        help="Path to intelli_rehab_manifest.csv",
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_targets_preview.csv",
        help="Path to intelli_rehab_targets_preview.csv",
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=PROJECT_ROOT / "data" / "IntelliRehabDS" / "intelli_rehab_subject_split_preview.csv",
        help="Path to intelli_rehab_subject_split_preview.csv",
    )
    parser.add_argument(
        "--irds-root",
        type=Path,
        default=Path(r"D:\DATN\IntelliRehabDS"),
        help="Root directory of the IntelliRehabDS dataset (e.g. /content/IntelliRehabDS or D:\\DATN\\IntelliRehabDS)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Perform a quick check on the first 10 samples instead of all samples",
    )
    args = parser.parse_args()

    sample_limit = 10 if args.quick else None

    try:
        summary = validate_intelli_rehab_manifest(
            args.manifest,
            args.irds_root,
            targets_path=args.targets if args.targets.is_file() else None,
            split_path=args.split if args.split.is_file() else None,
            check_all_frames=True,
            sample_limit=sample_limit,
        )
    except (OSError, ValueError) as exc:
        print(f"IntelliRehabDS validation failed: {exc}", file=sys.stderr)
        return 1

    print("============================================================")
    print("IntelliRehabDS Dataset Validation Summary")
    print("============================================================")
    print(f"Total manifest samples: {summary['sample_count']}")
    print(f"Status breakdown: {summary['status_counts']}")
    print(f"Valid clips for training: {summary['valid_sample_count']}")
    print(f"Groups: {summary['group_counts']}")
    print(f"Exercises: {summary['exercise_counts']}")
    print(f"Positions: {summary['position_counts']}")
    print(
        f"Kinect frames parsed: {summary['total_kinect_frames']} "
        f"(min={summary['min_frames']}, max={summary['max_frames']}, avg={summary['avg_frames']:.1f} per clip)"
    )
    q_stats = summary["quality_stats"]
    if q_stats["count"] > 0:
        print(
            f"Quality target range (Method 2): "
            f"min={q_stats['min']:.4f}, max={q_stats['max']:.4f}, avg={q_stats['mean']:.4f} "
            f"({q_stats['count']} samples)"
        )
    if summary["targets_checked"]:
        print("MTL targets preview (Method 2): join and format verified")
        for head, dist in summary["target_distributions"].items():
            print(f"  * {head:22s}: {dist}")
    if summary["split_counts"]:
        print(f"Subject-disjoint split: {summary['split_counts']} clips")
        if summary["subject_split_counts"]:
            print(f"Subject count per split: {summary['subject_split_counts']}")
    if args.quick:
        print("Note: Quick mode enabled (--quick); only first 10 samples were parsed.")
    print("Validation passed; source data was read only.")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
