#!/usr/bin/env python3
"""Build manifest, Method 2 biomechanical multi-task targets, and subject-disjoint splits for IntelliRehabDS.

This script scans the IntelliRehabDS dataset folder (`SkeletonData/Simplified` or `RawData`),
extracts 3D Kinect v2 skeleton sequences, computes the 12 anatomical joint angles [90, 12],
applies Method 2 (Rule-based Biomechanical Pseudo-labeling) to derive all 6 classification heads
(`exercise`, `exercise_error_class`, `global_evaluation`, `error_type`, `severity`, `body_part`)
and a normalized `quality` score in [0.0, 1.0], performs a stratified subject-disjoint
train/validation/test split, and outputs 3 CSV files in `data/IntelliRehabDS/`.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rehab_mtl.datasets.intelli_rehab import load_intelli_rehab_xyz  # noqa: E402
from rehab_mtl.datasets.keraal import offset_to_initial_spine_base  # noqa: E402
from rehab_mtl.datasets.label_maps import IRDS_GESTURE_TO_EXERCISE  # noqa: E402
from rehab_mtl.features.angles import transform_kinect_sequence_to_angles  # noqa: E402

DEFAULT_INTELLI_REHAB_ROOT = Path(r"D:\DATN\IntelliRehabDS")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "IntelliRehabDS"
DEFAULT_ALLOWED_GESTURES = ("2", "3", "4", "5", "6")


def _discover_skeleton_dir(irds_root: Path) -> Path:
    """Locate the primary directory containing segmented .txt skeleton files.

    Prefers `SkeletonData/Simplified` (compact 75-float per frame format filtered by user),
    falling back to `SkeletonData/RawData` or direct `.txt` files.
    """
    candidates = [
        irds_root / "SkeletonData" / "Simplified",
        irds_root / "Simplified",
        irds_root / "IntelliRehabDS" / "SkeletonData" / "Simplified",
        irds_root / "SkeletonData" / "RawData",
        irds_root / "RawData",
        irds_root / "IntelliRehabDS" / "SkeletonData" / "RawData",
        irds_root,
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.txt")):
            return candidate
    raise FileNotFoundError(
        f"No IntelliRehabDS .txt skeleton files found under {irds_root}"
    )


def _subject_group(subject_token: str) -> str:
    """Classify subject cohort from IntelliRehabDS subject ID convention (1xx: Patient, 2xx/3xx: Healthy)."""
    if subject_token.startswith("1"):
        return "Patient"
    return "Healthy"


def scan_intelli_rehab_dataset(
    irds_root: Path,
    *,
    allowed_gestures: set[str],
) -> list[dict[str, Any]]:
    """Scan IntelliRehabDS skeleton files and compute 12-angle ROM & peak profiles."""
    skel_dir = _discover_skeleton_dir(irds_root)
    print(f"--> Using skeleton directory: {skel_dir}")

    samples: list[dict[str, Any]] = []
    txt_files = sorted(skel_dir.glob("*.txt"))

    for txt_path in txt_files:
        parts = txt_path.stem.split("_")
        if len(parts) < 6:
            continue

        subject_token = parts[0].strip()
        session_token = parts[1].strip()
        gesture_code = parts[2].strip()
        repetition_num = parts[3].strip()
        correct_label = parts[4].strip()
        position = "_".join(parts[5:]).strip()

        if gesture_code not in allowed_gestures:
            continue
        if gesture_code not in IRDS_GESTURE_TO_EXERCISE:
            continue

        exercise_code = IRDS_GESTURE_TO_EXERCISE[gesture_code]
        group = _subject_group(subject_token)
        sample_id = f"IRDS-{subject_token}-{session_token}-G{gesture_code}-R{repetition_num}-{correct_label}-{position}"
        rel_path = txt_path.relative_to(irds_root).as_posix()

        status = "ok"
        frame_count = 0
        rom_deg: np.ndarray | None = None
        peak_deg: np.ndarray | None = None

        try:
            xyz = load_intelli_rehab_xyz(txt_path)
            frame_count = len(xyz)
            if frame_count < 2:
                status = "too_few_frames"
            else:
                xyz_centered = offset_to_initial_spine_base(xyz)
                angles_rad = transform_kinect_sequence_to_angles(
                    np.asarray(xyz_centered, dtype=np.float32),
                    target_length=90,
                )
                angles_deg = np.degrees(angles_rad)
                rom_deg = angles_deg.max(axis=0) - angles_deg.min(axis=0)
                peak_deg = angles_deg.max(axis=0)
        except Exception:
            status = "corrupted_skeleton"

        samples.append(
            {
                "sample_id": sample_id,
                "dataset": "intelli_rehab",
                "group": group,
                "subject_token": subject_token,
                "subject_id": f"irds:{group}:{subject_token}",
                "session_token": session_token,
                "gesture_code": gesture_code,
                "exercise_code": exercise_code,
                "repetition_num": repetition_num,
                "correct_label": correct_label,
                "position": position,
                "kinect_path": rel_path,
                "kinect_frame_count": frame_count,
                "rom_deg": rom_deg,
                "peak_deg": peak_deg,
                "status": status,
            }
        )

    return samples


def apply_method2_biomechanical_targets(samples: list[dict[str, Any]]) -> None:
    """Apply Method 2 (Rule-based Biomechanical Pseudo-labeling on 12 Joint Angles).

    1. Computes the reference baseline (mean & std of ROM and peak angles) from
       all `Correct` (`correct_label == '1'`) samples for each exercise.
    2. For `Correct` samples:
       - `global_evaluation = 'Correct'`, `exercise_error_class = 'Correct'`, `error_type = 'none'`
       - `severity` and `body_part` are masked out (`mask = false`, `not_applicable`) matching KERAAL
       - `quality` score in [0.80, 0.98] based on closeness to the reference ROM and trunk stability.
    3. For `Incorrect` (`correct_label != '1'`) samples:
       - Evaluates standardized biomechanical deviations across 3 clinical axes:
         * `Error1` (Insufficient active shoulder ROM / elevation deficit)
         * `Error2` (Trunk tilt / spine flexion postural compensation -> `body_part = 'Spine'`)
         * `Error3` (Excessive elbow bending, opposite arm movement, or bilateral asymmetry)
       - Assigns `global_evaluation` (`Incomplete` when active shoulder ROM is severely truncated
         or `correct_label == '3'`, otherwise `Incorrect`).
       - Assigns `severity` (`SmallError` for moderate deviation, `LargeError` for severe deviation).
       - Assigns continuous `quality` score in [0.22, 0.72] inversely proportional to deviation.
    """
    valid_samples = [s for s in samples if s["status"] == "ok" and s["rom_deg"] is not None]
    baselines: dict[str, dict[str, np.ndarray]] = {}

    exercises = sorted({s["exercise_code"] for s in valid_samples})
    for ex in exercises:
        c_roms = np.stack(
            [s["rom_deg"] for s in valid_samples if s["exercise_code"] == ex and s["correct_label"] == "1"],
            axis=0,
        )
        c_peaks = np.stack(
            [s["peak_deg"] for s in valid_samples if s["exercise_code"] == ex and s["correct_label"] == "1"],
            axis=0,
        )
        baselines[ex] = {
            "rom_mean": c_roms.mean(axis=0),
            "rom_std": np.maximum(c_roms.std(axis=0), 1.0),
            "peak_mean": c_peaks.mean(axis=0),
            "peak_std": np.maximum(c_peaks.std(axis=0), 1.0),
        }

    for s in samples:
        if s["status"] != "ok" or s["rom_deg"] is None:
            s["quality_score_normalized"] = None
            s["derived_targets"] = {}
            continue

        ex = s["exercise_code"]
        corr = s["correct_label"]
        rom = s["rom_deg"]
        peak = s["peak_deg"]
        b = baselines[ex]

        if corr == "1":
            # Measure mild natural variation from reference mean for continuous quality score
            if ex == "SFL":
                sh_z = max(0.0, float((b["rom_mean"][12] - rom[12]) / b["rom_std"][12]))
            elif ex == "SAL":
                sh_z = max(0.0, float((b["rom_mean"][2] - rom[2]) / b["rom_std"][2]))
            elif ex == "SFR":
                sh_z = max(0.0, float((b["rom_mean"][13] - rom[13]) / b["rom_std"][13]))
            elif ex == "SAR":
                sh_z = max(0.0, float((b["rom_mean"][3] - rom[3]) / b["rom_std"][3]))
            else:  # SFE
                sh_z = max(
                    0.0,
                    float((b["rom_mean"][12] - rom[12]) / b["rom_std"][12]),
                    float((b["rom_mean"][13] - rom[13]) / b["rom_std"][13]),
                )
            trunk_z = max(0.0, float((rom[11] - b["rom_mean"][11]) / b["rom_std"][11]))
            dev = 0.7 * sh_z + 0.3 * trunk_z
            quality = float(np.clip(0.95 - 0.05 * dev, 0.80, 0.98))

            s["quality_score_normalized"] = quality
            s["derived_targets"] = {
                "exercise_target": ex,
                "exercise_mask": "true",
                "exercise_resolution": "gesture_filename_code",
                "exercise_error_class_target": "Correct",
                "exercise_error_class_mask": "true",
                "exercise_error_class_resolution": "correct_repetition_label",
                "global_evaluation_target": "Correct",
                "global_evaluation_mask": "true",
                "global_evaluation_resolution": "correct_repetition_label",
                "error_type_target": "none",
                "error_type_mask": "true",
                "error_type_resolution": "correct_repetition_label",
                "severity_target": "",
                "severity_mask": "false",
                "severity_resolution": "not_applicable",
                "body_part_target": "",
                "body_part_mask": "false",
                "body_part_resolution": "not_applicable",
                "quality_target": f"{quality:.4f}",
                "quality_mask": "true",
                "quality_resolution": "method2_biomechanical_quality",
            }
            continue

        # Incorrect / poorly executed repetition (Method 2 biomechanical analysis with 14 angles)
        if ex in ("SFL", "SAL"):
            # SFL uses left_shoulder_forward (idx 12), SAL uses lateral left_shoulder (idx 2)
            sh_idx = 12 if ex == "SFL" else 2
            el_idx, opp_sh, opp_el = 0, (13 if ex == "SFL" else 3), 1
            active_bp = "LeftArm"
            z_rom = float((b["rom_mean"][sh_idx] - rom[sh_idx]) / b["rom_std"][sh_idx])
            z_el = float(
                max(
                    (rom[el_idx] - b["rom_mean"][el_idx]) / b["rom_std"][el_idx],
                    (rom[opp_sh] - b["rom_mean"][opp_sh]) / b["rom_std"][opp_sh] * 0.85,
                    (rom[opp_el] - b["rom_mean"][opp_el]) / b["rom_std"][opp_el] * 0.75,
                )
            )
        elif ex in ("SFR", "SAR"):
            # SFR uses right_shoulder_forward (idx 13), SAR uses lateral right_shoulder (idx 3)
            sh_idx = 13 if ex == "SFR" else 3
            el_idx, opp_sh, opp_el = 1, (12 if ex == "SFR" else 2), 0
            active_bp = "RightArm"
            z_rom = float((b["rom_mean"][sh_idx] - rom[sh_idx]) / b["rom_std"][sh_idx])
            z_el = float(
                max(
                    (rom[el_idx] - b["rom_mean"][el_idx]) / b["rom_std"][el_idx],
                    (rom[opp_sh] - b["rom_mean"][opp_sh]) / b["rom_std"][opp_sh] * 0.85,
                    (rom[opp_el] - b["rom_mean"][opp_el]) / b["rom_std"][opp_el] * 0.75,
                )
            )
        else:  # SFE (Bilateral Shoulder Forward Elevation uses forward angles 12 & 13)
            active_bp = "BothArms"
            z_rom = float(
                max(
                    (b["rom_mean"][12] - rom[12]) / b["rom_std"][12],
                    (b["rom_mean"][13] - rom[13]) / b["rom_std"][13],
                )
            )
            asym = float(abs(rom[12] - rom[13]) / 10.0)
            z_el = float(
                max(
                    (rom[0] - b["rom_mean"][0]) / b["rom_std"][0],
                    (rom[1] - b["rom_mean"][1]) / b["rom_std"][1],
                    asym,
                )
            )

        z_trunk = float(
            max(
                (rom[11] - b["rom_mean"][11]) / b["rom_std"][11],
                (peak[11] - b["peak_mean"][11]) / b["peak_std"][11],
                (rom[10] - b["rom_mean"][10]) / b["rom_std"][10],
            )
        )

        error_scores = {
            "Error1": z_rom,
            "Error2": z_trunk,
            "Error3": z_el,
        }
        error_type = max(error_scores, key=lambda k: error_scores[k])
        z_max = float(max(error_scores[error_type], 0.5))

        if error_type == "Error1" and (z_rom > 1.40 or corr == "3"):
            global_eval = "Incomplete"
        else:
            global_eval = "Incorrect"

        # Balanced severity threshold: moderate deviations (< 1.65 sigma) -> SmallError, severe -> LargeError
        if global_eval == "Incomplete" or z_max >= 1.65:
            severity = "LargeError"
            quality = float(np.clip(0.48 - 0.07 * (z_max - 1.5), 0.22, 0.48))
        else:
            severity = "SmallError"
            quality = float(np.clip(0.72 - 0.12 * max(0.0, z_max - 0.5), 0.52, 0.72))

        body_part = "Spine" if error_type == "Error2" else active_bp

        s["quality_score_normalized"] = quality
        s["derived_targets"] = {
            "exercise_target": ex,
            "exercise_mask": "true",
            "exercise_resolution": "gesture_filename_code",
            "exercise_error_class_target": error_type,
            "exercise_error_class_mask": "true",
            "exercise_error_class_resolution": "method2_angle_deviation",
            "global_evaluation_target": global_eval,
            "global_evaluation_mask": "true",
            "global_evaluation_resolution": "method2_angle_deviation",
            "error_type_target": error_type,
            "error_type_mask": "true",
            "error_type_resolution": "method2_angle_deviation",
            "severity_target": severity,
            "severity_mask": "true",
            "severity_resolution": "method2_zscore_threshold",
            "body_part_target": body_part,
            "body_part_mask": "true",
            "body_part_resolution": "method2_anatomical_rule",
            "quality_target": f"{quality:.4f}",
            "quality_mask": "true",
            "quality_resolution": "method2_biomechanical_quality",
        }


def split_subjects_stratified(
    samples: list[dict[str, Any]],
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, str]:
    """Perform a strictly subject-disjoint stratified train/validation/test split across Patient/Healthy groups."""
    rng = random.Random(seed)
    subjects_by_group: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        subjects_by_group[s["group"]].add(s["subject_id"])

    subject_split_map: dict[str, str] = {}

    for group_name, sub_set in sorted(subjects_by_group.items()):
        sub_list = sorted(sub_set)
        rng.shuffle(sub_list)
        n = len(sub_list)

        n_test = max(1, round(n * test_ratio)) if n >= 3 else 1
        n_val = max(1, round(n * val_ratio)) if n >= 3 else 0
        n_train = n - n_test - n_val
        if n_train <= 0:
            n_train = 1
            n_test = max(0, n - 1)

        for sid in sub_list[:n_train]:
            subject_split_map[sid] = "train"
        for sid in sub_list[n_train : n_train + n_val]:
            subject_split_map[sid] = "validation"
        for sid in sub_list[n_train + n_val :]:
            subject_split_map[sid] = "test"

    return subject_split_map


def write_csv_file(
    path: Path, fieldnames: list[str], rows: list[dict[str, Any]]
) -> None:
    """Write list of row dicts to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build manifest, Method 2 MTL targets preview, and subject split preview for IntelliRehabDS."
    )
    parser.add_argument(
        "--irds-root",
        type=Path,
        default=DEFAULT_INTELLI_REHAB_ROOT,
        help=f"Root directory of IntelliRehabDS dataset (default: {DEFAULT_INTELLI_REHAB_ROOT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save CSV files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--gestures",
        nargs="+",
        default=list(DEFAULT_ALLOWED_GESTURES),
        help="Gesture labels to include (default: 2 3 4 5 6)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for subject-disjoint split (default: 42)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Train split ratio (default: 0.70)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Validation split ratio (default: 0.15)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Test split ratio (default: 0.15)",
    )

    args = parser.parse_args()
    irds_root: Path = args.irds_root
    output_dir: Path = args.output_dir

    if not irds_root.is_dir():
        print(
            f"Error: IntelliRehabDS root directory not found: {irds_root}",
            file=sys.stderr,
        )
        return 1

    allowed_gestures = {g.strip() for g in args.gestures if g.strip()}
    print(f"--> Scanning IntelliRehabDS dataset at: {irds_root}")
    print(f"--> Allowed Gesture Codes: {sorted(allowed_gestures)}")
    samples = scan_intelli_rehab_dataset(irds_root, allowed_gestures=allowed_gestures)
    print(f"--> Total clips discovered: {len(samples)}")

    valid_samples = [s for s in samples if s["status"] == "ok"]
    invalid_samples = [s for s in samples if s["status"] != "ok"]
    print(f"    - Valid clips: {len(valid_samples)}")
    if invalid_samples:
        print(f"    - Invalid/skipped clips: {len(invalid_samples)}")

    print("--> Applying Method 2 (Rule-based Biomechanical Pseudo-labeling on 12 Joint Angles)...")
    apply_method2_biomechanical_targets(samples)

    subject_split_map = split_subjects_stratified(
        valid_samples,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )

    # 1. Manifest CSV
    manifest_fields = [
        "sample_id",
        "dataset",
        "group",
        "subject_id",
        "subject_token",
        "gesture_code",
        "exercise_code",
        "repetition_num",
        "correct_label",
        "position",
        "kinect_path",
        "kinect_frame_count",
        "quality_score_normalized",
        "status",
    ]
    manifest_rows = []
    for s in samples:
        row = dict(s)
        row["quality_score_normalized"] = (
            f"{s['quality_score_normalized']:.4f}"
            if s.get("quality_score_normalized") is not None
            else ""
        )
        manifest_rows.append(row)

    # 2. Targets Preview CSV
    targets_fields = [
        "sample_id",
        "dataset",
        "group",
        "subject_token",
        "gesture_code",
        "exercise_code",
        "kinect_frame_count",
        "quality_target",
        "quality_mask",
        "quality_resolution",
        "exercise_target",
        "exercise_mask",
        "exercise_resolution",
        "exercise_error_class_target",
        "exercise_error_class_mask",
        "exercise_error_class_resolution",
        "global_evaluation_target",
        "global_evaluation_mask",
        "global_evaluation_resolution",
        "error_type_target",
        "error_type_mask",
        "error_type_resolution",
        "severity_target",
        "severity_mask",
        "severity_resolution",
        "body_part_target",
        "body_part_mask",
        "body_part_resolution",
        "review_flags",
    ]
    targets_rows = []
    for s in valid_samples:
        dt = s["derived_targets"]
        targets_rows.append(
            {
                "sample_id": s["sample_id"],
                "dataset": s["dataset"],
                "group": s["group"],
                "subject_token": s["subject_token"],
                "gesture_code": s["gesture_code"],
                "exercise_code": s["exercise_code"],
                "kinect_frame_count": s["kinect_frame_count"],
                **dt,
                "review_flags": "",
            }
        )

    # 3. Subject Split Preview CSV
    split_fields = [
        "sample_id",
        "subject_id",
        "group",
        "subject_token",
        "exercise_code",
        "split",
    ]
    split_rows = []
    for s in valid_samples:
        sid = s["subject_id"]
        split_rows.append(
            {
                "sample_id": s["sample_id"],
                "subject_id": sid,
                "group": s["group"],
                "subject_token": s["subject_token"],
                "exercise_code": s["exercise_code"],
                "split": subject_split_map.get(sid, "train"),
            }
        )

    manifest_path = output_dir / "intelli_rehab_manifest.csv"
    targets_path = output_dir / "intelli_rehab_targets_preview.csv"
    split_path = output_dir / "intelli_rehab_subject_split_preview.csv"

    write_csv_file(manifest_path, manifest_fields, manifest_rows)
    write_csv_file(targets_path, targets_fields, targets_rows)
    write_csv_file(split_path, split_fields, split_rows)

    print(f"\n--> Successfully generated 3 CSV files in: {output_dir}")
    print(f"    1. Manifest:     {manifest_path.name} ({len(manifest_rows)} rows)")
    print(f"    2. Targets:      {targets_path.name} ({len(targets_rows)} rows)")
    print(f"    3. Split:        {split_path.name} ({len(split_rows)} rows)")

    print("\n--> Method 2 Target Distributions:")
    for head in (
        "exercise",
        "global_evaluation",
        "exercise_error_class",
        "error_type",
        "severity",
        "body_part",
    ):
        c = Counter(
            r[f"{head}_target"]
            for r in targets_rows
            if r[f"{head}_mask"] == "true"
        )
        print(f"    * {head:22s}: {dict(c)}")

    split_counts = Counter(r["split"] for r in split_rows)
    sub_split_counts = Counter(subject_split_map.values())
    print("\n--> Split Breakdown (Subject-Disjoint):")
    for sp in ["train", "validation", "test"]:
        print(
            f"    - {sp.upper():10}: {sub_split_counts[sp]:2} subjects, "
            f"{split_counts[sp]:4} clips ({split_counts[sp] / len(split_rows) * 100:.1f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
