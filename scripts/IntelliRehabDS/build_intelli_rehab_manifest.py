#!/usr/bin/env python3
"""Build manifest, Method 2 biomechanical multi-task targets, and subject-disjoint splits for IntelliRehabDS (SFE).

This script scans the IntelliRehabDS dataset folder (`SkeletonData/Simplified` or `RawData`),
filters for Gesture `6` (`SFE` - Bilateral Shoulder Forward Elevation) by default,
extracts 3D Kinect v2 skeleton sequences, computes the 12 anatomical joint angles [90, 12],
applies specialized SFE biomechanical pseudo-labeling (calibrated on Healthy Correct references)
to derive all 6 classification heads (`exercise`, `exercise_error_class`, `global_evaluation`,
`error_type`, `severity`, `body_part`) and a normalized `quality` score in [0.0, 1.0],
performs a stratified subject-disjoint train/validation/test split, and outputs 3 CSV files
in `data/IntelliRehabDS/`.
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
from rehab_mtl.features.angles import ANGLE_INDEX, transform_kinect_sequence_to_angles  # noqa: E402

DEFAULT_INTELLI_REHAB_ROOT = Path(r"D:\DATN\IntelliRehabDS")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "IntelliRehabDS"
DEFAULT_ALLOWED_GESTURES = ("6",)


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
        min_deg: np.ndarray | None = None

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
                peak_deg = angles_deg.max(axis=0)
                min_deg = angles_deg.min(axis=0)
                rom_deg = peak_deg - min_deg
        except PermissionError:
            raise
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
                "min_deg": min_deg,
                "status": status,
            }
        )

    return samples


L_ELBOW = ANGLE_INDEX["left_elbow"]
R_ELBOW = ANGLE_INDEX["right_elbow"]
L_ARM = ANGLE_INDEX["left_arm_elevation"]
R_ARM = ANGLE_INDEX["right_arm_elevation"]
LEAN = ANGLE_INDEX["trunk_sagittal_lean"]
TRUNK = ANGLE_INDEX["trunk_tilt"]
# Ngưỡng theo tỉ lệ biên độ nâng tay của người khỏe tập đúng (thay các ngưỡng tuyệt đối 26/28/114 độ
# trước đây, vốn được chỉnh trên góc vai SpineShoulder-Shoulder-Elbow không đo được nâng tay ra trước).
STOPPED_EARLY_ROM_FRACTION = 0.45
LOW_PEAK_FRACTION = 0.80


def apply_method2_biomechanical_targets(samples: list[dict[str, Any]]) -> None:
    """Apply specialized SFE biomechanical pseudo-labeling on the joint-angle features.

    Arm movement is measured with ``left/right_arm_elevation`` (upper arm vs trunk) and back
    arching with ``trunk_sagittal_lean``; indices come from ``ANGLE_INDEX``.

    1. Computes the reference baseline (mean & std of ROM, peak, and min angles) exclusively
       from Healthy `Correct` (`group == 'Healthy'` and `correct_label == '1'`) repetitions
       so patient variability does not dilute standard deviation thresholds.
    2. For `Correct` (`correct_label == '1'`) samples:
       - `global_evaluation = 'Correct'`, `exercise_error_class = 'Correct'`, `error_type = 'none'`
       - `severity` and `body_part` are masked out (`mask = false`, `not_applicable`) matching KERAAL
       - `quality` score in [0.80, 0.98] based on closeness to Healthy reference ROM and trunk stability.
    3. For `Incorrect` (`correct_label != '1'`) samples of `SFE` (Bilateral Shoulder Forward Elevation):
       - Separates 3 clinically distinct failure modes:
         * `Error1` (`BothArms`): Insufficient bilateral shoulder elevation / truncated ROM
           (`corr == '3'`, mean arm-elevation ROM < 45% of the healthy reference, or peak elevation
           < 80% of the healthy reference without trunk/asymmetry override).
         * `Error2` (`Spine`): Back arching (`trunk_sagittal_lean` drop) or excessive trunk lean/tilt
           compensation (`trunk_tilt` peak >= 16.5 deg or excursion >= 10.0 deg).
         * `Error3` (`BothArms`): Asymmetric left-right arm elevation (`|peak_L - peak_R|` or
           `|rom_L - rom_R| >= 18 deg`) or failure to extend elbows straight during overhead lift
           (`el_max < 145 deg` when arms are actively raised).
    """
    valid_samples = [
        s
        for s in samples
        if s["status"] == "ok"
        and s["rom_deg"] is not None
        and s["peak_deg"] is not None
        and s["min_deg"] is not None
    ]
    baselines: dict[str, dict[str, np.ndarray]] = {}

    exercises = sorted({s["exercise_code"] for s in valid_samples})
    for ex in exercises:
        healthy_correct = [
            s
            for s in valid_samples
            if s["exercise_code"] == ex
            and s["correct_label"] == "1"
            and s["group"] == "Healthy"
        ]
        ref_pool = healthy_correct or [
            s for s in valid_samples if s["exercise_code"] == ex and s["correct_label"] == "1"
        ]
        c_roms = np.stack([s["rom_deg"] for s in ref_pool], axis=0)
        c_peaks = np.stack([s["peak_deg"] for s in ref_pool], axis=0)
        c_mins = np.stack([s["min_deg"] for s in ref_pool], axis=0)
        baselines[ex] = {
            "rom_mean": c_roms.mean(axis=0),
            "rom_std": np.maximum(c_roms.std(axis=0), 1.0),
            "peak_mean": c_peaks.mean(axis=0),
            "peak_std": np.maximum(c_peaks.std(axis=0), 1.0),
            "min_mean": c_mins.mean(axis=0),
            "min_std": np.maximum(c_mins.std(axis=0), 1.0),
        }

    for s in samples:
        if (
            s["status"] != "ok"
            or s["rom_deg"] is None
            or s["peak_deg"] is None
            or s["min_deg"] is None
        ):
            s["quality_score_normalized"] = None
            s["derived_targets"] = {}
            continue

        ex = s["exercise_code"]
        corr = s["correct_label"]
        rom = s["rom_deg"]
        peak = s["peak_deg"]
        min_deg = s["min_deg"]
        b = baselines[ex]

        if corr == "1":
            sh_z = max(
                0.0,
                float((b["rom_mean"][L_ARM] - rom[L_ARM]) / b["rom_std"][L_ARM]),
                float((b["rom_mean"][R_ARM] - rom[R_ARM]) / b["rom_std"][R_ARM]),
            )
            trunk_z = max(0.0, float((rom[TRUNK] - b["rom_mean"][TRUNK]) / b["rom_std"][TRUNK]))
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
                "quality_resolution": "sfe_healthy_reference_quality",
            }
            continue

        # Specialized biomechanical error diagnosis for SFE (Bilateral Shoulder Forward Elevation)
        mean_arm_rom = 0.5 * float(rom[L_ARM] + rom[R_ARM])
        max_arm_peak = float(max(peak[L_ARM], peak[R_ARM]))
        peak_asym = float(abs(peak[L_ARM] - peak[R_ARM]))
        rom_asym = float(abs(rom[L_ARM] - rom[R_ARM]))
        healthy_arm_rom = 0.5 * float(b["rom_mean"][L_ARM] + b["rom_mean"][R_ARM])
        healthy_arm_peak = 0.5 * float(b["peak_mean"][L_ARM] + b["peak_mean"][R_ARM])
        stopped_early_rom = STOPPED_EARLY_ROM_FRACTION * healthy_arm_rom
        arms_raised = mean_arm_rom >= stopped_early_rom

        # 1. Error1: Bilateral / primary shoulder elevation ROM deficit
        z_rom_mean = 0.5 * float(
            (b["rom_mean"][L_ARM] - rom[L_ARM]) / b["rom_std"][L_ARM]
            + (b["rom_mean"][R_ARM] - rom[R_ARM]) / b["rom_std"][R_ARM]
        )
        # Trung bình 2 tay: Error1 là cả hai tay thiếu biên độ; một tay thấp hơn tay kia là Error3.
        z_peak_deficit = 0.5 * float(
            (b["peak_mean"][L_ARM] - peak[L_ARM]) / b["peak_std"][L_ARM]
            + (b["peak_mean"][R_ARM] - peak[R_ARM]) / b["peak_std"][R_ARM]
        )
        z_err1 = max(z_rom_mean * 1.25, z_peak_deficit)
        if corr == "3" or not arms_raised:
            # Repetition stopped early before overhead phase (elbow bend at waist is secondary)
            shortfall = (stopped_early_rom - min(mean_arm_rom, stopped_early_rom)) / max(stopped_early_rom, 1.0)
            z_err1 = max(z_err1, 2.40 + 2.6 * shortfall)
        elif (
            max_arm_peak < LOW_PEAK_FRACTION * healthy_arm_peak
            and peak_asym < 15.0
            and rom[TRUNK] < 9.5
        ):
            z_err1 = max(z_err1, 1.80)

        # 2. Error2: Back arching (trunk leaning backward) or trunk tilt postural compensation
        z_trunk = float(
            max(
                (rom[TRUNK] - b["rom_mean"][TRUNK]) / b["rom_std"][TRUNK],
                (peak[TRUNK] - b["peak_mean"][TRUNK]) / b["peak_std"][TRUNK],
                (b["min_mean"][LEAN] - min_deg[LEAN]) / b["min_std"][LEAN],
            )
        )

        # 3. Error3: Asymmetric arm elevation or bent elbows during overhead elevation
        asym_score = max(peak_asym / 12.0, rom_asym / 13.0)
        if arms_raised:
            min_el_peak = float(min(peak[L_ELBOW], peak[R_ELBOW]))
            elbow_deficit_score = max(0.0, (152.0 - min_el_peak) / 14.0)
        else:
            elbow_deficit_score = 0.0
        z_err3 = float(max(asym_score, elbow_deficit_score))

        # Prevent mild wheelchair resting tilt from masking clear severe elbow flexion (>= 45 deg bend)
        if arms_raised and float(max(peak[L_ELBOW], peak[R_ELBOW])) < 118.0:
            z_err3 = max(z_err3, z_trunk + 0.35)

        error_scores = {
            "Error1": float(z_err1),
            "Error2": float(z_trunk),
            "Error3": float(z_err3),
        }
        error_type = max(error_scores, key=lambda k: error_scores[k])
        z_max = float(max(error_scores[error_type], 0.5))

        if error_type == "Error1" and (not arms_raised or z_err1 > 1.85 or corr == "3"):
            global_eval = "Incomplete"
        else:
            global_eval = "Incorrect"

        if global_eval == "Incomplete" or z_max >= 2.45:
            severity = "LargeError"
            quality = float(np.clip(0.48 - 0.06 * (z_max - 2.2), 0.22, 0.48))
        else:
            severity = "SmallError"
            quality = float(np.clip(0.72 - 0.10 * max(0.0, z_max - 0.8), 0.52, 0.72))

        body_part = "Spine" if error_type == "Error2" else "BothArms"

        s["quality_score_normalized"] = quality
        s["derived_targets"] = {
            "exercise_target": ex,
            "exercise_mask": "true",
            "exercise_resolution": "gesture_filename_code",
            "exercise_error_class_target": error_type,
            "exercise_error_class_mask": "true",
            "exercise_error_class_resolution": "sfe_angle_deviation",
            "global_evaluation_target": global_eval,
            "global_evaluation_mask": "true",
            "global_evaluation_resolution": "sfe_angle_deviation",
            "error_type_target": error_type,
            "error_type_mask": "true",
            "error_type_resolution": "sfe_angle_deviation",
            "severity_target": severity,
            "severity_mask": "true",
            "severity_resolution": "sfe_zscore_threshold",
            "body_part_target": body_part,
            "body_part_mask": "true",
            "body_part_resolution": "sfe_anatomical_rule",
            "quality_target": f"{quality:.4f}",
            "quality_mask": "true",
            "quality_resolution": "sfe_healthy_reference_quality",
        }


def split_subjects_stratified(
    samples: list[dict[str, Any]],
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, str]:
    """Perform a strictly subject-disjoint stratified train/validation/test split.

    Stratifies subjects both by cohort (`Patient` vs `Healthy`) and by per-subject
    error-class distribution (`Error1`, `Error2`, `Error3`) so that ~70% of error clips
    land in `train` and all 3 error classes are represented across `train`, `validation`,
    and `test` without any subject overlap.
    """
    rng = random.Random(seed)
    subject_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    subject_group: dict[str, str] = {}
    for s in samples:
        sid = s["subject_id"]
        subject_samples[sid].append(s)
        subject_group[sid] = s["group"]

    error_subjects: list[str] = []
    clean_subjects_by_group: dict[str, list[str]] = defaultdict(list)
    for sid in sorted(subject_samples):
        has_err = any(
            (s.get("derived_targets") or {}).get("error_type_target", "none") != "none"
            for s in subject_samples[sid]
        )
        if has_err:
            error_subjects.append(sid)
        else:
            clean_subjects_by_group[subject_group[sid]].append(sid)

    subject_split_map: dict[str, str] = {}

    # 1. Stratify clean (correct-only) subjects within each cohort (Patient / Healthy)
    for _, sub_list in sorted(clean_subjects_by_group.items()):
        shuffled = list(sub_list)
        rng.shuffle(shuffled)
        n = len(shuffled)
        if n == 0:
            continue
        n_test = max(1, round(n * test_ratio)) if n >= 3 else (1 if n == 2 else 0)
        n_val = max(1, round(n * val_ratio)) if n >= 3 else 0
        n_train = max(1, n - n_test - n_val)
        for sid in shuffled[:n_train]:
            subject_split_map[sid] = "train"
        for sid in shuffled[n_train : n_train + n_val]:
            subject_split_map[sid] = "validation"
        for sid in shuffled[n_train + n_val :]:
            subject_split_map[sid] = "test"

    # 2. Multi-label stratify error-bearing subjects so train/val/test all cover Error1/2/3
    if error_subjects:
        n_err = len(error_subjects)
        n_test = max(1, round(n_err * test_ratio)) if n_err >= 3 else 0
        n_val = max(1, round(n_err * val_ratio)) if n_err >= 3 else 0
        n_train = max(1, n_err - n_test - n_val)

        err_classes = ("Error1", "Error2", "Error3")
        sub_err_counts: dict[str, dict[str, int]] = {}
        total_err_by_cls = {c: 0 for c in err_classes}
        for sid in error_subjects:
            cnts = Counter(
                (s.get("derived_targets") or {}).get("error_type_target", "none")
                for s in subject_samples[sid]
            )
            sub_err_counts[sid] = {c: cnts.get(c, 0) for c in err_classes}
            for c in err_classes:
                total_err_by_cls[c] += sub_err_counts[sid][c]

        total_err = max(1, sum(total_err_by_cls.values()))
        target_ratios = {"train": train_ratio, "validation": val_ratio, "test": test_ratio}

        best_perm: list[str] | None = None
        best_cost = float("inf")
        candidate_list = list(error_subjects)
        for _ in range(512):
            perm = list(candidate_list)
            rng.shuffle(perm)
            splits = {
                "train": perm[:n_train],
                "validation": perm[n_train : n_train + n_val],
                "test": perm[n_train + n_val :],
            }
            cost = 0.0
            for sp_name, sids in splits.items():
                sp_total = sum(sum(sub_err_counts[x].values()) for x in sids)
                cost += 4.0 * abs(sp_total / total_err - target_ratios[sp_name])
                for c in err_classes:
                    cls_tot = total_err_by_cls[c]
                    if cls_tot == 0:
                        continue
                    sp_c = sum(sub_err_counts[x][c] for x in sids)
                    cost += abs(sp_c / cls_tot - target_ratios[sp_name])
                    if sp_name == "train" and sp_c == 0:
                        cost += 50.0
                    elif sp_name in ("validation", "test") and cls_tot >= 3 and sp_c == 0:
                        cost += 5.0
            if cost < best_cost:
                best_cost = cost
                best_perm = perm

        assert best_perm is not None
        for sid in best_perm[:n_train]:
            subject_split_map[sid] = "train"
        for sid in best_perm[n_train : n_train + n_val]:
            subject_split_map[sid] = "validation"
        for sid in best_perm[n_train + n_val :]:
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
        help="Gesture labels to include (default: 6 -> SFE)",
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

    print("--> Applying Method 2 (Rule-based Biomechanical Pseudo-labeling on joint angles incl. arm elevation)...")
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
