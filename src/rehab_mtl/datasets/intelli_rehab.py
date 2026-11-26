"""Reader, parser, and validator for IntelliRehabDS 3D Kinect skeleton sequences and MTL targets."""

from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path
from typing import Any

from rehab_mtl.datasets.keraal import (
    JOINT_COUNT,
    JOINT_NAMES,
    MTL_TARGET_FIELDS,
    offset_to_initial_spine_base,
)
from rehab_mtl.datasets.label_maps import IRDS_GESTURE_TO_EXERCISE, TASK_MAPPINGS

EXPECTED_SIMPLIFIED_VALUES_PER_FRAME = JOINT_COUNT * 3  # 75 values: 25 joints x (X, Y, Z)


def load_intelli_rehab_xyz(
    path: str | Path,
    *,
    expected_frame_count: int | None = None,
) -> list[list[tuple[float, float, float]]]:
    """Load IntelliRehabDS 3D Kinect positions as ``[T][25][3]``.

    Automatically supports both IntelliRehabDS skeleton formats:
    1. ``Simplified`` format: each line contains 75 comma-separated float coordinates
       ``X1,Y1,Z1,...,X25,Y25,Z25`` in the standard 25-joint Kinect v2 order.
    2. ``RawData`` format: optional ``Version0.1`` header line followed by frame lines
       ``FrameID,BodyID,Time,(SpineBase,Tracked,X,Y,Z,u,v),...``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"IntelliRehabDS skeleton file not found: {path}")

    frames: list[list[tuple[float, float, float]]] = []

    with path.open("r", encoding="utf-8", errors="ignore") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()
            if not line or line.lower().startswith("version"):
                continue

            # Format 2: RawData with parenthesized joint tuples
            if "(" in line:
                chunks = line.split("(")[1:]
                if len(chunks) != JOINT_COUNT:
                    raise ValueError(
                        f"{path}:{line_number}: expected {JOINT_COUNT} joint blocks in RawData, "
                        f"found {len(chunks)}"
                    )
                frame: list[tuple[float, float, float]] = []
                for joint_idx, chunk in enumerate(chunks):
                    parts = [p.strip() for p in chunk.rstrip("), \t\r\n").split(",")]
                    if len(parts) < 5:
                        raise ValueError(
                            f"{path}:{line_number}: malformed RawData joint block at index {joint_idx}"
                        )
                    try:
                        x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                    except ValueError as exc:
                        raise ValueError(
                            f"{path}:{line_number}: non-numeric coordinate in RawData"
                        ) from exc
                    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                        raise ValueError(
                            f"{path}:{line_number}: non-finite coordinate in RawData"
                        )
                    frame.append((x, y, z))
                frames.append(frame)
                continue

            # Format 1: Simplified (75 comma-separated floats per line)
            tokens = [t.strip() for t in line.split(",") if t.strip()]
            if len(tokens) < EXPECTED_SIMPLIFIED_VALUES_PER_FRAME:
                raise ValueError(
                    f"{path}:{line_number}: expected {EXPECTED_SIMPLIFIED_VALUES_PER_FRAME} "
                    f"values, found {len(tokens)}"
                )
            try:
                values = [float(t) for t in tokens[:EXPECTED_SIMPLIFIED_VALUES_PER_FRAME]]
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: non-numeric coordinate value"
                ) from exc
            if not all(math.isfinite(v) for v in values):
                raise ValueError(
                    f"{path}:{line_number}: non-finite coordinate value found"
                )

            frame = [
                (values[j * 3], values[j * 3 + 1], values[j * 3 + 2])
                for j in range(JOINT_COUNT)
            ]
            frames.append(frame)

    if not frames:
        raise ValueError(f"{path}: contains no valid skeleton frames")

    return frames


def resolve_intelli_rehab_path(root: Path, relative_path: str | Path) -> Path:
    """Resolve a relative skeleton path inside IntelliRehabDS root with Colab/Drive fallback.

    Handles flexible directory layouts when uploading to Google Drive or unzipping on Colab:
    - Direct relative path: ``root / relative_path``
    - Nested root folder: ``root / 'IntelliRehabDS' / relative_path``
    - Simplified or RawData direct upload: ``root / 'Simplified' / filename`` or ``root / filename``
    - Fallback between ``Simplified`` and ``RawData`` if only one folder was uploaded.
    """
    rel = Path(relative_path)
    filename = rel.name

    candidates = [
        root / rel,
        root / root.name / rel,
        root / "IntelliRehabDS" / rel,
        root / "SkeletonData" / "Simplified" / filename,
        root / "Simplified" / filename,
        root / filename,
        root / "SkeletonData" / "RawData" / filename,
        root / "RawData" / filename,
        root / "IntelliRehabDS" / "SkeletonData" / "Simplified" / filename,
        root / "IntelliRehabDS" / "SkeletonData" / "RawData" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    # Case-insensitive traversal on Linux/Colab
    if root.is_dir():
        curr = root
        for part in rel.parts:
            if not curr.is_dir():
                break
            matched_child = next(
                (c for c in curr.iterdir() if c.name.lower() == part.lower()),
                None,
            )
            if matched_child is None:
                break
            curr = matched_child
        if curr.is_file():
            return curr

    return root / rel


def load_intelli_rehab_sample(
    manifest_row: dict[str, str],
    target_row: dict[str, str],
    intelli_rehab_root: str | Path,
    *,
    relative_to_initial_spine_base: bool = True,
) -> dict[str, Any]:
    """Load one IntelliRehabDS sequence with its multi-task classification and quality targets."""
    sample_id = manifest_row.get("sample_id", "").strip()
    if sample_id != target_row.get("sample_id", "").strip():
        raise ValueError(
            f"sample_id mismatch: manifest={sample_id!r}, "
            f"targets={target_row.get('sample_id')!r}"
        )

    root = Path(intelli_rehab_root)
    relative_kinect_path = manifest_row.get("kinect_path", "").strip()
    if not relative_kinect_path:
        raise ValueError(f"{sample_id}: missing kinect_path in manifest")

    full_kinect_path = resolve_intelli_rehab_path(root, relative_kinect_path)
    xyz = load_intelli_rehab_xyz(full_kinect_path)

    xyz_origin_offset = None
    xyz_transform = "none"
    if relative_to_initial_spine_base:
        xyz_origin_offset = xyz[0][0]
        xyz = offset_to_initial_spine_base(xyz)
        xyz_transform = "initial_spine_base_offset"

    targets: dict[str, str | None] = {}
    target_masks: dict[str, bool] = {}
    target_resolution: dict[str, str] = {}

    for field in MTL_TARGET_FIELDS:
        raw_val = (target_row.get(f"{field}_target") or "").strip() or None
        mask_text = (target_row.get(f"{field}_mask") or "false").strip().lower()
        resolution = (target_row.get(f"{field}_resolution") or "unlabeled").strip()
        if mask_text not in {"true", "false"}:
            raise ValueError(f"{sample_id}: invalid {field}_mask {mask_text!r}")
        mask = mask_text == "true"
        if mask != (raw_val is not None):
            raise ValueError(
                f"{sample_id}: {field} target/mask disagree "
                f"(target={raw_val!r}, mask={mask})"
            )
        targets[field] = raw_val
        target_masks[field] = mask
        target_resolution[field] = resolution

    quality_mask_text = (target_row.get("quality_mask") or "false").strip().lower()
    has_quality = quality_mask_text == "true"
    raw_quality_str = (target_row.get("quality_target") or "").strip()
    quality_target = float(raw_quality_str) if (has_quality and raw_quality_str) else 0.0
    target_masks["quality"] = has_quality

    return {
        "sample_id": sample_id,
        "dataset": "intelli_rehab",
        "group": manifest_row.get("group", ""),
        "subject_token": manifest_row.get("subject_token", ""),
        "subject_id": manifest_row.get("subject_id", ""),
        "gesture_code": manifest_row.get("gesture_code", ""),
        "exercise_code": manifest_row.get("exercise_code", ""),
        "position": manifest_row.get("position", ""),
        "correct_label": manifest_row.get("correct_label", ""),
        "xyz": xyz,
        "xyz_shape": (len(xyz), JOINT_COUNT, 3),
        "xyz_transform": xyz_transform,
        "xyz_origin_offset": xyz_origin_offset,
        "quality_target": quality_target,
        "quality_mask": has_quality,
        "targets": targets,
        "target_masks": target_masks,
        "target_resolution": target_resolution,
    }


def validate_intelli_rehab_manifest(
    manifest_path: str | Path,
    intelli_rehab_root: str | Path,
    *,
    targets_path: str | Path | None = None,
    split_path: str | Path | None = None,
    check_all_frames: bool = True,
    sample_limit: int | None = None,
) -> dict[str, Any]:
    """Validate IntelliRehabDS manifest, Method 2 MTL targets preview, and subject splits."""
    manifest_path = Path(manifest_path)
    intelli_rehab_root = Path(intelli_rehab_root)

    if not manifest_path.is_file():
        raise FileNotFoundError(f"IntelliRehabDS manifest not found: {manifest_path}")
    if not intelli_rehab_root.is_dir():
        raise FileNotFoundError(
            f"IntelliRehabDS root directory not found: {intelli_rehab_root}"
        )

    required_columns = {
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
    }

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"{manifest_path}: missing CSV header")
        missing_columns = required_columns.difference(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"{manifest_path}: missing columns {sorted(missing_columns)}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"{manifest_path}: manifest is empty")

    sample_ids = [r["sample_id"] for r in rows]
    duplicates = [sid for sid, count in Counter(sample_ids).items() if count > 1]
    if duplicates:
        raise ValueError(f"duplicate sample_id values in manifest: {duplicates[:5]}")

    status_counts = Counter(r["status"] for r in rows)
    group_counts = Counter(r["group"] for r in rows)
    exercise_counts = Counter(r["exercise_code"] for r in rows)
    position_counts = Counter(r["position"] for r in rows)

    targets_by_id: dict[str, dict[str, str]] = {}
    target_distributions: dict[str, Counter[str]] = {
        field: Counter() for field in MTL_TARGET_FIELDS
    }
    if targets_path is not None:
        t_path = Path(targets_path)
        if t_path.is_file():
            with t_path.open("r", encoding="utf-8-sig", newline="") as tf:
                for tr in csv.DictReader(tf):
                    sid = tr["sample_id"]
                    if sid in targets_by_id:
                        raise ValueError(f"{t_path}: duplicate sample_id {sid}")
                    targets_by_id[sid] = tr
                    for field in MTL_TARGET_FIELDS:
                        if tr.get(f"{field}_mask", "").strip().lower() == "true":
                            val = tr.get(f"{field}_target", "").strip()
                            if val not in TASK_MAPPINGS[field]:
                                raise ValueError(
                                    f"{sid}: invalid {field}_target {val!r}"
                                )
                            target_distributions[field][val] += 1

    split_counts: Counter[str] = Counter()
    subject_split_map: dict[str, str] = {}
    if split_path is not None:
        s_path = Path(split_path)
        if s_path.is_file():
            with s_path.open("r", encoding="utf-8-sig", newline="") as sf:
                for sr in csv.DictReader(sf):
                    sid = sr["sample_id"]
                    sub_id = sr["subject_id"]
                    sp = sr["split"]
                    if sp not in {"train", "validation", "test"}:
                        raise ValueError(
                            f"{s_path}: unexpected split name {sp!r} for {sid}"
                        )
                    split_counts[sp] += 1
                    if sub_id in subject_split_map and subject_split_map[sub_id] != sp:
                        raise ValueError(
                            f"{s_path}: subject {sub_id} assigned to multiple splits: "
                            f"{subject_split_map[sub_id]} vs {sp}"
                        )
                    subject_split_map[sub_id] = sp

    valid_rows = [r for r in rows if r.get("status") == "ok"]
    if not valid_rows:
        raise ValueError("manifest contains 0 samples with status == 'ok'")

    if targets_by_id:
        valid_ids = {r["sample_id"] for r in valid_rows}
        missing_in_targets = valid_ids - targets_by_id.keys()
        if missing_in_targets:
            raise ValueError(
                f"{len(missing_in_targets)} valid samples missing in targets preview: "
                f"{sorted(missing_in_targets)[:5]}"
            )

    rows_to_check = valid_rows[:sample_limit] if sample_limit else valid_rows

    total_frames = 0
    frame_counts: list[int] = []
    quality_scores: list[float] = []

    for r in rows_to_check:
        sid = r["sample_id"]
        rel_kinect = r.get("kinect_path", "").strip()
        if not rel_kinect:
            raise ValueError(f"{sid}: missing kinect_path in valid sample")

        full_kinect = resolve_intelli_rehab_path(intelli_rehab_root, rel_kinect)
        if not full_kinect.is_file():
            raise FileNotFoundError(f"{sid}: Kinect file not found: {full_kinect}")

        q_norm_str = r.get("quality_score_normalized", "").strip()
        if q_norm_str:
            q_val = float(q_norm_str)
            if not (0.0 <= q_val <= 1.05):
                raise ValueError(
                    f"{sid}: quality_score_normalized {q_val} out of range [0, 1]"
                )
            quality_scores.append(q_val)

        if check_all_frames:
            frames = load_intelli_rehab_xyz(full_kinect)
            n_frames = len(frames)
            frame_counts.append(n_frames)
            total_frames += n_frames
            if targets_by_id and sid in targets_by_id:
                sample = load_intelli_rehab_sample(
                    r, targets_by_id[sid], intelli_rehab_root
                )
                if sample["sample_id"] != sid:
                    raise ValueError(f"{sid}: loaded sample_id mismatch")
        else:
            manifest_fc = int(r.get("kinect_frame_count") or 0)
            frame_counts.append(manifest_fc)
            total_frames += manifest_fc

    sub_split_counts = Counter(subject_split_map.values()) if subject_split_map else {}

    return {
        "sample_count": len(rows),
        "valid_sample_count": len(valid_rows),
        "checked_sample_count": len(rows_to_check),
        "status_counts": dict(status_counts),
        "group_counts": dict(group_counts),
        "exercise_counts": dict(exercise_counts),
        "position_counts": dict(position_counts),
        "total_kinect_frames": total_frames,
        "min_frames": min(frame_counts) if frame_counts else 0,
        "max_frames": max(frame_counts) if frame_counts else 0,
        "avg_frames": (total_frames / len(frame_counts)) if frame_counts else 0.0,
        "quality_stats": {
            "count": len(quality_scores),
            "min": min(quality_scores) if quality_scores else None,
            "max": max(quality_scores) if quality_scores else None,
            "mean": (sum(quality_scores) / len(quality_scores)) if quality_scores else None,
        },
        "target_distributions": {
            k: dict(v) for k, v in target_distributions.items()
        },
        "targets_checked": bool(targets_by_id),
        "split_counts": dict(split_counts),
        "subject_split_counts": dict(sub_split_counts),
    }


__all__ = [
    "EXPECTED_SIMPLIFIED_VALUES_PER_FRAME",
    "IRDS_GESTURE_TO_EXERCISE",
    "JOINT_COUNT",
    "JOINT_NAMES",
    "load_intelli_rehab_sample",
    "load_intelli_rehab_xyz",
    "resolve_intelli_rehab_path",
    "validate_intelli_rehab_manifest",
]
