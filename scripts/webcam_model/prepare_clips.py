#!/usr/bin/env python3
"""Đọc KERAAL/IntelliRehabDS/KiMoRe và video webcam, ghi các lần tập 90 frame ra cache.

Chỉ ĐỌC dữ liệu gốc; kết quả nằm trong ``outputs/webcam_model/`` (không commit):
* ``real_clips.npz``   - lần tập của KERAAL (CTK, ELK, RTK), IRDS (SFE) và góc của KiMoRe
* ``webcam_clips.npz`` - từng lần tập trong video webcam, tách bằng đúng bộ tách của ứng dụng

Ví dụ:
    python scripts/webcam_model/prepare_clips.py --part real --keraal-root ... --irds-root ... --kimore-root ...
    python scripts/webcam_model/prepare_clips.py --part webcam --video-dir "C:/.../Video test bài tập"
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import unicodedata
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from rehab_mtl.datasets.synthetic_errors import resample_clip  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "webcam_model"
DATA = PROJECT_ROOT / "data"
FIELDS = ("exercise_error_class", "global_evaluation", "error_type", "severity", "body_part")
WEBCAM_EXERCISES = ("ELK", "RTK", "SFE")


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {row["sample_id"]: row for row in csv.DictReader(file)}


def _load(job):
    kind, manifest, target, split, root = job
    from rehab_mtl.datasets.intelli_rehab import load_intelli_rehab_sample
    from rehab_mtl.datasets.keraal import load_keraal_mtl_sample
    from rehab_mtl.datasets.kimore import load_kimore_sample

    loader = {"keraal": load_keraal_mtl_sample, "irds": load_intelli_rehab_sample, "kimore": load_kimore_sample}[kind]
    sample = loader(manifest, target, root, relative_to_initial_spine_base=True)
    xyz = np.asarray(sample["xyz"], dtype=np.float32).reshape(-1, 25, 3)
    if len(xyz) < 10 or not np.isfinite(xyz).all():
        return None
    row = {
        "id": manifest["sample_id"], "source": kind, "split": split, "exercise": manifest["exercise_code"],
        "quality": float(sample.get("quality_target") or 0.0) if kind == "kimore" else -1.0,
        "xyz": resample_clip(xyz).astype(np.float32),
    }
    for field in FIELDS:
        row[field] = (sample["targets"].get(field) or "") if sample["target_masks"].get(field) else ""
    return row


def save_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{key: np.asarray([row[key] for row in rows]) for key in rows[0]})
    print(f"Đã ghi {len(rows)} lần tập vào {path}")


def prepare_real(args) -> None:
    jobs = []
    for kind, prefix, root in (
        ("keraal", DATA / "keraal" / "keraal", args.keraal_root),
        ("irds", DATA / "IntelliRehabDS" / "intelli_rehab", args.irds_root),
        ("kimore", DATA / "kimore" / "kimore", args.kimore_root),
    ):
        if root is None or not root.is_dir():
            raise SystemExit(f"Không tìm thấy thư mục {kind}: {root}")
        manifest, target, split = (
            read_rows(Path(f"{prefix}_{name}.csv")) for name in ("manifest", "targets_preview", "subject_split_preview")
        )
        jobs += [(kind, manifest[i], target[i], row["split"], root) for i, row in split.items() if i in target]
    with Pool(args.workers) as pool:
        rows = pool.map(_load, jobs, chunksize=8)
    kept = [row for row in rows if row is not None]
    print(f"Bỏ {len(rows) - len(kept)} lần tập quá ngắn hoặc hỏng")
    save_rows(args.output_dir / "real_clips.npz", kept)


def person_of(video_key: str) -> str:
    """Người tập suy từ tên file, dạng chuẩn ``<BÀI>-<Tên>-<Correct|ErrorN|Other>...``."""
    name = "".join(
        c for c in unicodedata.normalize("NFD", video_key.split("/")[-1].lower()) if unicodedata.category(c) != "Mn"
    )
    standard = re.match(r"[a-z]{3}-([^\W\d_]+)\d*-(?:correct|error|other)", name)
    if standard and standard.group(1) != "video":
        return standard.group(1)
    if "elk-video" in name:  # cùng một video mẫu, lưu dưới hai tên
        return "video02"
    for person in ("hoangtu", "quan", "danh", "video02"):
        if person in name:
            return person
    if re.search(r"-tu\d*", name):
        return "tu"
    return "khac"


def prepare_webcam(args) -> None:
    import assess_exercise
    import evaluate_labeled_videos as evaluator

    parsed = evaluator.build_arg_parser().parse_args(["--model", "unused"])
    label_path = args.labels or args.video_dir / "labels.csv"
    labels = evaluator.load_label_csv(label_path) if label_path.is_file() else {}
    captured: list = []
    original = assess_exercise.evaluate_attempt

    def capture(recorder, model, video_args, descriptions):
        attempt = {"duration_seconds": recorder.duration}
        try:
            visible = recorder.visible_frames / max(len(recorder), 1)
            if recorder.duration < assess_exercise.MIN_CLIP_SECONDS or visible < assess_exercise.MIN_VISIBLE_RATIO:
                raise ValueError("lần tập quá ngắn hoặc thiếu khớp")
            captured.append(recorder.sequence_for_angles(max_gap_seconds=video_args.max_gap_seconds))
        except ValueError as error:
            attempt["skipped"] = str(error)
        return attempt

    assess_exercise.evaluate_attempt = capture
    rows = []
    try:
        for video in evaluator.discover_videos(args.video_dir, allowed_exercises=None):
            key = unicodedata.normalize("NFC", evaluator._relative_key(video, args.video_dir))
            truth = labels.get(key) or evaluator.guess_label(video, evaluator.infer_expected_exercise(video, args.video_dir))
            if truth["exercise"] not in WEBCAM_EXERCISES:
                continue
            skeleton = evaluator.load_skeleton(
                video, key, cache_dir=args.skeleton_cache, min_visibility=parsed.min_visibility,
                camera_pitch=parsed.camera_pitch, refresh=False,
            )
            if skeleton is None:
                continue
            captured.clear()
            evaluator.assess_skeleton_frames(
                *skeleton, expected_exercise=truth["exercise"], model=None, descriptions={}, base_args=parsed
            )
            for index, xyz in enumerate(captured):
                rows.append(
                    {"id": f"{key}#{index}", "video": key, "person": person_of(key), "exercise": truth["exercise"],
                     "label": truth["label"], "xyz": resample_clip(xyz).astype(np.float32)}
                )
    finally:
        assess_exercise.evaluate_attempt = original
    save_rows(args.output_dir / "webcam_clips.npz", rows)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("real", "webcam"), required=True)
    parser.add_argument("--keraal-root", type=Path)
    parser.add_argument("--irds-root", type=Path)
    parser.add_argument("--kimore-root", type=Path)
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--labels", type=Path, help="CSV nhãn (video, exercise, label, note)")
    parser.add_argument("--skeleton-cache", type=Path, default=PROJECT_ROOT / "outputs" / "skeleton_cache")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.part == "real":
        prepare_real(args)
    elif args.video_dir is None:
        parser.error("--part webcam cần --video-dir")
    else:
        prepare_webcam(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
