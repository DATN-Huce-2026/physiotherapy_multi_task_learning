#!/usr/bin/env python3
"""Trích xuất khung xương MediaPipe 3D (pose_world_landmarks -> Kinect 25 khớp) từ video MP4 gốc của KERAAL.

Mỗi video hợp lệ trong `data/keraal/keraal_manifest.csv` được chạy qua đúng pipeline
MediaPipe của `assess_exercise.py` (`SkeletonRecorder` + `mediapipe_world_to_kinect`)
và lưu thành file `.npy` shape `[T, 25, 3]` (float32) để dùng khi train chung với Kinect 3D.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import urllib.request
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")
warnings.filterwarnings("ignore", message=".*SymbolDatabase.GetPrototype.*")

import cv2
import mediapipe as mp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rehab_mtl.inference.mediapipe_to_kinect import DEFAULT_CAMERA_PITCH_DEG  # noqa: E402
from rehab_mtl.inference.recorder import SkeletonRecorder  # noqa: E402

POSE_LANDMARKER_FULL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
DEFAULT_TASK_MODEL_PATH = Path("/tmp/pose_landmarker_full.task") if sys.platform != "win32" else (
    PROJECT_ROOT / "artifacts" / "pose_landmarker_full.task"
)


def _ensure_pose_task_model(model_path: Path = DEFAULT_TASK_MODEL_PATH) -> Path:
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"--> Downloading MediaPipe PoseLandmarker model to: {model_path}")
    urllib.request.urlretrieve(POSE_LANDMARKER_FULL_URL, str(model_path))
    return model_path

if sys.platform == "win32" and isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _resolve_keraal_root(raw_root: Path) -> Path:
    if (raw_root / "group1A").is_dir() or (raw_root / "group3").is_dir():
        return raw_root
    for candidate in (raw_root / raw_root.name, raw_root / "KERAAL", raw_root / "keraal"):
        if (candidate / "group1A").is_dir() or (candidate / "group3").is_dir():
            return candidate
    return raw_root


def _resolve_video_path(keraal_root: Path, rel_video: str) -> Path | None:
    rel = Path(rel_video)
    direct = keraal_root / rel
    if direct.is_file():
        return direct
    # Case-insensitive fallback on Linux/Colab
    curr = keraal_root
    for part in rel.parts:
        if not curr.is_dir():
            return None
        matched = next((c for c in curr.iterdir() if c.name.lower() == part.lower()), None)
        if matched is None:
            return None
        curr = matched
    return curr if curr.is_file() else None


def extract_single_video(
    video_path: Path,
    *,
    min_visibility: float,
    camera_pitch: float,
    task_model_path: Path | None = None,
) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    video_fps = raw_fps if (np.isfinite(raw_fps) and raw_fps > 0.0) else 30.0
    recorder = SkeletonRecorder(min_visibility=min_visibility, pitch_deg=camera_pitch)

    frame_idx = 0
    try:
        if hasattr(mp, "solutions"):
            with mp.solutions.pose.Pose(model_complexity=1) as pose:
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    timestamp = frame_idx / video_fps
                    frame_idx += 1
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    results = pose.process(rgb)
                    recorder.add(timestamp, results)
        else:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision as mp_vision

            resolved_task = _ensure_pose_task_model(task_model_path or DEFAULT_TASK_MODEL_PATH)
            options = mp_vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(resolved_task)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=1,
            )
            prev_ts_ms = -1
            with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    timestamp = frame_idx / video_fps
                    ts_ms = max(prev_ts_ms + 1, int(round(timestamp * 1000.0)))
                    prev_ts_ms = ts_ms
                    frame_idx += 1
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res: Any = landmarker.detect_for_video(mp_image, ts_ms)
                    world_list = getattr(res, "pose_world_landmarks", None) or []
                    wrapped = (
                        SimpleNamespace(pose_world_landmarks=SimpleNamespace(landmark=world_list[0]))
                        if world_list
                        else None
                    )
                    recorder.add(timestamp, wrapped)
    finally:
        cap.release()

    try:
        return recorder.sequence_for_angles()
    except ValueError:
        return recorder.sequence(fps=video_fps)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe world skeleton .npy sequences from KERAAL MP4 videos."
    )
    parser.add_argument(
        "--keraal-root",
        type=Path,
        required=True,
        help="Root directory of KERAAL dataset (containing group1A, group2A, group3)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "keraal" / "keraal_manifest.csv",
        help="Path to keraal_manifest.csv",
    )
    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "keraal" / "keraal_subject_split_preview.csv",
        help="Path to keraal_subject_split_preview.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save <sample_id>.npy files (default: <keraal-root>/mediapipe_world)",
    )
    parser.add_argument(
        "--exercises",
        nargs="+",
        default=["CTK", "ELK", "RTK"],
        choices=["CTK", "ELK", "RTK"],
        help="Exercises to extract (default: CTK ELK RTK)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "test"],
        choices=["train", "validation", "test"],
        help="Splits to extract (default: train validation test)",
    )
    parser.add_argument("--min-visibility", type=float, default=0.5)
    parser.add_argument("--camera-pitch", type=float, default=DEFAULT_CAMERA_PITCH_DEG)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    keraal_root = _resolve_keraal_root(args.keraal_root)
    output_dir = args.output_dir or (keraal_root / "mediapipe_world")
    output_dir.mkdir(parents=True, exist_ok=True)

    with args.splits_csv.open("r", encoding="utf-8-sig", newline="") as sf:
        split_map = {r["sample_id"].strip(): r["split"].strip() for r in csv.DictReader(sf)}

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as mf:
        rows = list(csv.DictReader(mf))

    allowed_ex = set(args.exercises)
    allowed_splits = set(args.splits)
    targets = [
        r
        for r in rows
        if r.get("exercise_code") in allowed_ex
        and split_map.get(r["sample_id"]) in allowed_splits
        and (r.get("video_path") or "").strip()
    ]

    print(f"--> KERAAL Root : {keraal_root}")
    print(f"--> Output Dir  : {output_dir}")
    print(f"--> Videos      : {len(targets)} (exercises={sorted(allowed_ex)}, splits={sorted(allowed_splits)})")

    saved = 0
    skipped_existing = 0
    missing_video = 0
    failed = 0

    for idx, row in enumerate(targets, start=1):
        sid = row["sample_id"]
        out_path = output_dir / f"{sid}.npy"
        if out_path.is_file() and not args.overwrite:
            skipped_existing += 1
            continue

        video_path = _resolve_video_path(keraal_root, row["video_path"].strip())
        if video_path is None:
            missing_video += 1
            continue

        try:
            seq = extract_single_video(
                video_path,
                min_visibility=args.min_visibility,
                camera_pitch=args.camera_pitch,
            )
            np.save(out_path, seq.astype(np.float32), allow_pickle=False)
            saved += 1
        except Exception as exc:
            failed += 1
            print(f"  [WARN] {sid}: {exc}")

        if idx % 50 == 0 or idx == len(targets):
            print(
                f"  [{idx:3d}/{len(targets):3d}] saved={saved}, "
                f"cached={skipped_existing}, missing={missing_video}, failed={failed}"
            )

    print(
        f"\n[DONE] saved={saved}, cached={skipped_existing}, "
        f"missing_video={missing_video}, failed={failed}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
