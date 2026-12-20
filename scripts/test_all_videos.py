#!/usr/bin/env python3
"""Chạy test hàng loạt toàn bộ video trong thư mục `video_test` bằng model đã train.

Script tự động:
1. Tìm model mới nhất trong `artifacts/Model v*/best_model.pt` (hoặc nhận `--model`).
2. Quét toàn bộ video trong thư mục `video_test` (tự suy ra mã bài tập từ tên thư mục con
   như `ELK`, `RTK`, `SAL`, `SAR`, `SFE`, `SFL`, `SFR`, `CTK` hoặc tiền tố tên file).
3. Load model 1 lần duy nhất, chạy đánh giá cho từng video theo đúng pipeline của
   `scripts/assess_exercise.py` (reset bộ dò khung xương MediaPipe ở mỗi video để kết quả
   độc lập tuyệt đối giữa các video).
4. Ghi bảng kết quả tổng hợp & chi tiết ra thư mục `outputs/`:
   - File bảng Markdown (`.md`): đọc trực tiếp rất trực quan trên VS Code / IDE.
   - File bảng Excel CSV (`.csv`, chuẩn UTF-8 BOM): mở trực tiếp bằng Microsoft Excel không lỗi font.
   - File dữ liệu JSON (`.json`): lưu đầy đủ xác suất các nhánh (heads) để đối chiếu sâu khi cần.

Cách dùng nhanh:
    python scripts/test_all_videos.py
    python scripts/test_all_videos.py --model "artifacts/Model v15/best_model.pt"
    python scripts/test_all_videos.py --model "Model v12" --video-mode auto
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
import os
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# Giảm log rác từ C++ MediaPipe / TensorFlow Lite và cảnh báo protobuf cũ
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")
warnings.filterwarnings("ignore", message=".*SymbolDatabase.GetPrototype.*")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from rehab_mtl.inference.assessment import (  # noqa: E402
    BODY_PART_VI,
    DEFAULT_CONDITIONED_WRONG_EXERCISE_CONFIDENCE,
    DEFAULT_MIN_ERROR_CONFIDENCE,
    DEFAULT_PASS_SCORE,
    LEGACY_8_EXERCISE_LABELS,
    SEVERITY_VI,
    TASK_LABELS,
    load_descriptions,
)
from rehab_mtl.inference.mediapipe_to_kinect import DEFAULT_CAMERA_PITCH_DEG  # noqa: E402

if sys.platform == "win32" and isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

VALID_EXERCISES: tuple[str, ...] = TASK_LABELS["exercise"]
ALL_KNOWN_EXERCISE_CODES: tuple[str, ...] = LEGACY_8_EXERCISE_LABELS
VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".m4v",
    ".wmv",
)
_MALFORMED_VIDEO_SUFFIX_RE = re.compile(
    r"(?:\.|[-_a-z0-9])(mp4|avi|mov|mkv|webm|m4v|wmv)$",
    re.IGNORECASE,
)
_MODEL_VERSION_RE = re.compile(r"^model\s*v(\d+)$", re.IGNORECASE)


def is_video_file(path: Path) -> bool:
    """Kiểm tra file có phải video cần test hay không (kể cả tên bị thiếu dấu chấm như `-v14mp4`)."""
    if not path.is_file() or path.name.startswith("."):
        return False
    suffix = path.suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        return True
    if suffix in {".json", ".csv", ".md", ".txt", ".py", ".pt", ".pth", ".yaml", ".yml", ".ini"}:
        return False
    return bool(_MALFORMED_VIDEO_SUFFIX_RE.search(path.name))


def discover_videos(
    video_dir: Path,
    *,
    allowed_exercises: set[str] | None = None,
) -> list[Path]:
    """Quét đệ quy toàn bộ video trong `video_dir` theo thứ tự ổn định."""
    if not video_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục video_test: {video_dir}")
    if video_dir.is_file():
        return [video_dir]

    videos = [p for p in video_dir.rglob("*") if is_video_file(p)]
    videos.sort(key=lambda p: tuple(part.lower() for part in p.relative_to(video_dir).parts))

    if allowed_exercises:
        normalized = {code.upper() for code in allowed_exercises}
        videos = [
            p
            for p in videos
            if (infer_expected_exercise(p, video_dir) or "").upper() in normalized
        ]
    return videos


def infer_expected_exercise(
    video_path: Path,
    video_dir: Path | None = None,
    *,
    valid_exercises: tuple[str, ...] | set[str] | None = None,
) -> str | None:
    """Tự suy luận mã bài tập (mặc định theo bộ 4 bài `CTK`, `ELK`, `RTK`, `SFE`) từ đường dẫn."""
    valid_set = set(valid_exercises if valid_exercises is not None else VALID_EXERCISES)

    # 1. Ưu tiên tên thư mục cha gần nhất nằm trong `video_dir`
    if video_dir is not None and video_dir.is_dir():
        try:
            rel_parts = video_path.relative_to(video_dir).parts[:-1]
            for folder_name in reversed(rel_parts):
                candidate = folder_name.strip().upper()
                if candidate in valid_set:
                    return candidate
        except ValueError:
            pass

    parent_name = video_path.parent.name.strip().upper()
    if parent_name in valid_set:
        return parent_name

    # 2. Dự phòng: lấy tiền tố đầu tên file (ví dụ `ELK-Danh01-Error1.mp4` -> `ELK`)
    tokens = re.split(r"[-_.\s]+", video_path.stem)
    if tokens:
        first_token = tokens[0].strip().upper()
        if first_token in valid_set:
            return first_token

    return None


def find_latest_model(artifacts_dir: Path) -> Path:
    """Tìm checkpoint `best_model.pt` của phiên bản `Model vX` mới nhất trong `artifacts/`."""
    best_version = -1
    best_ckpt: Path | None = None
    if artifacts_dir.is_dir():
        for child in artifacts_dir.iterdir():
            if not child.is_dir():
                continue
            ckpt = child / "best_model.pt"
            if not ckpt.is_file():
                continue
            match = _MODEL_VERSION_RE.match(child.name.strip())
            if match:
                version = int(match.group(1))
                if version > best_version:
                    best_version = version
                    best_ckpt = ckpt
    if best_ckpt is not None:
        return best_ckpt
    return artifacts_dir / "Model v15" / "best_model.pt"


def resolve_model_path(model_arg: str | Path | None, project_root: Path = PROJECT_ROOT) -> Path:
    """Cho phép truyền đường dẫn `.pt`, thư mục chứa `best_model.pt`, hoặc tên ngắn `Model v15`."""
    artifacts_dir = project_root / "artifacts"
    if model_arg is None:
        resolved = find_latest_model(artifacts_dir)
    else:
        raw = Path(model_arg)
        candidates = [
            raw,
            raw / "best_model.pt",
            project_root / raw,
            project_root / raw / "best_model.pt",
            artifacts_dir / str(model_arg),
            artifacts_dir / str(model_arg) / "best_model.pt",
        ]
        resolved = next((c for c in candidates if c.is_file()), raw)

    if not resolved.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file trọng số model: {resolved} "
            f"(hãy kiểm tra tham số --model, ví dụ: --model \"artifacts/Model v15/best_model.pt\")"
        )
    return resolved.resolve()


def make_model_slug(model_path: Path) -> str:
    """Tạo hậu tố tên file gọn gàng từ đường dẫn model (ví dụ `Model_v15`)."""
    generic_stems = {"best_model", "last_model", "model", "checkpoint", "weights"}
    parent_name = model_path.parent.name.strip()
    stem = model_path.stem.strip()

    if stem.lower() in generic_stems and parent_name:
        raw_label = parent_name
    elif parent_name and parent_name.lower() != "artifacts":
        raw_label = f"{parent_name}_{stem}"
    else:
        raw_label = stem

    slug = re.sub(r"[^\w\-]+", "_", raw_label, flags=re.UNICODE).strip("_")
    return slug or "model"


def extract_video_skeleton(
    video_path: Path,
    *,
    min_visibility: float,
    camera_pitch: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Chạy MediaPipe trên cả video; trả (timestamps [T], frames Kinect [T, 25, 3]).

    Frame không đủ khớp được lưu NaN (giống SkeletonRecorder). Trả None nếu không mở
    được video.
    """
    import cv2
    import mediapipe as mp

    from rehab_mtl.inference.recorder import usable_kinect_frame

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    orient_meta = int(cap.get(getattr(cv2, "CAP_PROP_ORIENTATION_META", -1)) or 0)
    orient_auto = bool(cap.get(getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", -1)))
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0) else 30.0
    rotations = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }

    pose = mp.solutions.pose.Pose(model_complexity=1)
    timestamps: list[float] = []
    frames: list[np.ndarray] = []
    missing = np.full((25, 3), np.nan, dtype=np.float32)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not orient_auto and orient_meta in rotations:
                frame = cv2.rotate(frame, rotations[orient_meta])
            results: Any = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            kinect_frame = usable_kinect_frame(results, min_visibility, camera_pitch)
            timestamps.append(len(timestamps) / fps)
            frames.append(missing if kinect_frame is None else kinect_frame)
    finally:
        cap.release()
        pose.close()
    if not frames:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 25, 3), dtype=np.float32)
    return np.asarray(timestamps, dtype=np.float64), np.stack(frames).astype(np.float32)


def assess_skeleton_frames(
    timestamps: np.ndarray,
    frames: np.ndarray,
    *,
    expected_exercise: str | None,
    model: Any,
    descriptions: dict[str, Any],
    base_args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Tách lần tập (auto) hoặc coi cả chuỗi là 1 lần tập (clip) rồi chấm điểm."""
    from assess_exercise import MIN_CLIP_SECONDS, evaluate_attempt
    from rehab_mtl.inference.attempt_detector import AutoAttemptDetector
    from rehab_mtl.inference.recorder import SkeletonRecorder

    video_args = copy.copy(base_args)
    video_args.exercise = expected_exercise
    # Nếu người dùng bật --exercise-mode selected nhưng video không xác định được bài giao,
    # tự lùi về verify để không làm gián đoạn cả batch.
    if video_args.exercise_mode == "selected" and expected_exercise is None:
        video_args.exercise_mode = "verify"

    auto_mode = video_args.video_mode == "auto"
    recorder = SkeletonRecorder(video_args.min_visibility, video_args.camera_pitch)
    fallback_recorder = (
        SkeletonRecorder(video_args.min_visibility, video_args.camera_pitch)
        if auto_mode
        else None
    )
    detector = (
        AutoAttemptDetector(
            min_attempt_seconds=MIN_CLIP_SECONDS,
            max_attempt_seconds=video_args.max_seconds,
        )
        if auto_mode
        else None
    )

    state = "idle" if auto_mode else "recording"
    attempts: list[dict[str, Any]] = []

    def finish_attempt(skip_reason: str | None = None) -> None:
        if skip_reason:
            vis_ratio = recorder.visible_frames / len(recorder) if len(recorder) else 0.0
            attempt = {
                "duration_seconds": round(recorder.duration, 2),
                "visible_ratio": round(vis_ratio, 3),
                "skipped": skip_reason,
            }
        else:
            attempt = evaluate_attempt(recorder, model, video_args, descriptions)
        attempts.append(attempt)
        recorder.reset()

    for now, stored in zip(timestamps, frames):
        now = float(now)
        kinect_frame = stored if np.isfinite(stored).all() else None
        if fallback_recorder is not None:
            fallback_recorder.add_frame(now, kinect_frame)

        if detector is not None:
            was_recording = detector.state == "recording"
            event = detector.update(now, kinect_frame)
            if event == "start":
                recorder.reset()
                for frame_time, pre_frame in detector.consume_pre_roll():
                    recorder.add_frame(frame_time, pre_frame)
            elif was_recording:
                recorder.add_frame(now, kinect_frame)
            if event == "end":
                finish_attempt()
            elif event == "timeout":
                finish_attempt("Chưa trở về tư thế ban đầu trước thời gian tối đa")
        elif state == "recording":
            recorder.add_frame(now, kinect_frame)
            if recorder.duration >= video_args.max_seconds:
                finish_attempt()
                state = "done"
                break

    if detector is not None and detector.state == "recording" and len(recorder):
        finish_attempt()
    elif state == "recording" and len(recorder):
        finish_attempt()

    if fallback_recorder is not None and not attempts and len(fallback_recorder):
        attempts.append(evaluate_attempt(fallback_recorder, model, video_args, descriptions))

    if not attempts:
        attempts.append(
            {
                "duration_seconds": 0.0,
                "visible_ratio": 0.0,
                "skipped": "Video không đọc được frame hợp lệ nào",
            }
        )
    return attempts


def assess_single_video(
    video_path: Path,
    *,
    expected_exercise: str | None,
    model: Any,
    descriptions: dict[str, Any],
    base_args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Chạy trích xuất khung xương MediaPipe và chấm điểm cho 1 video."""
    skeleton = extract_video_skeleton(
        video_path,
        min_visibility=base_args.min_visibility,
        camera_pitch=base_args.camera_pitch,
    )
    if skeleton is None:
        return [
            {
                "duration_seconds": 0.0,
                "visible_ratio": 0.0,
                "file_error": f"Không mở được file video: {video_path.name}",
            }
        ]
    timestamps, frames = skeleton
    return assess_skeleton_frames(
        timestamps,
        frames,
        expected_exercise=expected_exercise,
        model=model,
        descriptions=descriptions,
        base_args=base_args,
    )


def _format_head(head_predictions: dict[str, Any], task: str) -> str:
    item = head_predictions.get(task)
    if not isinstance(item, dict) or "label" not in item:
        return "-"
    conf = item.get("confidence")
    if isinstance(conf, (int, float)):
        return f"{item['label']} ({conf:.0%})"
    return str(item["label"])


def build_table_rows(
    video_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Chuyển danh sách kết quả thô của từng video thành các dòng bảng phẳng (flat rows)."""
    rows: list[dict[str, Any]] = []
    row_number = 0

    for item in video_records:
        video_name = item["video_name"]
        rel_path = item["relative_path"]
        expected_ex = item["expected_exercise"] or "Auto"
        attempts = item["attempts"]
        total_attempts = len(attempts)

        for idx, attempt in enumerate(attempts, start=1):
            row_number += 1
            rep_label = f"{idx}/{total_attempts}"
            duration_s = float(attempt.get("duration_seconds", 0.0))
            vis_ratio = float(attempt.get("visible_ratio", 0.0))

            if "file_error" in attempt:
                rows.append(
                    {
                        "stt": row_number,
                        "expected_exercise": expected_ex,
                        "video_name": video_name,
                        "relative_path": rel_path,
                        "rep": rep_label,
                        "duration_seconds": duration_s,
                        "visible_ratio_pct": round(vis_ratio * 100.0, 1),
                        "predicted_exercise": "-",
                        "predicted_conf_pct": None,
                        "predicted_display": "-",
                        "assessed_exercise": "-",
                        "assessed_conf_pct": None,
                        "assessed_display": "-",
                        "status_group": "SKIPPED",
                        "verdict": "LỖI FILE",
                        "passed": None,
                        "score": None,
                        "grade": "-",
                        "score_display": "-",
                        "correctness": None,
                        "quality": None,
                        "cq_display": "-",
                        "error_reason": "-",
                        "error_type": "-",
                        "error_conf_pct": None,
                        "error_code_display": "-",
                        "error_description": "-",
                        "body_part": "-",
                        "severity": "-",
                        "body_severity_display": "-",
                        "detail_note": str(attempt["file_error"]),
                        "head_global_evaluation": "-",
                        "head_exercise_error_class": "-",
                        "head_error_type": "-",
                        "head_severity": "-",
                        "head_body_part": "-",
                    }
                )
                continue

            if "skipped" in attempt:
                rows.append(
                    {
                        "stt": row_number,
                        "expected_exercise": expected_ex,
                        "video_name": video_name,
                        "relative_path": rel_path,
                        "rep": rep_label,
                        "duration_seconds": duration_s,
                        "visible_ratio_pct": round(vis_ratio * 100.0, 1),
                        "predicted_exercise": "-",
                        "predicted_conf_pct": None,
                        "predicted_display": "-",
                        "assessed_exercise": "-",
                        "assessed_conf_pct": None,
                        "assessed_display": "-",
                        "status_group": "SKIPPED",
                        "verdict": "BỎ QUA",
                        "passed": None,
                        "score": None,
                        "grade": "-",
                        "score_display": "-",
                        "correctness": None,
                        "quality": None,
                        "cq_display": "-",
                        "error_reason": "-",
                        "error_type": "-",
                        "error_conf_pct": None,
                        "error_code_display": "-",
                        "error_description": "-",
                        "body_part": "-",
                        "severity": "-",
                        "body_severity_display": "-",
                        "detail_note": str(attempt["skipped"]),
                        "head_global_evaluation": "-",
                        "head_exercise_error_class": "-",
                        "head_error_type": "-",
                        "head_severity": "-",
                        "head_body_part": "-",
                    }
                )
                continue

            assessment = attempt["assessment"]
            pred_ex = assessment.get("predicted_exercise") or assessment.get("exercise") or "-"
            pred_conf = assessment.get("predicted_exercise_confidence")
            if pred_conf is None:
                pred_conf = assessment.get("exercise_confidence")
            pred_conf_pct = round(float(pred_conf) * 100.0, 1) if pred_conf is not None else None
            pred_display = (
                f"{pred_ex} ({pred_conf_pct:.0f}%)" if pred_conf_pct is not None else str(pred_ex)
            )

            assessed_ex = assessment.get("exercise") or "-"
            assessed_conf = assessment.get("exercise_confidence")
            assessed_conf_pct = (
                round(float(assessed_conf) * 100.0, 1) if assessed_conf is not None else None
            )
            assessed_display = (
                f"{assessed_ex} ({assessed_conf_pct:.0f}%)"
                if assessed_conf_pct is not None
                else str(assessed_ex)
            )

            verdict = str(assessment.get("verdict") or "-")
            passed = assessment.get("passed")
            if passed is True:
                status_group = "CORRECT"
            elif passed is False:
                status_group = "INCORRECT"
            else:
                status_group = "LOW_CONF"

            score = assessment.get("score")
            grade = assessment.get("grade") or "-"
            score_display = f"{score:.1f} ({grade})" if isinstance(score, (int, float)) else "-"

            correctness = assessment.get("correctness")
            quality = assessment.get("quality")
            if isinstance(correctness, (int, float)):
                q_str = f"{quality:.1f}" if isinstance(quality, (int, float)) else "-"
                cq_display = f"{correctness:.1f} / {q_str}"
            else:
                cq_display = "-"

            error = assessment.get("error")
            warnings_list = list(assessment.get("warnings") or [])
            if isinstance(error, dict) and error:
                err_reason = str(error.get("reason") or "-")
                err_type = str(error.get("error_type") or "-")
                err_conf = error.get("error_type_confidence")
                err_conf_pct = round(float(err_conf) * 100.0, 1) if err_conf is not None else None
                err_code_display = (
                    f"{err_type} ({err_conf_pct:.0f}%)"
                    if err_conf_pct is not None
                    else err_type
                )
                err_desc = str(error.get("description") or "-")
                bp_raw = error.get("body_part")
                bp_conf = error.get("body_part_confidence")
                sev_raw = error.get("severity")
                sev_conf = error.get("severity_confidence")

                bp_label = BODY_PART_VI.get(bp_raw, bp_raw) if bp_raw else None
                sev_label = SEVERITY_VI.get(sev_raw, sev_raw) if sev_raw else None

                bp_part_str = (
                    f"{bp_label} ({bp_conf:.0%})"
                    if (bp_label and isinstance(bp_conf, (int, float)))
                    else (bp_label or "-")
                )
                sev_part_str = (
                    f"{sev_label} ({sev_conf:.0%})"
                    if (sev_label and isinstance(sev_conf, (int, float)))
                    else (sev_label or "-")
                )
                if bp_label and sev_label:
                    body_sev_display = f"{bp_part_str} | mức {sev_part_str}"
                elif sev_label:
                    body_sev_display = f"mức {sev_part_str}"
                else:
                    body_sev_display = bp_part_str

                notes: list[str] = []
                if error.get("message"):
                    notes.append(str(error["message"]))
                notes.extend(warnings_list)
                detail_note = " | ".join(notes) if notes else err_desc
            else:
                err_reason = "-"
                err_type = "-"
                err_conf_pct = None
                err_code_display = "-"
                err_desc = "-"
                bp_raw = None
                sev_raw = None
                body_sev_display = "-"
                detail_note = " | ".join(warnings_list) if warnings_list else "-"

            heads = assessment.get("head_predictions") or {}
            rows.append(
                {
                    "stt": row_number,
                    "expected_exercise": expected_ex,
                    "video_name": video_name,
                    "relative_path": rel_path,
                    "rep": rep_label,
                    "duration_seconds": duration_s,
                    "visible_ratio_pct": round(vis_ratio * 100.0, 1),
                    "predicted_exercise": pred_ex,
                    "predicted_conf_pct": pred_conf_pct,
                    "predicted_display": pred_display,
                    "assessed_exercise": assessed_ex,
                    "assessed_conf_pct": assessed_conf_pct,
                    "assessed_display": assessed_display,
                    "status_group": status_group,
                    "verdict": verdict,
                    "passed": passed,
                    "score": score,
                    "grade": grade,
                    "score_display": score_display,
                    "correctness": correctness,
                    "quality": quality,
                    "cq_display": cq_display,
                    "error_reason": err_reason,
                    "error_type": err_type,
                    "error_conf_pct": err_conf_pct,
                    "error_code_display": err_code_display,
                    "error_description": err_desc,
                    "body_part": bp_raw or "-",
                    "severity": sev_raw or "-",
                    "body_severity_display": body_sev_display,
                    "detail_note": detail_note,
                    "head_global_evaluation": _format_head(heads, "global_evaluation"),
                    "head_exercise_error_class": _format_head(heads, "exercise_error_class"),
                    "head_error_type": _format_head(heads, "error_type"),
                    "head_severity": _format_head(heads, "severity"),
                    "head_body_part": _format_head(heads, "body_part"),
                }
            )
    return rows


def summarize_rows(
    video_records: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Tính thống kê tổng quan và thống kê theo từng nhóm bài tập."""

    def _agg(sub_videos: int, sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        correct = sum(1 for r in sub_rows if r["status_group"] == "CORRECT")
        incorrect = sum(1 for r in sub_rows if r["status_group"] == "INCORRECT")
        low_conf = sum(1 for r in sub_rows if r["status_group"] == "LOW_CONF")
        skipped = sum(1 for r in sub_rows if r["status_group"] == "SKIPPED")
        scored_values = [
            float(r["score"]) for r in sub_rows if isinstance(r.get("score"), (int, float))
        ]
        avg_score = round(sum(scored_values) / len(scored_values), 1) if scored_values else None
        return {
            "total_videos": sub_videos,
            "total_attempts": len(sub_rows),
            "scored_attempts": correct + incorrect,
            "correct": correct,
            "incorrect": incorrect,
            "low_confidence": low_conf,
            "skipped": skipped,
            "mean_score": avg_score,
        }

    overall = _agg(len(video_records), rows)

    # Nhóm theo expected_exercise theo thứ tự xuất hiện
    exercise_order: list[str] = []
    videos_per_ex: dict[str, int] = {}
    for rec in video_records:
        ex = rec["expected_exercise"] or "Auto"
        if ex not in videos_per_ex:
            exercise_order.append(ex)
            videos_per_ex[ex] = 0
        videos_per_ex[ex] += 1

    by_exercise: dict[str, dict[str, Any]] = {}
    for ex in exercise_order:
        ex_rows = [r for r in rows if r["expected_exercise"] == ex]
        by_exercise[ex] = _agg(videos_per_ex[ex], ex_rows)

    return {"overall": overall, "by_exercise": by_exercise}


def _escape_md_cell(value: Any) -> str:
    text = "-" if value is None or value == "" else str(value)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def render_markdown_report(
    *,
    metadata: dict[str, Any],
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
) -> str:
    """Sinh nội dung báo cáo dạng bảng Markdown dễ đọc."""
    overall = summary["overall"]
    by_exercise = summary["by_exercise"]
    mean_str = f"{overall['mean_score']:.1f}" if overall["mean_score"] is not None else "-"

    lines: list[str] = [
        f"# Bảng Kết Quả Test Video — {metadata['model_label']}",
        "",
        f"- **Model checkpoint**: `{metadata['model_path']}` "
        f"(`input_dim={metadata['input_dim']}`, `exercise_conditioned={metadata['exercise_conditioned']}`)",
        f"- **Thư mục video_test**: `{metadata['video_dir']}`",
        f"- **Thời điểm chạy**: `{metadata['timestamp']}` "
        f"(Thời gian xử lý: `{metadata['elapsed_seconds']}s`)",
        f"- **Cấu hình đánh giá**: `video_mode={metadata['video_mode']}`, "
        f"`exercise_mode={metadata['exercise_mode']}`, `scoring_mode={metadata['scoring_mode']}`, "
        f"`pass_score={metadata['pass_score']}`, `min_error_confidence={metadata['min_error_confidence']}`, "
        f"`quality_weight={metadata['quality_weight']}`",
        "",
        "## 1. Tổng Hợp Chung",
        "",
        "| Tổng video | Tổng lần tập | Chấm hợp lệ | ĐÚNG | SAI | Chưa đủ tin cậy | Bỏ qua / Lỗi | Điểm TB |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| {overall['total_videos']} | {overall['total_attempts']} | {overall['scored_attempts']} | "
        f"**{overall['correct']}** | **{overall['incorrect']}** | {overall['low_confidence']} | "
        f"{overall['skipped']} | {mean_str} |",
        "",
        "## 2. Tổng Hợp Theo Nhóm Bài Tập",
        "",
        "| Bài tập | Số video | Số lần tập | Chấm hợp lệ | ĐÚNG | SAI | Chưa đủ tin cậy | Bỏ qua | Điểm TB |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for ex, stats in by_exercise.items():
        ex_mean = f"{stats['mean_score']:.1f}" if stats["mean_score"] is not None else "-"
        lines.append(
            f"| **{ex}** | {stats['total_videos']} | {stats['total_attempts']} | "
            f"{stats['scored_attempts']} | {stats['correct']} | {stats['incorrect']} | "
            f"{stats['low_confidence']} | {stats['skipped']} | {ex_mean} |"
        )

    lines.extend(
        [
            "",
            "## 3. Bảng Kết Quả Chi Tiết Từng Video",
            "",
            "| STT | Bài giao | Tên video | Lần tập | Thời lượng (s) | Thấy khớp | Model nhận diện | Kết quả | Điểm (Xếp loại) | Độ đúng / Quality | Mã lỗi (Conf) | Bộ phận & Mức độ | Head lỗi thô (`global` / `err_type`) | Chi tiết lỗi / Cảnh báo / Lý do |",
            "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |",
        ]
    )

    for r in rows:
        verdict_fmt = (
            f"**{r['verdict']}**" if r["status_group"] in ("CORRECT", "INCORRECT") else r["verdict"]
        )
        raw_heads = f"{r['head_global_evaluation']} / {r['head_error_type']}"
        if raw_heads == "- / -":
            raw_heads = "-"
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_md_cell(r["stt"]),
                    _escape_md_cell(r["expected_exercise"]),
                    f"`{_escape_md_cell(r['video_name'])}`",
                    _escape_md_cell(r["rep"]),
                    f"{r['duration_seconds']:.2f}",
                    f"{r['visible_ratio_pct']:.0f}%",
                    _escape_md_cell(r["predicted_display"]),
                    _escape_md_cell(verdict_fmt),
                    _escape_md_cell(r["score_display"]),
                    _escape_md_cell(r["cq_display"]),
                    _escape_md_cell(r["error_code_display"]),
                    _escape_md_cell(r["body_severity_display"]),
                    _escape_md_cell(raw_heads),
                    _escape_md_cell(r["detail_note"]),
                ]
            )
            + " |"
        )

    lines.append("")
    return "\n".join(lines)


CSV_COLUMNS: tuple[tuple[str, str], ...] = (
    ("stt", "STT"),
    ("expected_exercise", "Bài giao"),
    ("video_name", "Tên video"),
    ("relative_path", "Đường dẫn video"),
    ("rep", "Lần tập"),
    ("duration_seconds", "Thời lượng (giây)"),
    ("visible_ratio_pct", "Tỉ lệ thấy khớp (%)"),
    ("predicted_exercise", "Bài nhận diện"),
    ("predicted_conf_pct", "Độ tin cậy nhận diện (%)"),
    ("assessed_exercise", "Bài dùng chấm lỗi"),
    ("assessed_conf_pct", "Xác suất khớp bài chấm (%)"),
    ("verdict", "Kết quả"),
    ("score", "Điểm số"),
    ("grade", "Xếp loại"),
    ("correctness", "Độ đúng (%)"),
    ("quality", "Chất lượng KiMoRe"),
    ("error_reason", "Nhóm nguyên nhân lỗi"),
    ("error_type", "Mã lỗi"),
    ("error_conf_pct", "Độ tin cậy lỗi (%)"),
    ("error_description", "Mô tả lỗi"),
    ("body_part", "Bộ phận sai"),
    ("severity", "Mức độ lỗi"),
    ("detail_note", "Chi tiết / Lý do bỏ qua / Cảnh báo"),
    ("head_global_evaluation", "Head global_evaluation"),
    ("head_exercise_error_class", "Head exercise_error_class"),
    ("head_error_type", "Head error_type"),
    ("head_severity", "Head severity"),
    ("head_body_part", "Head body_part"),
)


def write_csv_report(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    """Ghi bảng CSV kèm UTF-8 BOM (`utf-8-sig`) để mở trực tiếp bằng Excel đúng tiếng Việt."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([header for _, header in CSV_COLUMNS])
        for row in rows:
            writer.writerow(
                ["" if row.get(key) is None else row.get(key) for key, _ in CSV_COLUMNS]
            )


def print_console_table(rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    """In bảng tóm tắt gọn gàng ra màn hình console sau khi chạy xong."""
    print("\n" + "=" * 116)
    header = (
        f"{'STT':>3} | {'Bài':<4} | {'Tên video':<42} | {'Rep':<3} | "
        f"{'Nhận diện':<10} | {'Kết quả':<15} | {'Điểm':>6} | {'Mã lỗi / Ghi chú'}"
    )
    print(header)
    print("-" * 116)
    for r in rows:
        vname = r["video_name"]
        if len(vname) > 42:
            vname = vname[:39] + "..."
        score_str = f"{r['score']:.1f}" if isinstance(r["score"], (int, float)) else "-"
        note = (
            f"{r['error_code_display']} - {r['error_description']}"
            if r["error_type"] != "-"
            else r["detail_note"]
        )
        if len(note) > 40:
            note = note[:37] + "..."
        print(
            f"{r['stt']:>3} | {r['expected_exercise']:<4} | {vname:<42} | {r['rep']:<3} | "
            f"{r['predicted_display']:<10} | {r['verdict']:<15} | {score_str:>6} | {note}"
        )
    print("=" * 116)
    ov = summary["overall"]
    avg_txt = f"{ov['mean_score']:.1f}/100" if ov["mean_score"] is not None else "-"
    print(
        f"TỔNG KẾT: {ov['total_videos']} video ({ov['total_attempts']} lần tập) | "
        f"Chấm được: {ov['scored_attempts']} | ĐÚNG: {ov['correct']} | SAI: {ov['incorrect']} | "
        f"Chưa đủ tin cậy: {ov['low_confidence']} | Bỏ qua: {ov['skipped']} | Điểm TB: {avg_txt}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Chạy test toàn bộ video trong thư mục 'video_test' với model đã train "
            "và xuất bảng kết quả tổng hợp (.md, .csv, .json)."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Đường dẫn file .pt, thư mục chứa best_model.pt, hoặc tên model trong artifacts "
            "(ví dụ: 'artifacts/Model v15/best_model.pt' hoặc 'Model v15'). "
            "Mặc định tự chọn Model vX mới nhất trong artifacts/."
        ),
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=PROJECT_ROOT / "video_test",
        help="Thư mục chứa các video cần test (mặc định: 'video_test')",
    )
    parser.add_argument(
        "--exercises",
        nargs="+",
        choices=VALID_EXERCISES,
        default=None,
        help="Chỉ chạy lọc một số bài tập nhất định (ví dụ: --exercises ELK RTK). Mặc định chạy tất cả.",
    )
    parser.add_argument(
        "--exercise",
        choices=VALID_EXERCISES,
        default=None,
        help="Ép dùng chung 1 mã bài tập cho mọi video thay vì tự suy luận từ tên thư mục.",
    )
    parser.add_argument(
        "--no-infer-exercise",
        action="store_true",
        help="Không truyền mã bài tập giao trước (--exercise), để model tự nhận diện hoàn toàn.",
    )
    parser.add_argument(
        "--video-mode",
        choices=("clip", "auto"),
        default="auto",
        help=(
            "Chế độ đọc video: 'auto' tự tách biên độ từng lần tập giống assess_exercise.py (mặc định), "
            "'clip' coi toàn bộ video là 1 lần tập."
        ),
    )
    parser.add_argument(
        "--exercise-mode",
        choices=("verify", "selected"),
        default="verify",
        help="verify: kiểm tra nhận diện bài (mặc định); selected: đánh giá tham khảo theo mã bài",
    )
    parser.add_argument(
        "--wrong-exercise-confidence",
        type=float,
        default=DEFAULT_CONDITIONED_WRONG_EXERCISE_CONFIDENCE,
        help="Ngưỡng nhận diện bài khác để báo WrongExercise trên model Exercise-Conditioned (mặc định: 0.88)",
    )
    parser.add_argument(
        "--pass-score",
        type=float,
        default=None,
        help="Ngưỡng độ đúng (0-100); bỏ trống để dùng ngưỡng mặc định theo từng bài tập",
    )
    parser.add_argument(
        "--min-error-confidence",
        type=float,
        default=DEFAULT_MIN_ERROR_CONFIDENCE,
    )
    parser.add_argument(
        "--quality-weight",
        type=float,
        default=0.0,
        help="Tỉ trọng head quality KiMoRe trong điểm cuối (mặc định: 0, khớp assess_exercise.py)",
    )
    parser.add_argument(
        "--max-gap-seconds",
        type=float,
        default=1.0,
        help="Khoảng mất khớp dài nhất được nội suy trong một lần tập (giây, khớp assess_exercise.py)",
    )
    parser.add_argument(
        "--min-motion",
        type=float,
        default=0.40,
        help="Biên độ cử động tối thiểu (chiều dài thân) trước khi phán 'Không có chuyển động'; 0 để tắt",
    )
    parser.add_argument(
        "--scoring-mode",
        choices=("penalty", "strict"),
        default="penalty",
    )
    parser.add_argument("--min-visibility", type=float, default=0.5)
    parser.add_argument("--camera-pitch", type=float, default=DEFAULT_CAMERA_PITCH_DEG)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Thư mục lưu bảng kết quả đầu ra (mặc định: 'outputs')",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help=(
            "Tên gốc của file kết quả không kèm đuôi (mặc định: 'ket_qua_test_<Ten_Model>'). "
            "Script sẽ xuất ra <output-name>.md, .csv và .json."
        ),
    )
    return parser


def run_batch(args: argparse.Namespace) -> int:
    from rehab_mtl.inference.predictor import load_model

    model_path = resolve_model_path(args.model, PROJECT_ROOT)
    model = load_model(model_path)
    supported_exercises = set(getattr(model, "exercise_to_id", {}).keys()) or set(VALID_EXERCISES)

    video_dir = args.video_dir if args.video_dir.is_absolute() else (PROJECT_ROOT / args.video_dir)
    all_videos = discover_videos(
        video_dir,
        allowed_exercises=set(args.exercises) if args.exercises else None,
    )
    if args.exercises is None and not args.no_infer_exercise and args.exercise is None and video_dir.is_dir():
        # Tự động bỏ qua các thư mục bài tập cũ đã loại khỏi model (ví dụ SAL, SAR, SFL, SFR trên model 4 lớp)
        videos = [
            vp
            for vp in all_videos
            if (
                infer_expected_exercise(vp, video_dir, valid_exercises=ALL_KNOWN_EXERCISE_CODES)
                in (supported_exercises | {None})
            )
        ]
    else:
        videos = all_videos
    if not videos:
        print(f"Không tìm thấy video phù hợp trong: {video_dir}")
        return 1

    model_slug = make_model_slug(model_path)
    base_name = args.output_name or f"ket_qua_test_{model_slug}"
    output_dir = (
        args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    md_path = output_dir / f"{base_name}.md"
    csv_path = output_dir / f"{base_name}.csv"
    json_path = output_dir / f"{base_name}.json"

    try:
        rel_model_str = str(model_path.relative_to(PROJECT_ROOT))
    except ValueError:
        rel_model_str = str(model_path)
    try:
        rel_vdir_str = str(video_dir.relative_to(PROJECT_ROOT))
    except ValueError:
        rel_vdir_str = str(video_dir)

    print("=" * 88)
    print(f"CHẠY TEST HÀNG LOẠT VIDEO ({len(videos)} video)")
    print(f"  - Model checkpoint : {rel_model_str}")
    print(f"  - Thư mục video    : {rel_vdir_str}")
    print(
        f"  - Chế độ           : video_mode={args.video_mode}, "
        f"exercise_mode={args.exercise_mode}, scoring_mode={args.scoring_mode}"
    )
    print("=" * 88)

    start_time = time.perf_counter()
    descriptions = load_descriptions()
    is_conditioned = bool(getattr(model, "exercise_conditioned", False))

    video_records: list[dict[str, Any]] = []
    for index, video_path in enumerate(videos, start=1):
        if args.no_infer_exercise:
            expected_ex = None
        elif args.exercise is not None:
            expected_ex = args.exercise
        else:
            expected_ex = infer_expected_exercise(
                video_path,
                video_dir,
                valid_exercises=supported_exercises,
            )

        try:
            rel_video = str(video_path.relative_to(video_dir)).replace("\\", "/")
        except ValueError:
            rel_video = video_path.name

        v_start = time.perf_counter()
        attempts = assess_single_video(
            video_path,
            expected_exercise=expected_ex,
            model=model,
            descriptions=descriptions,
            base_args=args,
        )
        v_elapsed = time.perf_counter() - v_start

        # Tóm tắt ngắn tiến độ từng video trên dòng lệnh
        first = attempts[0]
        if "file_error" in first:
            brief = f"LỖI FILE ({first['file_error']})"
        elif "skipped" in first:
            brief = f"BỎ QUA ({first['skipped']})"
        else:
            a = first["assessment"]
            score_part = f" - {a['score']:.1f}đ" if isinstance(a.get("score"), (int, float)) else ""
            err_part = f" [{a['error']['error_type']}]" if a.get("error") else ""
            rep_part = f" ({len(attempts)} reps)" if len(attempts) > 1 else ""
            brief = f"{a['verdict']}{score_part}{err_part}{rep_part}"

        print(
            f"[{index:2d}/{len(videos):2d}] ({expected_ex or 'Auto':<4}) "
            f"{rel_video:<52} -> {brief} ({v_elapsed:.1f}s)"
        )

        video_records.append(
            {
                "video_name": video_path.name,
                "relative_path": rel_video,
                "expected_exercise": expected_ex,
                "processing_seconds": round(v_elapsed, 2),
                "attempts": attempts,
            }
        )

    total_elapsed = round(time.perf_counter() - start_time, 2)
    rows = build_table_rows(video_records)
    summary = summarize_rows(video_records, rows)

    model_label = (
        model_path.parent.name
        if model_path.stem.lower() == "best_model" and model_path.parent.name
        else model_path.stem
    )
    metadata = {
        "model_label": model_label,
        "model_path": rel_model_str.replace("\\", "/"),
        "input_dim": int(model.input_dim),
        "exercise_conditioned": is_conditioned,
        "video_dir": rel_vdir_str.replace("\\", "/"),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": total_elapsed,
        "video_mode": args.video_mode,
        "exercise_mode": args.exercise_mode,
        "scoring_mode": args.scoring_mode,
        "pass_score": args.pass_score if args.pass_score is not None else "auto_per_exercise",
        "min_error_confidence": args.min_error_confidence,
        "quality_weight": args.quality_weight,
        "max_gap_seconds": args.max_gap_seconds,
        "min_motion": args.min_motion,
    }

    md_content = render_markdown_report(metadata=metadata, summary=summary, rows=rows)
    md_path.write_text(md_content, encoding="utf-8")
    write_csv_report(csv_path, rows)
    json_payload = {
        "metadata": metadata,
        "summary": summary,
        "rows": rows,
        "videos": video_records,
    }
    json_path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print_console_table(rows, summary)
    print("\nĐÃ XUẤT BẢNG KẾT QUẢ RA CÁC FILE:")
    print(f"  1. Bảng Markdown (xem trực tiếp) : {md_path}")
    print(f"  2. Bảng Excel CSV (mở bằng Excel): {csv_path}")
    print(f"  3. Dữ liệu chi tiết JSON         : {json_path}")
    return 0


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    return run_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
