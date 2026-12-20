"""Đo độ chính xác của model trên video test có nhãn (đúng/sai, loại lỗi).

Khác với ``test_all_videos.py`` (chỉ in kết quả), script này so kết quả với nhãn thật:

* Nhãn lấy từ file CSV (``--labels``, mặc định ``<video-dir>/labels.csv`` nếu có),
  nếu không có thì đoán từ tên file (``Correct``/``happyCase`` = đúng, ``ErrorN`` = lỗi N,
  một số cụm từ tiếng Việt như "tay thấp", "nghiêng"...). Video không đoán được nhãn
  bị loại khỏi thống kê.
* ``--write-labels-template`` ghi nhãn đoán được ra CSV để sửa tay rồi dùng lại.
* Khung xương MediaPipe được cache ra ``.npz`` (``--cache-dir``) nên lần chạy sau với
  model khác không phải chạy lại MediaPipe.

Chỉ số in ra: độ đúng phán quyết ĐÚNG/SAI theo bài, tỉ lệ bắt đúng video đúng / video
lỗi, độ đúng loại lỗi, độ đúng nhận diện bài, ma trận nhầm lẫn và hai mốc so sánh
"luôn phán SAI" / "luôn phán ĐÚNG".

Ví dụ:
    python scripts/evaluate_labeled_videos.py --model "artifacts/Model v21" \\
        --video-dir "C:/Users/<ban>/Desktop/Video test bài tập"
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _path in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from test_all_videos import (  # noqa: E402
    VALID_EXERCISES,
    assess_skeleton_frames,
    build_arg_parser as build_batch_arg_parser,
    discover_videos,
    extract_video_skeleton,
    infer_expected_exercise,
    resolve_model_path,
)

DEFAULT_EXERCISES = ("ELK", "RTK", "SFE")
TRUTH_LABELS = ("Correct", "Error1", "Error2", "Error3", "Other", "Error")
PRED_COLUMNS = (
    "ĐÚNG",
    "Error1",
    "Error2",
    "Error3",
    "Other",
    "Motionless",
    "WrongExercise",
    "SAI-khác",
    "CHƯA CHẤM",
    "BỎ QUA",
)
CACHE_VERSION = 1

# Cụm từ mô tả lỗi trong tên file -> mã lỗi của bài (xem error_descriptions.json).
KEYWORD_ERRORS: dict[str, tuple[tuple[str, str], ...]] = {
    "RTK": (
        ("thấp", "Error1"),
        ("xoay", "Other"),
        ("cao", "Other"),
    ),
    "SFE": (
        ("biên độ", "Error1"),
        ("nghiêng", "Error2"),
        ("ưỡn", "Error2"),
        ("không đều", "Error3"),
        ("gập khuỷu", "Error3"),
    ),
}
GENERIC_ERROR_WORDS = ("error", "lỗi", "wrong", "sai")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def guess_label(video_path: Path, folder_exercise: str | None) -> dict[str, str]:
    """Đoán bài tập và nhãn từ tên file. ``label`` là '?' khi không đoán được."""
    stem = _normalize(video_path.stem)
    prefix = re.split(r"[-_.\s]+", video_path.stem)[0].upper()
    exercise = prefix if prefix in VALID_EXERCISES else (folder_exercise or "")
    note = ""
    if exercise and folder_exercise and exercise != folder_exercise:
        note = f"nằm trong thư mục {folder_exercise}"

    # "happyCase-v8-v11-v14Error2" = video đúng mà các bản cũ chấm thành Error2.
    if "happycase" in stem or "correct" in stem:
        return {"exercise": exercise, "label": "Correct", "note": note}

    number = re.search(r"error\s*([123])", stem)
    keyword = next(
        (code for word, code in KEYWORD_ERRORS.get(exercise, ()) if word in stem), None
    )
    if number:
        label = f"Error{number.group(1)}"
        if keyword and keyword != label:
            note = "; ".join(filter(None, (note, f"tên file gợi ý {keyword}, cần kiểm tra")))
        return {"exercise": exercise, "label": label, "note": note}
    if keyword:
        return {"exercise": exercise, "label": keyword, "note": note}
    if any(word in stem for word in GENERIC_ERROR_WORDS):
        return {"exercise": exercise, "label": "Error", "note": note}
    return {"exercise": exercise, "label": "?", "note": note or "không đoán được nhãn"}


def _relative_key(video_path: Path, video_dir: Path) -> str:
    try:
        return video_path.relative_to(video_dir).as_posix()
    except ValueError:
        return video_path.name


def load_label_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    labels: dict[str, dict[str, str]] = {}
    for row in rows:
        key = unicodedata.normalize("NFC", (row.get("video") or "").strip())
        label = (row.get("label") or "").strip()
        if not key:
            continue
        if label not in (*TRUTH_LABELS, "?"):
            raise SystemExit(
                f"{path}: nhãn '{label}' của {key} không hợp lệ; dùng một trong "
                f"{', '.join(TRUTH_LABELS)} hoặc '?' để bỏ qua"
            )
        labels[key] = {
            "exercise": (row.get("exercise") or "").strip().upper(),
            "label": label,
            "note": (row.get("note") or "").strip(),
        }
    return labels


def write_label_csv(path: Path, entries: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("video", "exercise", "label", "note"))
        writer.writeheader()
        for entry in entries:
            writer.writerow({key: entry.get(key, "") for key in writer.fieldnames})


def _cache_path(cache_dir: Path, key: str) -> Path:
    safe = re.sub(r'[\\/:*?"<>|]+', "__", key)
    return cache_dir / f"{Path(safe).with_suffix('').as_posix()}.npz"


def load_skeleton(
    video_path: Path,
    key: str,
    *,
    cache_dir: Path | None,
    min_visibility: float,
    camera_pitch: float,
    refresh: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    stat = video_path.stat()
    signature = np.asarray(
        [CACHE_VERSION, stat.st_size, int(stat.st_mtime), min_visibility, camera_pitch],
        dtype=np.float64,
    )
    target = _cache_path(cache_dir, key) if cache_dir is not None else None
    if target is not None and target.is_file() and not refresh:
        with np.load(target) as cached:
            if np.allclose(cached["signature"], signature):
                return cached["timestamps"], cached["frames"]

    skeleton = extract_video_skeleton(
        video_path, min_visibility=min_visibility, camera_pitch=camera_pitch
    )
    if skeleton is not None and target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target, timestamps=skeleton[0], frames=skeleton[1], signature=signature
        )
    return skeleton


def summarize_attempts(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    """Gộp các lần tập trong 1 video: ĐÚNG khi mọi lần được chấm đều ĐÚNG."""
    assessed = [a["assessment"] for a in attempts if "assessment" in a]
    scored = [r for r in assessed if r.get("passed") is not None]
    predicted_exercises = [r.get("predicted_exercise") or r.get("exercise") for r in assessed]
    exercise = Counter(predicted_exercises).most_common(1)[0][0] if predicted_exercises else None
    skipped = [a.get("skipped") or a.get("file_error") for a in attempts if "assessment" not in a]

    if not scored:
        column = "CHƯA CHẤM" if assessed else "BỎ QUA"
        return {
            "verdict": None,
            "column": column,
            "error_code": None,
            "predicted_exercise": exercise,
            "scores": [],
            "reasons": skipped or [w for r in assessed for w in r.get("warnings", [])],
        }

    failed = [r for r in scored if not r["passed"]]
    if not failed:
        column, error_code = "ĐÚNG", None
    else:
        error = failed[0].get("error") or {}
        error_code = error.get("error_type") or error.get("reason")
        if error.get("reason") == "Motionless":
            error_code = "Motionless"
        column = error_code if error_code in PRED_COLUMNS else "SAI-khác"
    return {
        "verdict": "ĐÚNG" if not failed else "SAI",
        "column": column,
        "error_code": error_code,
        "predicted_exercise": exercise,
        "scores": [r["score"] for r in scored],
        "reasons": skipped,
    }


def _ratio(hit: int, total: int) -> str:
    return f"{hit}/{total} ({hit / total:.0%})" if total else "-"


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    labeled = [r for r in records if r["truth"]["label"] != "?"]
    scored = [r for r in labeled if r["pred"]["verdict"] is not None]
    correct_videos = [r for r in scored if r["truth"]["label"] == "Correct"]
    error_videos = [r for r in scored if r["truth"]["label"] != "Correct"]
    verdict_hits = sum(
        (r["truth"]["label"] == "Correct") == (r["pred"]["verdict"] == "ĐÚNG") for r in scored
    )
    correct_hits = sum(r["pred"]["verdict"] == "ĐÚNG" for r in correct_videos)
    error_hits = sum(r["pred"]["verdict"] == "SAI" for r in error_videos)
    typed = [r for r in error_videos if r["truth"]["label"] in ("Error1", "Error2", "Error3")]
    type_hits = sum(r["pred"]["error_code"] == r["truth"]["label"] for r in typed)
    exercise_known = [r for r in labeled if r["pred"]["predicted_exercise"]]
    exercise_hits = sum(
        r["pred"]["predicted_exercise"] == r["truth"]["exercise"] for r in exercise_known
    )
    balanced = None
    if correct_videos and error_videos:
        balanced = 0.5 * (correct_hits / len(correct_videos) + error_hits / len(error_videos))
    return {
        "labeled_videos": len(labeled),
        "scored_videos": len(scored),
        "not_scored_videos": len(labeled) - len(scored),
        "verdict_accuracy": verdict_hits / len(scored) if scored else None,
        "verdict_hits": verdict_hits,
        "correct_recall": correct_hits / len(correct_videos) if correct_videos else None,
        "correct_hits": correct_hits,
        "correct_total": len(correct_videos),
        "error_recall": error_hits / len(error_videos) if error_videos else None,
        "error_hits": error_hits,
        "error_total": len(error_videos),
        "balanced_accuracy": balanced,
        "error_type_accuracy": type_hits / len(typed) if typed else None,
        "error_type_hits": type_hits,
        "error_type_total": len(typed),
        "exercise_accuracy": exercise_hits / len(exercise_known) if exercise_known else None,
        "exercise_hits": exercise_hits,
        "exercise_total": len(exercise_known),
        "baseline_always_sai": len(error_videos) / len(scored) if scored else None,
        "baseline_always_dung": len(correct_videos) / len(scored) if scored else None,
    }


def confusion_matrix(records: list[dict[str, Any]]) -> dict[str, Counter]:
    matrix: dict[str, Counter] = {label: Counter() for label in TRUTH_LABELS}
    for record in records:
        label = record["truth"]["label"]
        if label in matrix:
            matrix[label][record["pred"]["column"]] += 1
    return {label: counts for label, counts in matrix.items() if counts}


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def render_report(
    records: list[dict[str, Any]],
    per_exercise: dict[str, dict[str, Any]],
    matrix: dict[str, Counter],
    metadata: dict[str, Any],
) -> str:
    lines = [
        f"# Đánh giá có nhãn - {metadata['model_label']}",
        "",
        f"- Thời gian: {metadata['timestamp']}",
        f"- Video: `{metadata['video_dir']}`",
        f"- Nhãn: {metadata['label_source']}",
        "",
        "## Tổng hợp",
        "",
        "| Bài | Có nhãn | Được chấm | Phán đúng | Video đúng → ĐÚNG | Video lỗi → SAI | "
        "Balanced | Loại lỗi đúng | Nhận diện bài | Luôn SAI | Luôn ĐÚNG |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in per_exercise.items():
        lines.append(
            f"| {name} | {m['labeled_videos']} | {m['scored_videos']} | "
            f"{_ratio(m['verdict_hits'], m['scored_videos'])} | "
            f"{_ratio(m['correct_hits'], m['correct_total'])} | "
            f"{_ratio(m['error_hits'], m['error_total'])} | {_pct(m['balanced_accuracy'])} | "
            f"{_ratio(m['error_type_hits'], m['error_type_total'])} | "
            f"{_ratio(m['exercise_hits'], m['exercise_total'])} | "
            f"{_pct(m['baseline_always_sai'])} | {_pct(m['baseline_always_dung'])} |"
        )
    lines += [
        "",
        "Phán đúng = nhãn Correct ↔ ĐÚNG, nhãn lỗi ↔ SAI (bỏ video không được chấm). "
        "Model chỉ có ích khi Balanced vượt rõ 50% và Phán đúng vượt cả hai cột 'Luôn ...'.",
        "",
        "## Ma trận nhầm lẫn (nhãn thật × kết quả)",
        "",
        "| Nhãn \\ Kết quả | " + " | ".join(PRED_COLUMNS) + " |",
        "|---|" + "---|" * len(PRED_COLUMNS),
    ]
    for label, counts in matrix.items():
        lines.append(
            f"| {label} | " + " | ".join(str(counts.get(col, 0) or "") for col in PRED_COLUMNS) + " |"
        )
    lines += [
        "",
        "## Từng video",
        "",
        "| Bài | Video | Nhãn | Kết quả | Mã lỗi | Bài nhận diện | Điểm | Ghi chú |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        pred = r["pred"]
        hit = ""
        if r["truth"]["label"] != "?" and pred["verdict"] is not None:
            hit = " ✓" if (r["truth"]["label"] == "Correct") == (pred["verdict"] == "ĐÚNG") else " ✗"
        notes = "; ".join(filter(None, [r["truth"].get("note", ""), *map(str, pred["reasons"][:1])]))
        lines.append(
            f"| {r['truth']['exercise']} | {r['video']} | {r['truth']['label']} | "
            f"{pred['verdict'] or pred['column']}{hit} | {pred['error_code'] or ''} | "
            f"{pred['predicted_exercise'] or ''} | "
            f"{', '.join(f'{s:g}' for s in pred['scores'])} | {notes.replace('|', '/')} |"
        )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = build_batch_arg_parser()
    parser.description = "Chấm các video test có nhãn và tính độ chính xác của model."
    parser.set_defaults(exercises=list(DEFAULT_EXERCISES))
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="CSV nhãn (cột video, exercise, label, note); mặc định <video-dir>/labels.csv nếu có",
    )
    parser.add_argument(
        "--write-labels-template",
        type=Path,
        default=None,
        help="Ghi nhãn đoán từ tên file ra CSV này để sửa tay, rồi thoát (không cần model)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "skeleton_cache",
        help="Thư mục cache khung xương MediaPipe (.npz)",
    )
    parser.add_argument("--no-cache", action="store_true", help="Không đọc/ghi cache khung xương")
    parser.add_argument("--refresh-cache", action="store_true", help="Chạy lại MediaPipe, ghi đè cache")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    video_dir = args.video_dir if args.video_dir.is_absolute() else PROJECT_ROOT / args.video_dir
    videos = discover_videos(video_dir, allowed_exercises=None)

    label_path = args.labels or (video_dir / "labels.csv" if video_dir.is_dir() else None)
    csv_labels = load_label_csv(label_path) if label_path and label_path.is_file() else {}
    label_source = f"CSV `{label_path}`" if csv_labels else "đoán từ tên file"

    entries: list[tuple[Path, str, dict[str, str]]] = []
    for video in videos:
        key = unicodedata.normalize("NFC", _relative_key(video, video_dir))
        folder_exercise = infer_expected_exercise(video, video_dir)
        truth = csv_labels.get(key) or guess_label(video, folder_exercise)
        if not truth.get("exercise"):
            truth = {**truth, "exercise": folder_exercise or ""}
        if truth["exercise"] in args.exercises:
            entries.append((video, key, truth))

    if args.write_labels_template:
        write_label_csv(
            args.write_labels_template, [{"video": key, **truth} for _, key, truth in entries]
        )
        counts = Counter(truth["label"] for _, _, truth in entries)
        print(f"Đã ghi {len(entries)} nhãn vào {args.write_labels_template}: {dict(counts)}")
        print("Sửa cột label (Correct, Error1, Error2, Error3, Other, Error, ? = bỏ qua) rồi chạy với --labels.")
        return 0

    from rehab_mtl.inference.assessment import load_descriptions
    from rehab_mtl.inference.predictor import load_model

    model_path = resolve_model_path(args.model, PROJECT_ROOT)
    model = load_model(model_path)
    descriptions = load_descriptions()
    cache_dir = None if args.no_cache else args.cache_dir

    records: list[dict[str, Any]] = []
    for index, (video, key, truth) in enumerate(entries, 1):
        print(f"[{index}/{len(entries)}] {key} ...", flush=True)
        skeleton = load_skeleton(
            video,
            key,
            cache_dir=cache_dir,
            min_visibility=args.min_visibility,
            camera_pitch=args.camera_pitch,
            refresh=args.refresh_cache,
        )
        if skeleton is None:
            attempts = [{"duration_seconds": 0.0, "file_error": "Không mở được video"}]
        else:
            expected = None if args.no_infer_exercise else (args.exercise or truth["exercise"])
            attempts = assess_skeleton_frames(
                *skeleton,
                expected_exercise=expected,
                model=model,
                descriptions=descriptions,
                base_args=args,
            )
        records.append(
            {"video": key, "truth": truth, "pred": summarize_attempts(attempts), "attempts": attempts}
        )

    per_exercise = {
        exercise: compute_metrics([r for r in records if r["truth"]["exercise"] == exercise])
        for exercise in args.exercises
    }
    per_exercise["Tổng"] = compute_metrics(records)
    matrix = confusion_matrix(records)

    model_label = (
        model_path.parent.name if model_path.stem.lower() == "best_model" else model_path.stem
    )
    metadata = {
        "model_label": model_label,
        "model_path": str(model_path),
        "video_dir": str(video_dir),
        "label_source": label_source,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "settings": {
            key: getattr(args, key)
            for key in (
                "video_mode",
                "exercise_mode",
                "pass_score",
                "min_error_confidence",
                "quality_weight",
                "max_gap_seconds",
                "min_motion",
                "scoring_mode",
            )
        },
    }
    report = render_report(records, per_exercise, matrix, metadata)

    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_name or f"danh_gia_co_nhan_{re.sub(r'[^0-9A-Za-z]+', '_', model_label).strip('_')}"
    (output_dir / f"{stem}.md").write_text(report, encoding="utf-8")
    (output_dir / f"{stem}.json").write_text(
        json.dumps(
            {
                "metadata": metadata,
                "metrics": per_exercise,
                "confusion": {k: dict(v) for k, v in matrix.items()},
                "videos": records,
            },
            ensure_ascii=False,
            indent=1,
            default=str,
        ),
        encoding="utf-8",
    )

    total = per_exercise["Tổng"]
    print()
    for name, m in per_exercise.items():
        print(
            f"{name:>4}: phán đúng {_ratio(m['verdict_hits'], m['scored_videos'])}, "
            f"video đúng→ĐÚNG {_ratio(m['correct_hits'], m['correct_total'])}, "
            f"video lỗi→SAI {_ratio(m['error_hits'], m['error_total'])}, "
            f"loại lỗi {_ratio(m['error_type_hits'], m['error_type_total'])}, "
            f"không chấm {m['not_scored_videos']}"
        )
    print(
        f"Mốc so sánh: luôn SAI {_pct(total['baseline_always_sai'])}, "
        f"luôn ĐÚNG {_pct(total['baseline_always_dung'])}; balanced {_pct(total['balanced_accuracy'])}"
    )
    print(f"Báo cáo: {output_dir / (stem + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
