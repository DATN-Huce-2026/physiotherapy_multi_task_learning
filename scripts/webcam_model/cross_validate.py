#!/usr/bin/env python3
"""Chấm video webcam bằng model KHÔNG được train trên người trong video đó.

Đọc các checkpoint ``<runs>/<người>_s<seed>/best_model.pt`` do ``train.py --holdout`` tạo, chạy
đúng pipeline của ứng dụng (tách lần tập -> model -> assess) và gộp theo seed.
Mặc định báo riêng các video có nhãn chưa chốt.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts", PROJECT_ROOT / "scripts" / "webcam_model"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import evaluate_labeled_videos as evaluator  # noqa: E402
from prepare_clips import person_of  # noqa: E402
from train import OUTDATED_WEBCAM, UNRESOLVED_WEBCAM  # noqa: E402

from rehab_mtl.inference.assessment import load_descriptions  # noqa: E402
from rehab_mtl.inference.predictor import load_model  # noqa: E402


def is_unresolved(record: dict) -> bool:
    """Nhãn chưa chốt hoặc video cũ tập chưa đúng: không tính vào dòng "nhãn đã chốt"."""
    return any(name in record["video"] for name in (*UNRESOLVED_WEBCAM, *OUTDATED_WEBCAM))


def summarize(name: str, runs: list[list[dict]], keep) -> dict:
    metrics = [evaluator.compute_metrics([r for r in records if keep(r)]) for records in runs]
    first = metrics[0]
    mean = lambda key: float(np.mean([m[key] for m in metrics]))  # noqa: E731
    result = {
        "verdict": mean("verdict_hits"), "scored": first["scored_videos"],
        "correct": mean("correct_hits"), "correct_total": first["correct_total"],
        "error": mean("error_hits"), "error_total": first["error_total"],
        "type": mean("error_type_hits"), "type_total": first["error_type_total"],
        "exercise": mean("exercise_hits"), "exercise_total": first["exercise_total"],
        "per_seed": [m["verdict_hits"] for m in metrics],
    }
    print(
        f"{name:22} phán đúng {result['verdict']:4.1f}/{result['scored']} {result['per_seed']} | "
        f"video đúng {result['correct']:.1f}/{result['correct_total']} | "
        f"video lỗi {result['error']:.1f}/{result['error_total']} | "
        f"loại lỗi {result['type']:.1f}/{result['type_total']} | "
        f"nhận diện bài {result['exercise']:.1f}/{result['exercise_total']}"
    )
    return result


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, help="Thư mục chứa <người>_s<seed>/best_model.pt")
    parser.add_argument("--model", type=Path, help="Chấm một checkpoint cố định cho mọi người (để so sánh)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--skeleton-cache", type=Path, default=PROJECT_ROOT / "outputs" / "skeleton_cache")
    parser.add_argument("--detail", action="store_true", help="In kết quả từng video")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.runs is None) == (args.model is None):
        parser.error("Cần đúng một trong --runs và --model")

    base = evaluator.build_arg_parser().parse_args(["--model", "unused"])
    descriptions = load_descriptions()
    videos = []
    for video in evaluator.discover_videos(args.video_dir, allowed_exercises=None):
        key = unicodedata.normalize("NFC", evaluator._relative_key(video, args.video_dir))
        truth = evaluator.guess_label(video, evaluator.infer_expected_exercise(video, args.video_dir))
        if truth["exercise"] in evaluator.DEFAULT_EXERCISES and truth["label"] != "?":
            skeleton = evaluator.load_skeleton(
                video, key, cache_dir=args.skeleton_cache, min_visibility=base.min_visibility,
                camera_pitch=base.camera_pitch, refresh=False,
            )
            videos.append((key, truth, skeleton))

    runs = []
    for seed in args.seeds:
        models: dict[str, object] = {}
        records = []
        for key, truth, skeleton in videos:
            person = person_of(key) if args.runs else "all"
            if person not in models:
                path = args.runs / f"{person}_s{seed}" / "best_model.pt" if args.runs else args.model
                in_training = path.is_file()
                if not in_training:
                    # Người không có lần tập nào trong cache thì không bản nào được train trên họ
                    path = sorted(args.runs.glob(f"*_s{seed}/best_model.pt"))[0]
                    print(f"[INFO] {key}: người '{person}' không có trong tập train, dùng {path.parent.name}")
                models[person] = load_model(path)
                held_out = models[person].checkpoint_metadata.get("holdout", [])
                if args.runs and in_training and person not in held_out:
                    raise SystemExit(f"{path} đã được train trên {person}; không dùng để đánh giá người này")
            attempts = evaluator.assess_skeleton_frames(
                *skeleton, expected_exercise=truth["exercise"], model=models[person],
                descriptions=descriptions, base_args=base,
            )
            records.append({"video": key, "truth": truth, "pred": evaluator.summarize_attempts(attempts)})
        runs.append(records)

    summary = {
        name: summarize(name, runs, lambda r, e=name: r["truth"]["exercise"] == e)
        for name in evaluator.DEFAULT_EXERCISES
    }
    summary["Tổng"] = summarize("Tổng", runs, lambda r: True)
    summary["Tổng, nhãn đã chốt"] = summarize("Tổng, nhãn đã chốt", runs, lambda r: not is_unresolved(r))
    if args.detail:
        for index, first in enumerate(runs[0]):
            columns = Counter(records[index]["pred"]["column"] for records in runs)
            mark = " (nhãn chưa chốt)" if is_unresolved(first) else ""
            print(f"  {first['truth']['label']:8} {first['video']}: {dict(columns)}{mark}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "runs": runs}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
