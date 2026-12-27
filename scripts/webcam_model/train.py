#!/usr/bin/env python3
"""Train model webcam (v25): dữ liệu công khai + lỗi tổng hợp. Khi chấm chỉ model quyết định.

Mặc định KHÔNG học video của nhóm, nên toàn bộ video đó dùng để test được. ``--webcam`` mới thêm chúng.

Cần chạy ``prepare_clips.py`` trước. ``--holdout <người>`` loại hẳn người đó khỏi train để
đo trên người model chưa gặp; bỏ tham số này để train bản dùng thật.

    python scripts/webcam_model/train.py --output-dir "artifacts/Model v25"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rehab_mtl.checkpoint import feature_metadata, save_checkpoint  # noqa: E402
from rehab_mtl.datasets.label_maps import EXERCISE_TO_ID, TASK_MAPPINGS  # noqa: E402
from rehab_mtl.datasets.synthetic_errors import (  # noqa: E402
    CLIP_FRAMES,
    MIRROR_ORDER,
    MOTIONLESS_ERROR,
    SFE_ARM_NOISE,
    SYNTHETIC_CLASSES,
    elbow_unevenness,
    fast_angles,
    join_clips,
    make_motionless,
    make_variant,
    raised_elbow,
    simulate_webcam,
    split_elk_sides,
)
from rehab_mtl.features.angles import NUM_ANGLES  # noqa: E402
from rehab_mtl.models.shared_backbone import KeraalSharedBackbone  # noqa: E402
from rehab_mtl.training.multitask_loss import masked_multitask_cross_entropy  # noqa: E402

CLIP_DIR = PROJECT_ROOT / "outputs" / "webcam_model"
TASKS = tuple(TASK_MAPPINGS)
TASK_WEIGHTS = {
    "exercise": 1.0, "exercise_error_class": 1.2, "global_evaluation": 1.2, "error_type": 1.2,
    "severity": 0.4, "body_part": 0.4, "quality": 0.5,
}
# Nhãn lỗi thật dùng được vì khớp định nghĩa của ứng dụng. Các nhãn khác chỉ giữ tên bài:
# - ELK: Error3 của KERAAL vẫn gập tay (110-145 độ), khác định nghĩa của nhóm (tay thẳng); RTK Error2 của KERAAL vẫn xoay
#   khoảng 31 độ, bằng video đúng của nhóm; SFE Error2/Error3 của IRDS là nhãn giả lẫn Error1.
CONSISTENT_REAL_ERRORS = {"CTK": ("Error1", "Error2", "Error3"), "RTK": ("Error1", "Error3"), "SFE": ("Error1",)}
# Clip SFE "đúng" của IRDS có hai khuỷu lệch quá mức này là do nhiễu Kinect: không dùng nhãn đúng/sai,
# nếu không model sẽ học rằng hai tay không đều vẫn là đúng.
MAX_CORRECT_ELBOW_GAP = 12.0
# Clip ELK "đúng" của KERAAL mà tay phía trên vẫn thẳng thì trái định nghĩa Error3: bỏ nhãn đúng/sai.
MAX_CORRECT_RAISED_ELBOW = 145.0
# Video webcam có nhãn chưa chốt: chỉ dùng tên bài khi train (vẫn tính khi đánh giá).
UNRESOLVED_WEBCAM = ("RTK-Tu01", "RTK-Tu02", "RTK-Tú03", "RTK-Danh01")
# Video ELK cũ ghi "đúng" nhưng tay phía trên không gập (nhóm xác nhận tập chưa đúng). Bỏ nhãn;
# khung xương vẫn làm nền sinh lần tập tổng hợp vì khi đó khuỷu, độ nghiêng, tay kia đều được đặt lại.
OUTDATED_WEBCAM = ("ELK-Danh01-happyCase", "ELK-Danh02-happyCase", "ELK-Danh03-happyCase",
                   "ELK-Danh04-happyCase", "ELK-Quan-Correct")
# Video mẫu: bên đầu gập tay đúng, bên sau tay thẳng -> không dùng nhãn cả clip, chỉ làm nền sinh.
MIXED_WEBCAM = ("ELK-VIDEO",)
# Thư mục chỉ để kiểm tra, không bao giờ đưa vào train.
TEST_ONLY_FOLDERS = ("ELK (1)/",)
WEBCAM_LABEL_OVERRIDES = {"RTK-Quan-Error1-tay cao": "Other"}  # tay cao hơn vai, không phải "chưa đủ cao"


class Pool:
    """Mẫu train: góc khớp + nhãn (−1 = không có nhãn cho task đó)."""

    def __init__(self) -> None:
        self.x: list[np.ndarray] = []
        self.y: list[list[float]] = []

    def add(self, xyz: np.ndarray, exercise: str, *, quality: float = -1.0, **labels: str | None) -> None:
        angles = fast_angles(np.asarray(xyz, dtype=np.float64))
        if not np.isfinite(angles).all():
            return
        row = [float(EXERCISE_TO_ID.get(exercise, -1))]
        for task in TASKS[1:]:
            row.append(float(TASK_MAPPINGS[task].get(labels.get(task) or "", -1)))
        self.x.append(angles)
        self.y.append([*row, quality])

    def add_label(self, xyz, exercise, label, severity=None, body_part=None, global_evaluation=None) -> None:
        """``label``: Correct, ErrorN, Other, Error (sai nhưng không rõ loại) hoặc '' (chỉ tên bài)."""
        correct = label == "Correct"
        self.add(
            xyz, exercise,
            exercise_error_class=label, error_type="none" if correct else label,
            global_evaluation=global_evaluation or ("Correct" if correct else "Incorrect" if label else None),
            severity=severity, body_part=body_part,
        )


def add_synthetic(pool: Pool, clips: list[np.ndarray], exercise: str, count: int, rng) -> None:
    """Sinh ``count`` lần tập, 1/3 là đúng, phần còn lại chia đều cho các lỗi."""
    if not clips:
        return
    errors = SYNTHETIC_CLASSES[exercise][1:]
    for index in range(count):
        label = "Correct" if index % 3 == 0 else errors[int(rng.integers(len(errors)))]
        pick = int(rng.integers(len(clips)))
        clip = make_variant(clips[pick], exercise, label, rng)
        xyz = clip.xyz
        if exercise == "ELK" and rng.random() < 0.2:  # một lần tập gồm cả hai bên
            other = make_variant(clips[pick ^ 1] if (pick ^ 1) < len(clips) else clips[pick], exercise, label, rng)
            xyz = join_clips(xyz, other.xyz)
            part = clip.body_part if clip.body_part == other.body_part else None
        else:
            part = clip.body_part
        noise = SFE_ARM_NOISE if exercise == "SFE" else 1.0
        pool.add_label(simulate_webcam(xyz, rng, arm_noise=noise), exercise, label, clip.severity, part)


def build_base_pool(args) -> Pool:
    """Phần dữ liệu không chứa người webcam nào (dùng chung cho mọi ``--holdout``)."""
    rng = np.random.default_rng(args.seed)
    pool = Pool()
    real = np.load(args.clip_dir / "real_clips.npz")
    real = {key: real[key] for key in real.files}
    use = real["split"] != "test"
    correct: dict[str, list[np.ndarray]] = {exercise: [] for exercise in SYNTHETIC_CLASSES}
    for i in np.flatnonzero(use):
        exercise, xyz = str(real["exercise"][i]), real["xyz"][i]
        if real["source"][i] == "kimore":
            pool.add(xyz, "", quality=float(real["quality"][i]))
            continue
        label = str(real["exercise_error_class"][i])
        sides = split_elk_sides(xyz) if exercise == "ELK" else []
        if label == "Correct" and exercise in correct:
            correct[exercise].extend(sides if exercise == "ELK" else [xyz])
        labels = {task: str(real[task][i]) for task in TASKS[1:]}
        allowed = CONSISTENT_REAL_ERRORS.get(exercise, ()) if args.real_errors else CONSISTENT_REAL_ERRORS["CTK"] if exercise == "CTK" else ()
        if label != "Correct" and label not in allowed:
            labels = {}
        if exercise == "SFE" and label == "Correct" and elbow_unevenness(xyz) > MAX_CORRECT_ELBOW_GAP:
            labels = {}
        if exercise == "ELK" and label == "Correct" and max(map(raised_elbow, sides or [xyz])) > MAX_CORRECT_RAISED_ELBOW:
            labels = {}
        copies = 3 if exercise == "CTK" else 2
        for copy in range(copies):
            pool.add(xyz if copy == 0 else simulate_webcam(xyz, rng), exercise, **labels)
        for side in sides:
            pool.add(simulate_webcam(side, rng), exercise, **labels)
    print("Lần tập đúng dùng để sinh lỗi:", {name: len(clips) for name, clips in correct.items()}, flush=True)
    for exercise, clips in correct.items():
        add_synthetic(pool, clips, exercise, args.synthetic, rng)
        for _ in range(args.synthetic // 24):
            still = make_motionless(clips[int(rng.integers(len(clips)))], rng)
            pool.add_label(simulate_webcam(still, rng), exercise, MOTIONLESS_ERROR[exercise],
                           "LargeError", None, "Motionless")
    return pool


def with_webcam(base_pool: Pool, args, holdout: list[str]) -> tuple[Pool, dict]:
    """Thêm lần tập webcam của mọi người trừ ``holdout``."""
    rng = np.random.default_rng([args.seed, 1])
    pool = Pool()
    pool.x, pool.y = list(base_pool.x), list(base_pool.y)
    counts: dict = {"real_and_synthetic": len(pool.x)}
    if args.webcam:
        web = np.load(args.clip_dir / "webcam_clips.npz")
        web = {key: web[key] for key in web.files}
        base: dict[str, list[np.ndarray]] = {exercise: [] for exercise in SYNTHETIC_CLASSES}
        people = Counter()
        for i in range(len(web["id"])):
            exercise, label, name = str(web["exercise"][i]), str(web["label"][i]), str(web["video"][i])
            if str(web["person"][i]) in holdout or name.startswith(TEST_ONLY_FOLDERS):
                continue
            label = next((new for key, new in WEBCAM_LABEL_OVERRIDES.items() if key in name), label)
            if label == "?" or any(key in name for key in UNRESOLVED_WEBCAM):
                label = ""
            people[str(web["person"][i])] += 1
            if label == "Correct":
                sides = split_elk_sides(web["xyz"][i]) if exercise == "ELK" else []
                base[exercise].extend(sides or [web["xyz"][i]])
            if any(key in name for key in (*OUTDATED_WEBCAM, *MIXED_WEBCAM)):
                label = ""
            for copy in range(args.webcam_copies):
                pool.add_label(web["xyz"][i] if copy == 0 else simulate_webcam(web["xyz"][i], rng), exercise, label)
        for exercise, clips in base.items():
            add_synthetic(pool, clips, exercise, args.synthetic // 3, rng)
        counts["webcam_people"] = dict(people)
    counts["total"] = len(pool.x)
    return pool, counts


def class_weight_matrices(y: torch.Tensor, power: float = 0.7) -> dict[str, torch.Tensor]:
    """Trọng số [bài, lớp] để các lớp trong mỗi bài đóng góp gần đều nhau."""
    result = {}
    for column, task in enumerate(TASKS):
        if task not in ("exercise_error_class", "global_evaluation", "error_type"):
            continue
        matrix = torch.ones(len(EXERCISE_TO_ID), len(TASK_MAPPINGS[task]))
        for exercise in range(len(EXERCISE_TO_ID)):
            labels = y[(y[:, 0] == exercise) & (y[:, column] >= 0), column].long()
            count = torch.bincount(labels, minlength=matrix.shape[1]).float()
            active = count > 0
            if active.any():
                weight = (count.sum() / (active.sum() * count[active])) ** power
                matrix[exercise, active] = weight / weight.mean()
        result[task] = matrix
    return result


def train(args, base_pool: Pool, holdout: list[str]) -> tuple[KeraalSharedBackbone, dict]:
    torch.manual_seed(args.seed)
    started = time.time()
    pool, counts = with_webcam(base_pool, args, holdout)
    x, y = torch.from_numpy(np.stack(pool.x)), torch.tensor(pool.y, dtype=torch.float32)
    print(f"Dữ liệu: {counts} ({time.time() - started:.0f}s)", flush=True)

    model = KeraalSharedBackbone(
        input_dim=NUM_ANGLES, dropout=args.dropout, exercise_conditioned=True,
        use_error_branch=True, temporal_encoder="conv",
    )
    model.set_input_statistics(x.mean((0, 1)), x.std((0, 1)) + 0.05)
    weights = class_weight_matrices(y)
    device = torch.device(args.device)
    model, x, y = model.to(device), x.to(device), y.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    steps = len(x) // args.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps * args.epochs)
    mirror = torch.from_numpy(MIRROR_ORDER).to(device)
    part_column = TASKS.index("body_part")
    right, left = TASK_MAPPINGS["body_part"]["RightArm"], TASK_MAPPINGS["body_part"]["LeftArm"]
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, total = torch.randperm(len(x), device=device), 0.0
        for step in range(steps):
            index = order[step * args.batch_size : (step + 1) * args.batch_size]
            frames, labels = x[index].clone(), y[index].clone()
            flip = torch.rand(len(index), device=device) < 0.5
            frames[flip] = frames[flip][:, :, mirror]
            part = labels[:, part_column].clone()
            labels[flip & (part == right), part_column] = left
            labels[flip & (part == left), part_column] = right
            frames = frames + 0.01 * torch.randn_like(frames)
            condition = labels[:, 0].long().clone()
            condition[torch.rand(len(index), device=device) < args.condition_dropout] = -1  # -1 -> token UNK
            outputs = model(frames, torch.full((len(index),), CLIP_FRAMES), condition)
            loss, _ = masked_multitask_cross_entropy(
                outputs,
                {task: labels[:, i].clamp(min=0).long() for i, task in enumerate(TASKS)},
                {**{task: labels[:, i] >= 0 for i, task in enumerate(TASKS)}, "quality": labels[:, -1] >= 0},
                regression_targets={"quality": labels[:, -1]},
                task_weights=TASK_WEIGHTS,
                per_exercise_class_weights=weights,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
        history.append({"epoch": epoch, "train_loss": total / steps})
        if epoch in (1, args.epochs) or epoch % 4 == 0:
            print(f"epoch {epoch:2}/{args.epochs} loss {total / steps:.4f} ({time.time() - started:.0f}s)", flush=True)
    model.cpu().eval()
    return model, {"history": history, "data": counts}


@torch.no_grad()
def evaluate_real_test(model: KeraalSharedBackbone, clip_dir: Path) -> dict:
    """Split test của KERAAL/IRDS (không dùng khi train): nhận diện bài và nhãn lỗi theo bài."""
    data = np.load(clip_dir / "real_clips.npz")
    keep = np.flatnonzero((data["split"] == "test") & (data["source"] != "kimore"))
    xyz, exercises, truth = data["xyz"][keep], data["exercise"][keep], data["exercise_error_class"][keep]
    x = torch.from_numpy(np.stack([fast_angles(clip.astype(np.float64)) for clip in xyz]))
    ids = torch.tensor([EXERCISE_TO_ID[str(e)] for e in exercises])
    outputs = model(x, torch.full((len(x),), CLIP_FRAMES), ids)
    exercise_hit = (outputs["exercise"].argmax(1) == ids).numpy()
    predicted = outputs["exercise_error_class"].argmax(1).numpy()
    names = [name for name, _ in sorted(TASK_MAPPINGS["exercise_error_class"].items(), key=lambda kv: kv[1])]
    result = {"exercise_accuracy": float(exercise_hit.mean()), "per_exercise": {}}
    for exercise in EXERCISE_TO_ID:
        rows = (exercises == exercise) & (truth != "")
        result["per_exercise"][exercise] = {
            "exercise_accuracy": float(exercise_hit[exercises == exercise].mean()),
            "confusion": {
                label: dict(Counter(names[p] for p in predicted[rows & (truth == label)])) for label in names
            },
        }
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip-dir", type=Path, default=CLIP_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout", nargs="*", default=[], help="Người webcam loại khỏi train")
    parser.add_argument("--cross-validate", action="store_true",
                        help="Train một bản cho mỗi người webcam, lần lượt loại từng người")
    parser.add_argument("--webcam", action="store_true",
                        help="Học thêm video webcam của nhóm (khi đó không dùng chúng để test bản này được nữa)")
    parser.add_argument("--real-errors", action=argparse.BooleanOptionalAction, default=True,
                        help="Dùng nhãn lỗi thật khớp định nghĩa (RTK Error1/3, SFE Error1)")
    parser.add_argument("--synthetic", type=int, default=1800, help="Số lần tập tổng hợp mỗi bài")
    parser.add_argument("--webcam-copies", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--condition-dropout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè checkpoint đã có")
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_arg_parser().parse_args()
    if args.holdout and not args.webcam:
        raise SystemExit("--holdout chỉ có nghĩa khi có --webcam (mặc định đã không học video của ai)")
    if args.cross_validate:
        args.webcam = True
        people = sorted(set(np.load(args.clip_dir / "webcam_clips.npz")["person"].tolist()))
        jobs = [([person], args.output_dir / f"{person}_s{args.seed}") for person in people]
    else:
        jobs = [(list(args.holdout), args.output_dir)]
    for _, folder in jobs:
        if (folder / "best_model.pt").exists() and not args.overwrite:
            raise SystemExit(f"{folder / 'best_model.pt'} đã tồn tại; đổi --output-dir hoặc thêm --overwrite")
    torch.set_num_threads(args.threads)
    base_pool = build_base_pool(args)
    for holdout, folder in jobs:
        print(f"== Loại khỏi train: {holdout or 'không ai'}")
        model, info = train(args, base_pool, holdout)
        folder.mkdir(parents=True, exist_ok=True)
        metadata = {
            **feature_metadata(NUM_ANGLES, target_length=CLIP_FRAMES),
            "exercise_labels": sorted(EXERCISE_TO_ID, key=EXERCISE_TO_ID.__getitem__),
            "training": "synthetic_errors",
            "train_args": {key: str(value) for key, value in vars(args).items()},
            "holdout": holdout,
        }
        save_checkpoint(model, folder / "best_model.pt", metadata)
        report = evaluate_real_test(model, args.clip_dir)
        (folder / "training_history.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        (folder / "test_evaluation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"Nhận diện bài trên KERAAL/IRDS test: {report['exercise_accuracy']:.1%}. Đã lưu {folder}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
