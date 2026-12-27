"""Sinh lần tập lỗi tổng hợp từ lần tập ĐÚNG, chỉ dùng khi chuẩn bị dữ liệu train.

KERAAL/IntelliRehabDS có rất ít người mắc lỗi (Error1/Error3 của ELK, RTK gần như chỉ do
3 người diễn), nên model khó học lỗi tổng quát. Module này chỉnh trực tiếp khung xương
[90, 25, 3] của một lần tập đúng để tạo lỗi có nhãn biết trước (hạ tay, bớt nghiêng, bớt
xoay, ngả lưng...), rồi mô phỏng sai số MediaPipe/webcam.

Lúc chấm người tập, code này KHÔNG chạy: model tự quyết định từ chuỗi góc khớp.

ELK: tay phía trên duỗi thẳng khi nâng rồi gập qua đầu lúc nghiêng (khuỷu khoảng 110-135 độ).
Error3 ("tay phía trên chưa gập đúng") là tay vẫn gần thẳng lúc nghiêng.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rehab_mtl.features.angles import (
    ANGLE_INDEX,
    KERAAL_NEUTRAL_LOWER_BODY_RAD,
    LOWER_BODY_SLICE,
    REFERENCE_FRAMES,
)

CLIP_FRAMES = 90
SYNTHETIC_CLASSES: dict[str, tuple[str, ...]] = {
    "ELK": ("Correct", "Error1", "Error2", "Error3"),
    "RTK": ("Correct", "Error1", "Error2", "Error3", "Other"),
    "SFE": ("Correct", "Error1", "Error2", "Error3"),
}
# Lỗi gần nhất của mỗi bài khi người tập đứng yên
MOTIONLESS_ERROR = {"ELK": "Error2", "RTK": "Error1", "SFE": "Error1"}

SFE_ARM_NOISE = 0.4
UPPER_BODY = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24]
UP = np.array([0.0, 1.0, 0.0])


@dataclass(frozen=True)
class _Arm:
    name: str
    side: int  # +1 = phải
    shoulder: int
    elbow: int
    wrist: int
    arm: tuple[int, ...]
    forearm: tuple[int, ...]


LEFT = _Arm("LeftArm", -1, 4, 5, 6, (5, 6, 7, 21, 22), (6, 7, 21, 22))
RIGHT = _Arm("RightArm", 1, 8, 9, 10, (9, 10, 11, 23, 24), (10, 11, 23, 24))


@dataclass(frozen=True)
class SyntheticClip:
    xyz: np.ndarray
    label: str
    severity: str | None = None
    body_part: str | None = None


# --------------------------------------------------------------------------- hình học
def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def _angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.arccos(np.clip((_unit(u) * _unit(v)).sum(-1), -1.0, 1.0))


def resample_clip(x: np.ndarray, length: int = CLIP_FRAMES, times: np.ndarray | None = None) -> np.ndarray:
    """Nội suy tuyến tính chuỗi [T, ...] về ``length`` frame (hoặc tại ``times`` trong [0, 1])."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        raise ValueError("Cần ít nhất 2 frame")
    grid = np.linspace(0.0, 1.0, len(x))
    t = np.linspace(0.0, 1.0, length) if times is None else np.clip(times, 0.0, 1.0)
    i = np.clip(np.searchsorted(grid, t) - 1, 0, len(x) - 2)
    w = ((t - grid[i]) / (grid[i + 1] - grid[i])).reshape((-1,) + (1,) * (x.ndim - 1))
    return x[i] * (1.0 - w) + x[i + 1] * w


def _right_axis(x: np.ndarray) -> np.ndarray:
    return _unit((x[:, 16] - x[:, 12]) * [1.0, 0.0, 1.0])


def _forward_axis(x: np.ndarray) -> np.ndarray:
    return np.cross(UP, _right_axis(x))


def _rotate(x: np.ndarray, joints, pivot: int, axis: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Xoay nhóm khớp quanh ``pivot`` theo từng frame (công thức Rodrigues)."""
    out = x.copy()
    joints = list(joints)
    v = x[:, joints] - x[:, [pivot]]
    k = _unit(np.broadcast_to(axis, (len(x), 3)))[:, None]
    c, s = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    out[:, joints] = (
        x[:, [pivot]] + v * c + np.cross(np.broadcast_to(k, v.shape), v) * s
        + k * (k * v).sum(-1, keepdims=True) * (1.0 - c)
    )
    return out


def arm_elevation(x: np.ndarray, arm: _Arm) -> np.ndarray:
    return _angle(x[:, arm.elbow] - x[:, arm.shoulder], x[:, 0] - x[:, 20])


def elbow_angle(x: np.ndarray, arm: _Arm) -> np.ndarray:
    return _angle(x[:, arm.shoulder] - x[:, arm.elbow], x[:, arm.wrist] - x[:, arm.elbow])


def lateral_tilt(x: np.ndarray) -> np.ndarray:
    spine = x[:, 20] - x[:, 0]
    return np.arctan2((spine * _right_axis(x)).sum(-1), spine[:, 1])


def sagittal_lean(x: np.ndarray) -> np.ndarray:
    spine = x[:, 20] - x[:, 0]
    return np.arctan2((spine * _forward_axis(x)).sum(-1), spine[:, 1])


def _axis_rotation(x: np.ndarray, left: int, right: int) -> np.ndarray:
    """Góc xoay có dấu của trục trái->phải quanh phương thẳng đứng, so với đầu lần tập."""
    axis = _unit((x[:, right] - x[:, left])[:, [0, 2]])
    base = _unit(axis[:REFERENCE_FRAMES].mean(0))
    return np.arctan2(axis[:, 0] * base[1] - axis[:, 1] * base[0], axis @ base)


def shoulder_rotation(x: np.ndarray) -> np.ndarray:
    return _axis_rotation(x, 4, 8)


def hip_rotation(x: np.ndarray) -> np.ndarray:
    return _axis_rotation(x, 12, 16)


def set_arm_elevation(x: np.ndarray, arm: _Arm, target: np.ndarray) -> np.ndarray:
    down = _unit(x[:, 0] - x[:, 20])
    upper = _unit(x[:, arm.elbow] - x[:, arm.shoulder])
    # Cộng một chút hướng ra ngoài để trục xoay xác định được khi tay đang buông xuôi
    axis = np.cross(down, upper + 0.15 * arm.side * _right_axis(x))
    return _rotate(x, arm.arm, arm.shoulder, axis, target - arm_elevation(x, arm))


def set_elbow_angle(x: np.ndarray, arm: _Arm, target: np.ndarray) -> np.ndarray:
    upper = _unit(x[:, arm.shoulder] - x[:, arm.elbow])
    fore = _unit(x[:, arm.wrist] - x[:, arm.elbow])
    axis = np.cross(upper, fore + 0.1 * np.cross(upper, _forward_axis(x)))
    return _rotate(x, arm.forearm, arm.elbow, axis, target - elbow_angle(x, arm))


def _bend_trunk(x: np.ndarray, axis: np.ndarray, theta: np.ndarray, measure, joints=UPPER_BODY) -> np.ndarray:
    """Xoay thân trên (hoặc ``joints``) sao cho số đo ``measure`` tăng ``theta`` (tự chọn dấu)."""
    before = measure(x)
    options = [_rotate(x, joints, 0, axis, sign * theta) for sign in (1.0, -1.0)]
    wrap = lambda a: np.abs(np.angle(np.exp(1j * a))).mean()  # noqa: E731
    return min(options, key=lambda y: wrap(measure(y) - before - theta))


def _smooth(v: np.ndarray, width: int = 7) -> np.ndarray:
    return np.convolve(np.pad(v, width // 2, mode="edge"), np.ones(width) / width, "valid")


def _envelope(v: np.ndarray) -> np.ndarray:
    """Tiến độ động tác 0 -> 1 theo một số đo."""
    v = _smooth(v)
    low, high = np.percentile(v, 5), np.percentile(v, 95)
    return np.clip((v - low) / max(high - low, 1e-3), 0.0, 1.0)


def _scale_elevation(x: np.ndarray, arm: _Arm, peak: float) -> np.ndarray:
    elevation = arm_elevation(x, arm)
    base = np.percentile(elevation, 5)
    top = max(np.percentile(elevation, 95), base + 0.05)
    gain = (max(peak, base + 0.02) - base) / (top - base)
    return set_arm_elevation(x, arm, base + (elevation - base) * gain)


def fast_angles(x: np.ndarray) -> np.ndarray:
    """Bản vector hóa của ``transform_kinect_sequence_to_angles`` cho chuỗi đã đủ 90 frame."""
    def joint(a: int, b: int, c: int) -> np.ndarray:
        return _angle(x[:, a] - x[:, b], x[:, c] - x[:, b])

    spine = x[:, 20] - x[:, 0]
    right = _right_axis(x)
    hips = (x[:, 16] - x[:, 12]) * [1.0, 0.0, 1.0]
    shoulders = (x[:, 8] - x[:, 4]) * [1.0, 0.0, 1.0]
    lean = sagittal_lean(x)
    out = np.stack(
        [
            joint(4, 5, 6), joint(8, 9, 10), joint(20, 4, 5), joint(20, 8, 9),
            joint(0, 12, 13), joint(0, 16, 17), joint(12, 13, 14), joint(16, 17, 18),
            joint(13, 14, 15), joint(17, 18, 19),
            np.clip(np.pi / 2 + lean - np.median(lean[:REFERENCE_FRAMES]), 0.0, np.pi),
            _angle(spine, UP[None]), _angle(shoulders, hips),
            np.arctan2(np.abs((spine * right).sum(-1)), np.maximum(np.abs(spine[:, 1]), 1e-6)),
            arm_elevation(x, LEFT), arm_elevation(x, RIGHT), np.abs(shoulder_rotation(x)),
        ],
        axis=1,
    )
    lower = out[:, LOWER_BODY_SLICE]
    out[:, LOWER_BODY_SLICE] = np.clip(KERAAL_NEUTRAL_LOWER_BODY_RAD + lower - lower[:1], 0.0, np.pi)
    return out.astype(np.float32)


# Hoán vị góc trái <-> phải khi lật gương (mọi góc trong bộ đều không dấu trái/phải)
MIRROR_ORDER = np.arange(len(ANGLE_INDEX))
for _name, _index in ANGLE_INDEX.items():
    if _name.startswith("left_"):
        _other = ANGLE_INDEX["right_" + _name[5:]]
        MIRROR_ORDER[_index], MIRROR_ORDER[_other] = _other, _index


# --------------------------------------------------------------------------- cấu trúc lần tập
def split_elk_sides(x: np.ndarray) -> list[np.ndarray]:
    """Tách clip ELK của KERAAL (nghiêng một bên rồi bên kia) thành từng bên.

    Trên webcam mỗi lần tập được tách riêng nên chỉ có một bên. Trả về [] nếu clip không gồm
    đúng hai lần giơ tay tách bạch.
    """
    x = np.asarray(x, dtype=np.float64)
    left, right = arm_elevation(x, LEFT), arm_elevation(x, RIGHT)
    raised = [np.flatnonzero(v > np.radians(90)) for v in (left, right)]
    if min(len(raised[0]), len(raised[1])) < 5:
        return []
    first, second = sorted(int(np.median(frames)) for frames in raised)
    if second - first < 15:
        return []
    cut = first + int(np.argmin(_smooth(np.maximum(left, right), 5)[first : second + 1]))
    sides = []
    for part in (x[: cut + 1], x[cut:]):
        if len(part) < 20:
            return []
        peaks = sorted(np.degrees(np.percentile(arm_elevation(part, arm), 85)) for arm in (LEFT, RIGHT))
        if peaks[0] > 60 or peaks[1] < 100:  # hai tay chồng lên nhau hoặc khung xương lỗi
            return []
        sides.append(resample_clip(part, len(x)))
    return sides


def elbow_unevenness(x: np.ndarray) -> float:
    """Chênh lệch hai khuỷu (độ) lúc hai tay ở cao nhất."""
    x = np.asarray(x, dtype=np.float64)
    both = arm_elevation(x, LEFT) + arm_elevation(x, RIGHT)
    gap = np.abs(elbow_angle(x, LEFT) - elbow_angle(x, RIGHT))
    return float(np.degrees(np.median(gap[both >= np.percentile(both, 80)])))


def raised_elbow(x: np.ndarray) -> float:
    """Góc khuỷu (độ) của tay phía trên ở đoạn gập nhất trong lúc giơ tay (180 = thẳng)."""
    x = np.asarray(x, dtype=np.float64)
    peaks = [np.percentile(arm_elevation(x, arm), 90) for arm in (LEFT, RIGHT)]
    arm = LEFT if peaks[0] > peaks[1] else RIGHT
    elevation = arm_elevation(x, arm)
    high = elevation >= min(np.radians(120), np.percentile(elevation, 80))
    return float(np.degrees(np.percentile(elbow_angle(x, arm)[high], 15)))


def join_clips(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Ghép hai lần tập một bên thành một lần tập hai bên."""
    second = second - second[:1, :1] + first[-1:, :1]
    return resample_clip(np.concatenate([first, second]), len(first))


# --------------------------------------------------------------------------- sinh lỗi
def _severity(amount: float) -> str:
    """``amount`` 0..1: mức lệch trong khoảng sinh lỗi."""
    return "LargeError" if amount >= 0.5 else "SmallError"


def _bend_window(progress: np.ndarray, tilt: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hệ số 0..1 của đoạn gập khuỷu ELK: nằm trong lúc giơ tay, phủ thời điểm nghiêng nhất."""
    n = len(progress)
    high = np.flatnonzero(progress > 0.7)
    if len(high) < 3:
        return progress
    start, stop = float(high[0]), float(high[-1])
    lean = np.abs(_smooth(tilt - np.median(tilt[:REFERENCE_FRAMES])))
    centre = float(high[np.argmax(lean[high])])
    centre = np.clip(centre, start + 0.3 * (stop - start), stop - 0.3 * (stop - start))
    before = (centre - start) * rng.uniform(0.4, 1.0)
    after = (stop - centre) * rng.uniform(0.4, 1.0)
    ramp = rng.uniform(3, 9)
    t = np.arange(n)
    rise = np.clip((t - (centre - before)) / ramp + 0.5, 0, 1)
    fall = np.clip(((centre + after) - t) / ramp + 0.5, 0, 1)
    return _smooth(np.minimum(rise, fall), 5) * progress


def _late_window(progress: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hệ số 0..1 bắt đầu sau khi tay đã lên cao và giữ tới lúc hạ tay (nâng tay trước, ngả người sau)."""
    high = np.flatnonzero(progress > 0.7)
    if len(high) < 3:
        return progress
    length = high[-1] - high[0]
    start = high[0] + rng.uniform(0.0, 0.5) * length
    ramp = max(min(rng.uniform(4, 12), 0.25 * length), 1.0)
    window = _smooth(np.clip((np.arange(len(progress)) - start) / ramp, 0, 1), 5) * progress
    return window / max(window.max(), 1e-3)  # luôn đạt đúng mức đã định dù đoạn giơ tay ngắn


def make_variant(x: np.ndarray, exercise: str, label: str, rng: np.random.Generator) -> SyntheticClip:
    """Chỉnh lần tập đúng ``x`` [90, 25, 3] thành lần tập có nhãn ``label``.

    Khoảng giá trị (độ) mô tả định nghĩa lỗi trong ``error_descriptions.json``; giữa vùng đúng
    và vùng lỗi luôn có khoảng trống để không gán nhãn cho trường hợp mập mờ.
    """
    if label not in SYNTHETIC_CLASSES[exercise]:
        raise ValueError(f"Chưa hỗ trợ sinh {exercise} {label}")
    x = np.asarray(x, dtype=np.float64)
    rad = np.radians

    def uniform(low: float, high: float) -> float:
        return float(rng.uniform(low, high))

    # Mức lỗi 0..1, nghiêng về lỗi nhẹ vì người tập thật thường chỉ sai vừa phải
    amount, part = float(rng.random() ** 1.5), None

    def graded(mild: float, severe: float) -> float:
        return mild + (severe - mild) * amount

    if exercise in ("ELK", "RTK"):
        # MediaPipe hay báo thân ngả ra sau khi giơ tay dù người tập đứng thẳng: không phải lỗi
        raised = _envelope(np.maximum(arm_elevation(x, LEFT), arm_elevation(x, RIGHT)))
        x = _bend_trunk(x, _right_axis(x), rad(uniform(-22, 8)) * raised, sagittal_lean)
    if exercise == "ELK":
        left_up = np.percentile(arm_elevation(x, LEFT), 95) > np.percentile(arm_elevation(x, RIGHT), 95)
        up, other = (LEFT, RIGHT) if left_up else (RIGHT, LEFT)
        progress = _envelope(arm_elevation(x, up))
        # Tay gần thẳng khi nâng, chỉ gập qua đầu quanh lúc nghiêng nhất. Error1/Error2 gập hay không đều được
        bend = {"Correct": uniform(98, 140), "Error3": graded(148, 174)}.get(label, uniform(98, 174))
        straight = max(uniform(150, 176), bend)
        window = _bend_window(progress, lateral_tilt(x), rng)
        elbow = elbow_angle(x, up) * (1 - progress) + rad(straight) * progress
        x = set_elbow_angle(x, up, elbow * (1 - window) + rad(bend) * window)
        if label == "Error3":
            part = up.name
        tilt = lateral_tilt(x) - np.median(lateral_tilt(x)[:REFERENCE_FRAMES])
        current = np.percentile(tilt, 95) - np.percentile(tilt, 5)
        wanted = uniform(12, 48 if label == "Error3" else 40)
        if label == "Error2":
            wanted, part = graded(7, 0), "Spine"
        if current > 0.06 or label == "Error2":
            change = tilt * (rad(wanted) / max(current, 0.03) - 1)
        else:
            change = -up.side * rad(wanted) * progress
        x = _bend_trunk(x, _forward_axis(x), change, lateral_tilt)
        elevation = arm_elevation(x, other)
        if label == "Error1":
            peak, part = graded(46, 165), other.name
            x = set_arm_elevation(x, other, elevation * (1 - progress) + rad(peak) * progress)
        else:
            rest = rad(uniform(8, 35))  # tay đối diện vẫn có thể hơi rời thân khi nghiêng
            x = set_arm_elevation(x, other, np.minimum(elevation, rad(35)) * (1 - progress) + rest * progress)
    elif exercise == "RTK":
        peak = uniform(84, 101)
        if label == "Error1":
            peak, part = graded(75, 35), "BothArms"
        elif label == "Other":
            peak, part = graded(109, 150), "BothArms"
        uneven = uniform(-14, 14)  # xoay người làm hai tay lệch độ cao; trung bình vẫn là ``peak``
        for arm in (LEFT, RIGHT):
            x = _scale_elevation(x, arm, rad(peak + arm.side * uneven))
        rotation = _smooth(shoulder_rotation(x))
        if rng.random() < 0.75:  # KERAAL xoay cả hai phía; lần tập webcam thường chỉ một phía
            sides = [np.maximum(rotation, 0.0), np.minimum(rotation, 0.0)]
            reach = [np.percentile(np.abs(side), 95) for side in sides]
            usable = [side for side, value in zip(sides, reach) if value >= 0.5 * max(reach)]
            rotation = usable[int(rng.integers(len(usable)))]
        current = max(np.percentile(np.abs(rotation), 95), 0.05)
        wanted = uniform(18, 55)
        if label == "Error2":
            wanted, part = graded(10, 0), "Spine"
        # Hông xoay theo vai một phần (webcam khoảng 0.3-0.6), nên giảm/tăng cùng với vai
        target = rotation * (rad(wanted) / current)
        hips = uniform(0.2, 0.7) * target - _smooth(hip_rotation(x))
        x = _bend_trunk(x, UP[None], hips, hip_rotation, joints=range(1, 25))
        x = _bend_trunk(x, UP[None], target - _smooth(shoulder_rotation(x)), shoulder_rotation)
        if label == "Error3":
            rotation = _smooth(shoulder_rotation(x))
            shape = rotation / max(np.percentile(np.abs(rotation), 95), 0.05)
            tilt_peak, part = graded(9, 28), "Spine"
            x = _bend_trunk(x, _forward_axis(x), rng.choice([-1, 1]) * rad(tilt_peak) * shape, lateral_tilt)
    else:  # SFE
        progress = _envelope(arm_elevation(x, LEFT) + arm_elevation(x, RIGHT))
        peak = uniform(148, 175)
        if label == "Error1":
            peak, part = graded(126, 50), "BothArms"
        elif label == "Error3":  # hai tay đan nhau: gập một khuỷu kéo cả hai tay thấp xuống
            peak = uniform(132, 172)
        for arm in (LEFT, RIGHT):
            x = _scale_elevation(x, arm, rad(peak + uniform(-4, 4)))
        if label != "Error3":  # hai khuỷu đều nhau khi không có lỗi này
            mean_elbow = (elbow_angle(x, LEFT) + elbow_angle(x, RIGHT)) / 2
            for arm in (LEFT, RIGHT):
                offset = rad(uniform(-3, 3))
                x = set_elbow_angle(x, arm, np.minimum(mean_elbow + offset, rad(178)))
        lean = uniform(-6, 20)
        if label == "Error2":
            lean, part = graded(-10, -32), "Spine"
        timing = progress if rng.random() < 0.5 else _late_window(progress, rng)
        x = _bend_trunk(x, _right_axis(x), rad(lean) * timing, sagittal_lean)
        if label == "Error3":
            arm = LEFT if rng.random() < 0.5 else RIGHT
            bend, part = graded(16, 70), "BothArms"
            straight = elbow_angle(x, RIGHT if arm is LEFT else LEFT)
            elbow = elbow_angle(x, arm)
            x = set_elbow_angle(x, arm, elbow * (1 - progress) + (straight - rad(bend)) * progress)
            if rng.random() < 0.4:
                x = _scale_elevation(x, arm, rad(peak - graded(12, 60)))
    if label == "Correct":
        return SyntheticClip(x, label)
    return SyntheticClip(x, label, _severity(amount), part)


def make_motionless(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Đứng yên ở một tư thế gần đầu lần tập."""
    return np.repeat(np.asarray(x, dtype=np.float64)[[int(rng.integers(0, 6))]], len(x), axis=0)


def simulate_webcam(x: np.ndarray, rng: np.random.Generator, *, arm_noise: float = 1.0) -> np.ndarray:
    """Đổi nhịp tập, góc đặt camera và thêm sai số khớp kiểu MediaPipe.

    ``arm_noise`` nhân với sai số của hai tay. SFE dùng ``SFE_ARM_NOISE`` vì hai tay đan nhau, trên
    webcam hai khuỷu chỉ lệch vài độ khi tập đúng.
    """
    n = len(x)
    if rng.random() < 0.1:  # bộ tách lần tập bắt đầu trễ
        x = resample_clip(x[int(rng.integers(4, n // 4)) :], n)
    knots = np.linspace(0.0, 1.0, 5)
    warp = 0.5 * knots + 0.5 * np.sort(np.concatenate([[0.0, 1.0], rng.uniform(0, 1, 3)]))
    x = resample_clip(x, n, np.interp(np.linspace(0, 1, n), knots, warp))
    # MediaPipe lọc mượt theo thời gian nên ít rung hơn Kinect nhiều
    width = int(rng.choice([5, 7, 9]))
    padded = np.pad(x, ((width // 2, width // 2), (0, 0), (0, 0)), mode="edge")
    total = np.cumsum(np.concatenate([np.zeros((1, *x.shape[1:])), padded]), axis=0)
    x = (total[width:] - total[:-width]) / width
    if rng.random() < 0.5:  # đứng yên trước/sau động tác
        hold = int(rng.integers(3, 18))
        x = resample_clip(np.concatenate([np.repeat(x[:1], hold, 0), x, np.repeat(x[-1:], hold, 0)]), n)
    x = x - x[:1, :1]
    yaw, pitch = np.radians(rng.uniform(-25, 25)), np.radians(rng.uniform(-7, 7))
    c, s = np.cos(yaw), np.sin(yaw)
    x = x @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
    x = x * [1.0, 1.0, rng.uniform(0.7, 1.2)]  # MediaPipe đo chiều sâu kém chính xác
    c, s = np.cos(pitch), np.sin(pitch)
    x = x @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T
    bias = rng.normal(0, 0.012, (1, 25, 3))
    drift = resample_clip(rng.normal(0, 0.006, (n // 12 + 2, 25, 3)), n)
    # Khớp hông gần gốc tọa độ của MediaPipe nên gần như không trôi
    drift[:, [0, 12, 16]] *= 0.3
    arms = [*LEFT.arm, *RIGHT.arm, LEFT.shoulder, RIGHT.shoulder]
    bias[:, arms] *= arm_noise
    drift[:, arms] *= arm_noise
    x = x + bias + drift
    # Chiều sâu của MediaPipe dao động nhanh: thân lắc trước/sau vài độ, gối lệch theo trục z
    knots = n // 3
    wobble = resample_clip(rng.normal(0, np.radians(rng.uniform(0.5, 3.0)), knots), n)
    x = _rotate(x, UPPER_BODY, 0, _right_axis(x), wobble)
    x[:, [13, 17], 2] += resample_clip(rng.normal(0, rng.uniform(0.003, 0.02), (knots, 2)), n)
    if rng.random() < 0.2:  # MediaPipe nhầm khớp trong vài frame
        arm = LEFT if rng.random() < 0.5 else RIGHT
        start, length = int(rng.integers(8, n - 4)), int(rng.integers(1, 4))
        elevation = arm_elevation(x, arm)
        elevation[start : start + length] = np.radians(rng.uniform(20, 165))
        x = set_arm_elevation(x, arm, elevation)
    return x + rng.normal(0, 0.0006, x.shape)
