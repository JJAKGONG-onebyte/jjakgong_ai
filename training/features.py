"""구간 특징 계산. 실서비스 판정 코드를 그대로 불러 써서 학습과 서비스의 계산을 맞춘다.

특징을 더하려면 EXTRACTORS에 함수를 하나 추가한다. (예: 성유민의 자리·시선 이탈 특징)
함수는 FrameContext를 받아 {이름: 숫자} dict를 돌려준다.
"""
from collections.abc import Callable
from statistics import mean, pstdev

from app.detection.base import FrameContext, view_for
from app.detection.drowsy import DrowsyJudge
from app.detection.thresholds import SENSITIVITY

WINDOW_SECONDS = 30
_drowsy = DrowsyJudge()


def basic_stats(ctx: FrameContext) -> dict[str, float]:
    """최근 30초의 기준 대비 변화량 통계."""
    window = ctx.recent(WINDOW_SECONDS)
    faces = [fr.features for fr in window if fr.face]
    stats: dict[str, float] = {"face_ratio": len(faces) / len(window) if window else 0.0}

    def series(fn) -> list[float]:
        values = []
        for f in faces:
            try:
                v = fn(f)
            except (TypeError, KeyError, ZeroDivisionError):   # 값이 없는 프레임
                continue
            values.append(v)
        return values

    view = lambda f: view_for(ctx.calibration, f)
    columns = {
        "yaw_dev": lambda f: f["headYaw"] - view(f).headYaw,
        "pitch_dev": lambda f: f["headPitch"] - view(f).headPitch,
        "eye_ratio": lambda f: ((f["leftEyeOpenness"] + f["rightEyeOpenness"]) / 2) / view(f).eye_openness,
        "mouth_dev": lambda f: f["mouthOpenness"] - view(f).mouthOpenness,
        "iris_x_abs": lambda f: abs(f["irisOffsetX"]),
    }
    for name, fn in columns.items():
        values = series(fn)
        stats[f"{name}_mean"] = mean(values) if values else 0.0
        stats[f"{name}_std"] = pstdev(values) if len(values) > 1 else 0.0
    eye = series(columns["eye_ratio"])
    stats["eye_ratio_min"] = min(eye) if eye else 0.0
    return stats


def drowsy_features(ctx: FrameContext) -> dict[str, float]:
    f = _drowsy.features(ctx)
    if f is None:
        return {}
    return {**{f"drowsy_{k}": float(v) for k, v in f.to_dict().items()},
            "drowsy_rule_score": _drowsy.score(ctx)}


EXTRACTORS: list[Callable[[FrameContext], dict[str, float]]] = [basic_stats, drowsy_features]


def window_features(ctx: FrameContext) -> dict[str, float]:
    row: dict[str, float] = {}
    for extract in EXTRACTORS:
        row.update(extract(ctx))
    return row


def context(frames, now, calibration) -> FrameContext:
    """구간 끝 시각 기준 FrameContext. 강도는 특징 계산에 영향이 없어 NORMAL로 둔다."""
    current = next(fr for fr in reversed(frames) if fr.at <= now)
    return FrameContext(now, current.features, tuple(frames), calibration, SENSITIVITY["NORMAL"])
