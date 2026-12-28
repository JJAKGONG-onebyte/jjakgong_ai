"""졸음 판정 (담당: 송유진).

졸음 점수 = 최근 10초 눈 감김 비율(PERCLOS) + 최근 30초의 졸음 신호 가산점
  - 긴 눈 감김: 0.6초 이상 감았다 뜸 (초당 5프레임이라 보통 깜빡임은 잡히지 않음)
  - 하품: 입이 기준보다 크게 2초 이상 벌어짐
  - 고개 끄덕임: 1초 안에 고개가 툭 떨어지면서 눈이 감기고, 3초 안에 다시 올라옴
하품 한 번, 긴 감김 한 번만으로는 기준을 넘지 않는다. 신호가 겹쳐야 졸음이다.

모델 B로 바꿀 때는 features()를 입력으로 쓰고 score()만 모델 확률로 교체한다.
학습 코드도 features()를 그대로 써서 학습과 실서비스의 계산이 어긋나지 않게 한다.
엎드림 여부는 away_gaze.py가 판단해서 넘겨준다.
"""
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime

from app.detection.base import DROWSY, Frame, FrameContext, seconds_between
from app.detection.thresholds import Sensitivity

# ===== 기준값 (초안, 데이터를 모은 뒤 조정) =====
PERCLOS_WINDOW_SECONDS = 10     # 눈 감김 비율을 보는 구간
SIGNAL_WINDOW_SECONDS = 30      # 긴 감김·하품·끄덕임을 세는 구간
EYE_CLOSED_RATIO = 0.4          # 기준값 대비 눈 뜬 정도가 이 비율 미만이면 감긴 것으로 봄 (0.5는 눈을 내려 읽을 때도 감김으로 셈, 자연 수집 기준)
MIN_WINDOW_COVERAGE = 0.8       # 구간이 이만큼 차야 판단 (연결 직후 오판 방지)
MIN_VALID_FRAME_RATIO = 0.5     # 눈 값이 있는 프레임이 이보다 적으면 판단 보류
PRONE_SURE_SCORE = 0.5          # 엎드리기 직전 점수가 이 이상이면 '확실한 졸음' (NORMAL)

LONG_CLOSURE_SECONDS = 0.6      # 이 이상 감았으면 긴 감김 (보통 깜빡임은 0.1~0.4초)
YAWN_MOUTH_DELTA = 0.25         # 기준보다 입이 이만큼 더 벌어지면 하품 후보
YAWN_MIN_SECONDS = 2.0          # 이 이상 이어져야 하품 (말하기·웃음 제외)
NOD_DROP_DEGREES = 12           # 1초 안에 고개가 이만큼 떨어지면 끄덕임 후보
NOD_DROP_SECONDS = 1.0
NOD_RECOVER_SECONDS = 3.0       # 이 안에 떨어진 만큼의 절반 이상 다시 올라와야 끄덕임
NOD_BELOW_POSE = 8              # 시작 자세(가까운 기준 자세)보다 이만큼 더 내려가야 끄덕임 (제자리 고개 흔들림 제외)
NOD_MAX_YAW_CHANGE = 10         # 떨어지는 동안 고개가 좌우로 이보다 많이 돌면 끄덕임 아님 (머리 넘기기·둘러보기)
NOD_START_MARGIN = 10           # 가장 든 기준 자세보다 이만큼 넘게 위에서 시작한 하강은 끄덕임 아님 (위를 봤다 돌아오는 동작)

# 고개가 기준 자세 범위를 이만큼 벗어나면 눈 값을 믿지 않음 (젖히거나 돌리면 눈꺼풀이 감긴 것처럼 보임)
EYE_VALID_PITCH_MARGIN = 25
EYE_VALID_YAW = 25
# 화면·자료 자세의 고개 각도가 이보다 가까우면 둘 중 어느 쪽인지 고개로 구분할 수 없으니, 눈 기준값은 두 자세의 평균을 쓴다
POSE_SEPARATION_DEGREES = 15

# 신호 1회당 가산점
LONG_CLOSURE_WEIGHT = 0.15
YAWN_WEIGHT = 0.2
NOD_WEIGHT = 0.25


@dataclass(frozen=True)
class DrowsyFeatures:
    """한 시점의 졸음 특징. 규칙 점수와 모델 B 입력에 함께 쓴다."""
    perclos: float              # 최근 10초 눈 감김 비율 (0~1)
    long_closures: int          # 최근 30초 긴 감김 횟수
    yawns: int                  # 최근 30초 하품 횟수
    nods: int                   # 최근 30초 고개 끄덕임 횟수

    def to_dict(self) -> dict:
        return asdict(self)


class DrowsyJudge:
    EVENT_TYPES = (DROWSY,)
    MODEL_VERSION = "drowsy-rule-v0.4"   # 모델 B로 바꾸면 버전도 바꾼다

    def __init__(self):
        self._was_prone = False
        self._prone_sure = False

    def hold_seconds(self, event_type: str, sensitivity: Sensitivity) -> float:
        return sensitivity.hold_seconds

    def reset(self) -> None:
        self._was_prone = self._prone_sure = False

    def evaluate(self, ctx: FrameContext, prone: bool) -> bool:
        if prone:
            if not self._was_prone:          # 엎드린 순간, 직전 구간이 졸렸는지 한 번 계산
                self._was_prone = True
                last_face = next((fr for fr in reversed(ctx.frames) if fr.face), None)
                before = self.score(ctx, until=last_face.at) if last_face else None
                self._prone_sure = before is not None and before >= PRONE_SURE_SCORE
            policy = ctx.sensitivity.prone_policy
            return policy == "REACT" or (policy == "SURE_ONLY" and self._prone_sure)

        self._was_prone = self._prone_sure = False
        if not ctx.face:
            return False
        score = self.score(ctx)
        return score is not None and score >= ctx.sensitivity.score_threshold

    def score(self, ctx: FrameContext, until: datetime | None = None) -> float | None:
        """졸음 점수 0~1. 판단할 수 없으면 None."""
        f = self.features(ctx, until)
        if f is None:
            return None
        bonus = (LONG_CLOSURE_WEIGHT * f.long_closures
                 + YAWN_WEIGHT * f.yawns
                 + NOD_WEIGHT * f.nods)
        return min(1.0, f.perclos + bonus)

    def features(self, ctx: FrameContext, until: datetime | None = None) -> DrowsyFeatures | None:
        """until 시점의 졸음 특징. 눈 값이 부족하면 None (판단 보류)."""
        end = until or ctx.now
        perclos = _perclos(ctx, ctx.recent(PERCLOS_WINDOW_SECONDS, until=end), end)
        if perclos is None:
            return None
        window = [fr for fr in ctx.recent(SIGNAL_WINDOW_SECONDS, until=end) if fr.face]
        return DrowsyFeatures(
            perclos=perclos,
            long_closures=_count_long_closures(ctx, window),
            yawns=_count_yawns(ctx, window),
            nods=_count_nods(ctx, window),
        )


# ===== 신호 계산 =====

def _pitch_range(ctx: FrameContext) -> tuple[float, float]:
    """기준 자세(화면·자료)들의 고개 상하 각도 범위."""
    cal = ctx.calibration
    pitches = [cal.screen.headPitch] + ([cal.material.headPitch] if cal.material else [])
    return min(pitches), max(pitches)


def _eye_reliable(ctx: FrameContext, f: dict) -> bool:
    """고개가 기준 자세 근처일 때만 눈 값을 믿는다."""
    pitch, yaw = f.get("headPitch"), f.get("headYaw")
    if pitch is None or yaw is None:
        return False
    low, high = _pitch_range(ctx)
    if not low - EYE_VALID_PITCH_MARGIN <= pitch <= high + EYE_VALID_PITCH_MARGIN:
        return False
    return abs(yaw - ctx.view_for(f).headYaw) <= EYE_VALID_YAW


def _eye_base(ctx: FrameContext, f: dict) -> float:
    cal = ctx.calibration
    if cal.material is not None and abs(cal.screen.headPitch - cal.material.headPitch) < POSE_SEPARATION_DEGREES:
        return (cal.screen.eye_openness + cal.material.eye_openness) / 2
    return ctx.view_for(f).eye_openness


def _eye_closed(ctx: FrameContext, f: dict) -> bool | None:
    """기준 자세 대비 눈이 감겼는지. 값이 없거나 믿을 수 없는 자세면 None."""
    left, right = f.get("leftEyeOpenness"), f.get("rightEyeOpenness")
    if left is None or right is None or not _eye_reliable(ctx, f):
        return None
    base = _eye_base(ctx, f)
    return base > 0 and ((left + right) / 2) / base < EYE_CLOSED_RATIO


def _perclos(ctx: FrameContext, window: Sequence[Frame], end: datetime) -> float | None:
    if not window or seconds_between(window[0].at, end) < PERCLOS_WINDOW_SECONDS * MIN_WINDOW_COVERAGE:
        return None
    closed = valid = 0
    for fr in window:
        if not fr.face:
            continue
        state = _eye_closed(ctx, fr.features)
        if state is None:
            continue
        valid += 1
        closed += state
    if valid == 0 or valid < len(window) * MIN_VALID_FRAME_RATIO:
        return None
    return closed / valid


def _runs(window: Sequence[Frame], is_on) -> list[float]:
    """조건이 이어진 구간들의 길이(초). 구간 끝은 조건이 풀린 첫 프레임 시각."""
    lengths, start = [], None
    for fr in window:
        on = is_on(fr.features)
        if on and start is None:
            start = fr.at
        elif not on and start is not None:
            lengths.append(seconds_between(start, fr.at))
            start = None
    if start is not None:
        lengths.append(seconds_between(start, window[-1].at))
    return lengths


def _count_long_closures(ctx: FrameContext, window: Sequence[Frame]) -> int:
    runs = _runs(window, lambda f: _eye_closed(ctx, f) is True)
    return sum(1 for length in runs if length >= LONG_CLOSURE_SECONDS)


def _count_yawns(ctx: FrameContext, window: Sequence[Frame]) -> int:
    def mouth_wide(f: dict) -> bool:
        mouth = f.get("mouthOpenness")
        return mouth is not None and mouth - ctx.view_for(f).mouthOpenness >= YAWN_MOUTH_DELTA

    return sum(1 for length in _runs(window, mouth_wide) if length >= YAWN_MIN_SECONDS)


def _count_nods(ctx: FrameContext, window: Sequence[Frame]) -> int:
    """빠르게 떨어지면서 눈이 감기고, 곧 다시 올라오는 고개 움직임.
    필기하려고 숙일 때는 눈을 뜨고 있어서, 위를 보다가 내려오는 건 평소 자세보다 높은 데서 시작해서 세지 않는다."""
    frames = [fr for fr in window if fr.features.get("headPitch") is not None]
    ceiling = _pitch_range(ctx)[1] + NOD_START_MARGIN
    count, i = 0, 0
    while i < len(frames):
        start = frames[i]
        p0 = start.features["headPitch"]
        floor = ctx.view_for(start.features).headPitch - NOD_BELOW_POSE
        nod_end = None
        for j in range(i + 1, len(frames)):
            if seconds_between(start.at, frames[j].at) > NOD_DROP_SECONDS:
                break
            bottom = frames[j].features["headPitch"]
            if p0 > ceiling or p0 - bottom < NOD_DROP_DEGREES or bottom > floor:
                continue
            yaws = [fr.features.get("headYaw") or 0.0 for fr in frames[i:j + 1]]
            if max(yaws) - min(yaws) > NOD_MAX_YAW_CHANGE:
                continue
            eyes_closed = any(_eye_closed(ctx, fr.features) is True for fr in frames[i:j + 1])
            if not eyes_closed:
                continue
            nod_end = _recovered_at(frames, j, bottom, (p0 - bottom) / 2)
            if nod_end is not None:
                break
        if nod_end is not None:
            count += 1
            i = nod_end + 1
        else:
            i += 1
    return count


def _recovered_at(frames: Sequence[Frame], bottom_idx: int, bottom: float, rise: float) -> int | None:
    bottom_at = frames[bottom_idx].at
    for k in range(bottom_idx + 1, len(frames)):
        if seconds_between(bottom_at, frames[k].at) > NOD_RECOVER_SECONDS:
            return None
        if frames[k].features["headPitch"] >= bottom + rise:
            return k
    return None
