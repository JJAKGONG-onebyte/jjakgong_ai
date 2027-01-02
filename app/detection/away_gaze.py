"""얼굴/자리 이탈 · 시선 이탈 판정 (담당: 성유민).

모델 A(정면 / 숙임 / 이탈)로 바꿀 때는 evaluate()의 규칙 부분만 교체하면 된다.
detector.py는 AwayGazeResult만 보고 지속 시간·반응을 처리한다.
"""
from dataclasses import dataclass
from datetime import timedelta
from statistics import median

from app.detection.base import AWAY, GAZE_OFF, FrameContext, seconds_between
from app.detection.thresholds import Sensitivity

# ===== 기준값 (초안) =====
AWAY_HOLD_SECONDS = 30                  # 얼굴 미검출 30초 (기능명세서, 강도와 무관)

GAZE_YAW_DEGREES = 25                   # 화면·자료 기준 대비 좌우
GAZE_PITCH_UP_DEGREES = 20              # 화면 기준보다 위
GAZE_PITCH_DOWN_DEGREES = 20            # 자료 기준보다 아래
GAZE_PITCH_DOWN_NO_MATERIAL_DEGREES = 30  # 자료 기준이 없을 때 화면 기준보다 아래
GAZE_IRIS_X = 0.8                       # 홍채 좌우 위치

PRONE_LOOKBACK_SECONDS = 5              # 얼굴이 사라지기 직전 이 구간의 고개 각도를 본다
PRONE_PITCH_BELOW_DOWN_VIEW = 10        # 아래 보는 기준 자세보다 이만큼 더 숙였으면 엎드림
PRONE_PITCH_DROP = 15                   # 구간 동안 이만큼 숙여지다 사라졌으면 엎드림
PRONE_DROP_BELOW_SCREEN = 10            # '숙여지다 사라짐'은 마지막 자세도 화면 기준보다 이만큼 낮아야 인정
FACE_RETURN_SECONDS = 1.0               # 사라진 뒤 얼굴이 이 시간 이상 계속 보여야 '돌아옴'. 더 짧은 검출은 무시

# 측정 불안정(UNKNOWN) 초안: 마스크·손으로 얼굴 가림·역광처럼 값이 프레임마다 크게 튈 때 판정을 보류한다.
# - 얼굴이 아예 사라지면 UNKNOWN이 아니라 위의 자리 이탈·엎드림 규칙을 따른다.
# - '얼굴 검출이 깜빡임'은 근거로 쓰지 않는다. 노트북 웹캠에서는 책을 보려고 고개를 숙이거나 젖힐 때도
#   정상적으로 깜빡이기 때문이다 (정상 작업 녹화에서 확인).
# 정상 작업 녹화(연출 수집, 4분 40초)에서 연속 프레임 사이 변화의 최대는 yaw 26.5°, pitch 16.2°, roll 5.0°.
# 기준값은 손으로 얼굴 가림(연출 9단계) 데이터로 확인해 조정한다.
UNKNOWN_WINDOW_SECONDS = 2.0            # 이 구간의 프레임을 본다
UNKNOWN_MIN_FRAMES = 6                  # 구간에 프레임이 이보다 적으면 판단하지 않는다
UNKNOWN_JUMP_DEGREES = (30, 20, 15)     # 연속 프레임 사이 yaw, pitch, roll이 이만큼 뛰면 '튐'
UNKNOWN_SIZE_JUMP_RATIO = 0.5           # faceSize가 직전 프레임보다 이 비율 넘게 변하면 '튐'
UNKNOWN_JUMP_COUNT = 3                  # 구간 안에 '튐'이 이만큼 이상이면 불안정
UNKNOWN_HOLD_SECONDS = 1.5              # 불안정이 멈춘 뒤에도 이 시간은 보류 (판정이 깜빡이지 않게)


@dataclass(frozen=True)
class AwayGazeResult:
    away: bool        # 자리 이탈 조건 성립
    gaze_off: bool    # 시선 이탈 조건 성립
    prone: bool       # 얼굴이 없지만 엎드림으로 판단 (자리 이탈 아님, 졸음 판정으로 넘김)
    unknown: bool = False   # 얼굴은 있으나 측정이 불안정해 판정 보류 (away, gaze_off는 모두 False)


class AwayGazeJudge:
    EVENT_TYPES = (AWAY, GAZE_OFF)
    MODEL_VERSION = "away-gaze-rule-v0.1"   # 모델 A로 바꾸면 버전도 바꾼다

    def __init__(self):
        self._face_lost = False
        self._prone = False
        self._seen_since = None   # 사라진 뒤 얼굴이 다시 보이기 시작한 시각
        self._unknown_until = None   # 이 시각까지 판정 보류

    def hold_seconds(self, event_type: str, sensitivity: Sensitivity) -> float:
        return AWAY_HOLD_SECONDS if event_type == AWAY else sensitivity.hold_seconds

    def reset(self) -> None:
        self._face_lost = self._prone = False
        self._seen_since = None
        self._unknown_until = None

    def evaluate(self, ctx: FrameContext) -> AwayGazeResult:
        if not ctx.face:
            self._seen_since = None
            if not self._face_lost:          # 얼굴이 막 사라진 순간에 한 번 판단
                self._face_lost = True
                self._prone = self._judge_prone(ctx)
            return AwayGazeResult(away=not self._prone, gaze_off=False, prone=self._prone)

        if self._face_lost and self._prone:
            # 엎드렸을 때 얼굴이 0.2초씩 잡혔다 사라지기를 반복해도 엎드림 판단을 유지한다.
            # 일정 시간 계속 보여야 진짜 돌아온 것으로 보고 상태를 푼다.
            # (일반 자리 이탈의 짧은 깜빡임은 detector의 GAP_TOLERANCE_SECONDS가 흡수한다)
            if self._seen_since is None:
                self._seen_since = ctx.now
            if seconds_between(self._seen_since, ctx.now) < FACE_RETURN_SECONDS:
                return AwayGazeResult(away=not self._prone, gaze_off=False, prone=self._prone)
        self._face_lost = self._prone = False
        self._seen_since = None
        if self._unstable(ctx):
            return AwayGazeResult(away=False, gaze_off=False, prone=False, unknown=True)
        return AwayGazeResult(away=False, gaze_off=self._gaze_off(ctx), prone=False)

    def _unstable(self, ctx: FrameContext) -> bool:
        """최근 구간에서 고개 각도·얼굴 크기가 프레임마다 크게 튀면 불안정. 멈춘 뒤에도 잠깐 보류를 유지한다."""
        recent = [fr for fr in ctx.recent(UNKNOWN_WINDOW_SECONDS) if fr.face]
        if len(recent) >= UNKNOWN_MIN_FRAMES:
            jumps = sum(self._jumped(a.features, b.features) for a, b in zip(recent, recent[1:]))
            if jumps >= UNKNOWN_JUMP_COUNT:
                self._unknown_until = ctx.now + timedelta(seconds=UNKNOWN_HOLD_SECONDS)
        return self._unknown_until is not None and ctx.now < self._unknown_until

    @staticmethod
    def _jumped(a: dict, b: dict) -> bool:
        for key, limit in zip(("headYaw", "headPitch", "headRoll"), UNKNOWN_JUMP_DEGREES):
            x, y = a.get(key), b.get(key)
            if x is not None and y is not None and abs(y - x) > limit:
                return True
        before, after = a.get("faceSize"), b.get("faceSize")
        return before is not None and after is not None and before > 0 and abs(after - before) / before > UNKNOWN_SIZE_JUMP_RATIO

    def _gaze_off(self, ctx: FrameContext) -> bool:
        cal, f = ctx.calibration, ctx.features
        yaw, pitch, iris_x = f.get("headYaw"), f.get("headPitch"), f.get("irisOffsetX")
        if yaw is None or pitch is None:
            return False
        yaw_dev = abs(yaw - cal.screen.headYaw)
        if cal.material is not None:
            yaw_dev = min(yaw_dev, abs(yaw - cal.material.headYaw))
            too_low = pitch < cal.material.headPitch - GAZE_PITCH_DOWN_DEGREES
        else:
            too_low = pitch < cal.screen.headPitch - GAZE_PITCH_DOWN_NO_MATERIAL_DEGREES
        too_high = pitch > cal.screen.headPitch + GAZE_PITCH_UP_DEGREES
        iris_off = iris_x is not None and abs(iris_x) > GAZE_IRIS_X
        return yaw_dev > GAZE_YAW_DEGREES or too_low or too_high or iris_off

    def _judge_prone(self, ctx: FrameContext) -> bool:
        """얼굴이 사라지기 직전 고개가 많이 숙여져 있었거나 점점 숙여졌으면 엎드림."""
        recent = [fr for fr in ctx.recent(PRONE_LOOKBACK_SECONDS)
                  if fr.face and fr.features.get("headPitch") is not None]
        if not recent:
            return False
        cal = ctx.calibration
        down_ref = cal.material.headPitch if cal.material else cal.screen.headPitch - 20
        first = recent[0].features["headPitch"]
        last = median(fr.features["headPitch"] for fr in recent[-3:])   # 프레임 하나가 튀어도 흔들리지 않게
        if last < down_ref - PRONE_PITCH_BELOW_DOWN_VIEW:
            return True
        # 둘러보다 일어나 나가는 경우(고개 든 프레임이 섞임)를 엎드림으로 보지 않도록
        # 마지막 자세도 화면 기준보다 확실히 낮을 때만 '숙여지다 사라짐'으로 본다
        return (first - last) >= PRONE_PITCH_DROP and last < cal.screen.headPitch - PRONE_DROP_BELOW_SCREEN