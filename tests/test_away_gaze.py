"""얼굴/자리 이탈 · 시선 이탈 (담당: 성유민)."""
from datetime import timedelta

from app.detection.away_gaze import AwayGazeJudge
from app.detection.base import AWAY, DROWSY, GAZE_OFF, Frame, FrameContext
from app.detection.detector import Detector, ReactionEnded, ReactionStarted
from app.detection.thresholds import SENSITIVITY
from tests.helpers import CAL, T0, face, frames, no_face, run

S = timedelta(seconds=1)


def started(signals):
    return [s for s in signals if isinstance(s, ReactionStarted)]


def ctx_of(history, features):
    """history: [(at, features)], 마지막 프레임이 지금."""
    fr = tuple(Frame(at, f) for at, f in history) + (Frame(T0 + 100 * S, features),)
    return FrameContext(T0 + 100 * S, features, fr, CAL, SENSITIVITY["NORMAL"])


# ===== 판정기 단위 =====

def test_정면이면_이탈_아님():
    r = AwayGazeJudge().evaluate(ctx_of([], face()))
    assert (r.away, r.gaze_off, r.prone) == (False, False, False)


def test_자료_보는_자세는_시선_이탈_아님():
    r = AwayGazeJudge().evaluate(ctx_of([], face(yaw=0.5, pitch=-27.5)))
    assert r.gaze_off is False


def test_고개를_크게_돌리거나_홍채가_끝에_있으면_시선_이탈():
    assert AwayGazeJudge().evaluate(ctx_of([], face(yaw=45))).gaze_off
    assert AwayGazeJudge().evaluate(ctx_of([], face(iris_x=0.9))).gaze_off


def test_얼굴이_없으면_자리_이탈_조건():
    r = AwayGazeJudge().evaluate(ctx_of([], no_face()))
    assert r.away and not r.prone


def test_숙여지다_사라지면_엎드림():
    history = [(T0 + 95 * S + i * S / 5, face(pitch=-10 - i * 1.0)) for i in range(25)]
    r = AwayGazeJudge().evaluate(ctx_of(history, no_face()))
    assert r.prone and not r.away


# ===== 지속 시간까지 포함 =====

def test_얼굴이_30초_이상_없으면_AWAY():
    d = Detector(CAL, "NORMAL")
    sig = run(d, frames(T0, 10, lambda i: face()))
    sig += run(d, frames(T0 + 10 * S, 29, lambda i: no_face()))
    assert started(sig) == []
    sig += run(d, frames(T0 + 39 * S, 5, lambda i: no_face()))
    assert [s.event_type for s in started(sig)] == [AWAY]
    assert started(sig)[0].started_at == T0 + 10 * S


def test_고개를_돌린_채_지속되면_GAZE_OFF():
    d = Detector(CAL, "NORMAL")
    run(d, frames(T0, 5, lambda i: face()))
    sig = run(d, frames(T0 + 5 * S, 40, lambda i: face(yaw=45)))
    assert [x.event_type for x in started(sig)] == [GAZE_OFF]


def test_엎드림은_LOW면_반응하지_않는다():
    d = Detector(CAL, "LOW")
    run(d, frames(T0, 10, lambda i: face()))
    run(d, frames(T0 + 10 * S, 5, lambda i: face(pitch=-10 - i * 1.5)))
    assert started(run(d, frames(T0 + 15 * S, 90, lambda i: no_face()))) == []


def test_엎드림은_HIGH면_졸음으로_반응한다():
    d = Detector(CAL, "HIGH")
    run(d, frames(T0, 10, lambda i: face()))
    run(d, frames(T0 + 10 * S, 5, lambda i: face(pitch=-10 - i * 1.5)))
    sig = run(d, frames(T0 + 15 * S, 30, lambda i: no_face()))
    assert [x.event_type for x in started(sig)] == [DROWSY]

# ===== 엎드림·자리 이탈 깜빡임 (#15, P01 수집 데이터) =====

def lie_down(d, start):
    """정면 10초 → 5초 동안 고개가 숙여짐. 다음 시각을 돌려준다."""
    run(d, frames(start, 10, lambda i: face()))
    run(d, frames(start + 10 * S, 5, lambda i: face(pitch=-10 - i * 1.5)))
    return start + 15 * S


def test_엎드린_채_얼굴이_잠깐씩_잡혀도_엎드림을_유지한다():
    d = Detector(CAL, "LOW")
    t = lie_down(d, T0)
    # 60초 동안 5초마다 얼굴이 0.2초 잡힘 (잘못 잡힌 고개 각도 +6.7°)
    sig = run(d, frames(t, 60, lambda i: face(pitch=6.7) if i % 25 == 0 and i else no_face()))
    assert started(sig) == []
    assert d.away_gaze._prone


def test_사라진_뒤_1초_이상_계속_보이면_돌아온_것():
    d = Detector(CAL, "LOW")
    t = lie_down(d, T0)
    run(d, frames(t, 10, lambda i: no_face()))
    run(d, frames(t + 10 * S, 1.2, lambda i: face()))
    assert not d.away_gaze._prone and not d.away_gaze._face_lost


def test_둘러보다_일어나_나가면_엎드림이_아니라_자리_이탈():
    d = Detector(CAL, "NORMAL")
    run(d, frames(T0, 10, lambda i: face()))
    run(d, frames(T0 + 10 * S, 4, lambda i: face(pitch=15)))      # 위를 둘러봄
    run(d, frames(T0 + 14 * S, 1, lambda i: face(pitch=-2)))      # 일어서며 고개가 내려옴
    sig = run(d, frames(T0 + 15 * S, 35, lambda i: no_face()))
    assert [x.event_type for x in started(sig)] == [AWAY]


def test_사라지기_직전_프레임_하나가_튀어도_엎드림():
    history = [(T0 + 95 * S + i * S / 5, face(pitch=-40)) for i in range(24)]
    history.append((T0 + 99.8 * S, face(pitch=6.7)))
    r = AwayGazeJudge().evaluate(ctx_of(history, no_face()))
    assert r.prone and not r.away

def test_사라진_뒤_1초_미만으로_보이면_아직_엎드림():
    d = Detector(CAL, "LOW")
    t = lie_down(d, T0)
    run(d, frames(t, 10, lambda i: no_face()))
    run(d, frames(t + 10 * S, 0.6, lambda i: face()))
    assert d.away_gaze._prone
