"""졸음 (담당: 송유진)."""
from datetime import timedelta

from app.detection.base import Frame, FrameContext
from app.detection.detector import DROWSY, Detector, ReactionStarted
from app.detection.drowsy import DrowsyJudge
from app.detection.thresholds import SENSITIVITY
from tests.helpers import CAL, SCREEN, T0, face, frames, no_face, run

S = timedelta(seconds=1)


def started(signals):
    return [s for s in signals if isinstance(s, ReactionStarted)]


def ctx_with(items, sensitivity="NORMAL"):
    fr = tuple(Frame(at, f) for at, f in items)
    at, f = items[-1]
    return FrameContext(at, f, fr, CAL, SENSITIVITY[sensitivity])


# ===== 판정기 단위 =====

def test_점수는_최근_10초_눈_감김_비율():
    judge = DrowsyJudge()
    assert judge.score(ctx_with(frames(T0, 11, lambda i: face()))) == 0.0
    assert judge.score(ctx_with(frames(T0, 11, lambda i: face(eye=0.05)))) == 1.0
    half = judge.score(ctx_with(frames(T0, 11, lambda i: face(eye=0.05 if i % 2 else 0.30))))
    assert 0.4 < half < 0.6


def test_구간이_덜_찼으면_판단_보류():
    assert DrowsyJudge().score(ctx_with(frames(T0, 3, lambda i: face(eye=0.05)))) is None


def test_자료를_볼_때는_자료_자세의_눈_기준값을_쓴다():
    # 자료 기준 눈 뜬 정도 0.215 → 0.2는 감긴 게 아님 (화면 기준 0.305였다면 감긴 것에 가까움)
    score = DrowsyJudge().score(ctx_with(frames(T0, 11, lambda i: face(pitch=-27.5, eye=0.2))))
    assert score == 0.0


def test_얼굴이_없고_엎드림도_아니면_졸음_아님():
    assert DrowsyJudge().evaluate(ctx_with(frames(T0, 11, lambda i: no_face())), prone=False) is False


def test_엎드림_정책():
    awake = frames(T0, 11, lambda i: face())
    sleepy = frames(T0, 11, lambda i: face(eye=0.05))
    gone = [(T0 + 12 * S, no_face())]
    assert DrowsyJudge().evaluate(ctx_with(awake + gone, "LOW"), prone=True) is False
    assert DrowsyJudge().evaluate(ctx_with(awake + gone, "NORMAL"), prone=True) is False
    assert DrowsyJudge().evaluate(ctx_with(sleepy + gone, "NORMAL"), prone=True) is True
    assert DrowsyJudge().evaluate(ctx_with(awake + gone, "HIGH"), prone=True) is True


# ===== 지속 시간까지 포함 =====

def test_눈을_감고_있으면_NORMAL은_DROWSY():
    d = Detector(CAL, "NORMAL")
    run(d, frames(T0, 10, lambda i: face()))
    s = started(run(d, frames(T0 + 10 * S, 60, lambda i: face(eye=0.05))))
    assert [x.event_type for x in s] == [DROWSY]
    assert 10 <= (s[0].started_at - T0).total_seconds() <= 20


def test_강도가_HIGH면_더_빨리_LOW면_더_늦게_반응한다():
    def first_reaction_time(sensitivity):
        d = Detector(CAL, sensitivity)
        run(d, frames(T0, 10, lambda i: face()))
        for at, f in frames(T0 + 10 * S, 120, lambda i: face(eye=0.05)):
            if started(d.update(at, f)):
                return at
        return None

    high, normal, low = (first_reaction_time(s) for s in ("HIGH", "NORMAL", "LOW"))
    assert high < normal < low


def test_깜빡임은_졸음이_아니다():
    d = Detector(CAL, "HIGH")
    assert started(run(d, frames(T0, 120, lambda i: face(eye=0.05 if i % 15 == 0 else 0.30)))) == []


# ===== v0.2: 긴 눈 감김 · 하품 · 고개 끄덕임 =====

def with_(f, **values):
    return dict(f, **values)


def long_blinks(i):
    """5초(25프레임)마다 0.8초(4프레임) 눈 감김."""
    return face(eye=0.05) if i % 25 < 4 else face()


def feats(items, sensitivity="NORMAL"):
    return DrowsyJudge().features(ctx_with(items, sensitivity))


def test_보통_깜빡임은_긴_감김이_아니다():
    f = feats(frames(T0, 31, lambda i: face(eye=0.05) if i % 15 == 0 else face()))
    assert f.long_closures == 0


def test_0_6초_이상_감으면_긴_감김으로_센다():
    f = feats(frames(T0, 31, long_blinks))
    assert f.long_closures == 6


def test_긴_감김이_반복되면_졸음으로_반응한다():
    d = Detector(CAL, "NORMAL")
    run(d, frames(T0, 10, lambda i: face()))
    sig = run(d, frames(T0 + 10 * S, 80, long_blinks))
    assert [x.event_type for x in started(sig)] == [DROWSY]


def test_입을_2초_이상_크게_벌리면_하품():
    yawn = frames(T0, 31, lambda i: with_(face(), mouthOpenness=0.5) if 50 <= i < 65 else face())
    assert feats(yawn).yawns == 1


def test_말하기처럼_짧게_벌리는_건_하품이_아니다():
    talking = frames(T0, 31, lambda i: with_(face(), mouthOpenness=0.4) if i % 5 < 2 else face())
    assert feats(talking).yawns == 0


def test_하품_한_번만으로는_졸음이_아니다():
    d = Detector(CAL, "HIGH")
    sig = run(d, frames(T0, 90, lambda i: with_(face(), mouthOpenness=0.5) if 100 <= i < 115 else face()))
    assert started(sig) == []


def nod(i):
    """10초(50프레임)마다: 0.6초 동안 고개가 15도 떨어지며 눈이 감기고 1초 뒤 다시 올라옴."""
    phase = i % 50
    if 20 <= phase < 23:
        return face(pitch=-6.2 - 5 * (phase - 19), eye=0.05)
    if 23 <= phase < 28:
        return face(pitch=-21.2, eye=0.05)
    return face()


def test_눈_감으며_고개가_툭_떨어졌다_올라오면_끄덕임():
    assert feats(frames(T0, 31, nod)).nods == 3


def writing(i):
    """15초마다: 0.8초 만에 노트 자세로 숙여 4초 필기 후 화면으로 복귀 (눈은 뜬 상태)."""
    phase = i % 75
    if 30 <= phase < 34:
        return face(pitch=-6.2 - 5.3 * (phase - 29), eye=0.22)
    if 34 <= phase < 54:
        return face(yaw=0.5, pitch=-27.5, eye=0.21)
    return face()


def test_필기하려고_숙이는_건_끄덕임이_아니다():
    assert feats(frames(T0, 31, writing)).nods == 0


def test_화면과_노트를_오가며_필기해도_졸음으로_반응하지_않는다():
    d = Detector(CAL, "HIGH")
    assert started(run(d, frames(T0, 180, writing))) == []


def test_신호가_겹치면_점수가_올라간다():
    # 눈을 반쯤 자주 감는 상태(PERCLOS 약 0.5)만으로는 NORMAL 기준 0.8 미만
    half = lambda i: face(eye=0.05) if i % 2 else face()
    judge = DrowsyJudge()
    only_eyes = judge.score(ctx_with(frames(T0, 31, half)))
    assert only_eyes < 0.8
    # 같은 상태에서 하품 2번이 더해지면 기준을 넘음
    both = frames(T0, 31, lambda i: with_(half(i), mouthOpenness=0.5) if (20 <= i < 32 or 90 <= i < 102) else half(i))
    assert judge.score(ctx_with(both)) >= 0.8


def test_특징값은_모델_입력으로_쓸_수_있게_dict로_꺼낸다():
    f = feats(frames(T0, 31, long_blinks))
    assert set(f.to_dict()) == {"perclos", "long_closures", "yawns", "nods"}
    assert DrowsyJudge.MODEL_VERSION == "drowsy-rule-v0.4"


# ===== v0.3: 실제 첫 수집(P01)에서 나온 오탐 방지 =====

def test_고개를_크게_젖히면_눈_값을_믿지_않는다():
    """물 마시기·기지개처럼 고개를 젖히면 눈꺼풀이 감긴 것처럼 찍히지만 감김으로 세지 않는다."""
    f = feats(frames(T0, 31, lambda i: face(pitch=30, eye=0.05) if i % 10 < 4 else face()))
    assert f.long_closures == 0
    assert f.perclos == 0


def test_고개를_옆으로_돌리면서_떨어지는_건_끄덕임이_아니다():
    """머리 넘기기·둘러보기: 눈이 감기고 고개가 내려가도 좌우로 크게 돌면 끄덕임 아님."""
    def swing(i):
        phase = i % 50
        if 20 <= phase < 23:
            return face(pitch=-6.2 - 5 * (phase - 19), yaw=1.8 + 8 * (phase - 19), eye=0.05)
        if 23 <= phase < 28:
            return face(pitch=-21.2, yaw=25, eye=0.05)
        return face()
    assert feats(frames(T0, 31, swing)).nods == 0


def test_위를_봤다가_돌아오는_건_끄덕임이_아니다():
    def look_up(i):
        phase = i % 50
        if 10 <= phase < 20:
            return face(pitch=20, eye=0.05)
        if 20 <= phase < 23:
            return face(pitch=20 - 10 * (phase - 19), eye=0.05)
        return face()
    assert feats(frames(T0, 31, look_up)).nods == 0


def test_화면과_자료_자세가_가까우면_눈_기준값은_평균():
    from app.detection.calibration import Calibration
    from app.detection.drowsy import _eye_base
    from tests.helpers import MATERIAL, SCREEN
    near = Calibration(SCREEN, MATERIAL.__class__(**{**MATERIAL.__dict__, "headPitch": -12.0}))
    ctx = FrameContext(T0, face(), (), near, SENSITIVITY["NORMAL"])
    assert abs(_eye_base(ctx, face()) - (SCREEN.eye_openness + near.material.eye_openness) / 2) < 1e-9
    far = FrameContext(T0, face(), (), CAL, SENSITIVITY["NORMAL"])
    assert _eye_base(far, face()) == SCREEN.eye_openness


# ===== v0.4: 감김 기준 0.5 → 0.4 (P01 자연 수집 약 11시간) =====

def test_눈을_내려_읽을_때_작아진_눈은_감김이_아니다():
    """고개는 화면 쪽인데 눈만 내려 자료를 보면 눈이 기준의 45% 정도로 작아진다 (12/25·12/26 오탐)."""
    reading = SCREEN.eye_openness * 0.45
    f = feats(frames(T0, 31, lambda i: face(eye=reading)))
    assert f.perclos == 0 and f.long_closures == 0


def test_진짜로_감은_눈은_여전히_감김():
    closed = SCREEN.eye_openness * 0.2
    f = feats(frames(T0, 31, lambda i: face(eye=closed) if i % 25 < 10 else face()))
    assert f.perclos > 0.3 and f.long_closures >= 5
