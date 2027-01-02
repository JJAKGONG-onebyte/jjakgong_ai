"""측정 불안정(UNKNOWN) 판정 테스트 (담당: 성유민). 기존 tests/test_away_gaze.py에 합쳐도 된다."""
from datetime import datetime, timedelta
from types import SimpleNamespace as N

from app.detection.away_gaze import AwayGazeJudge
from app.detection.base import Frame, FrameContext

CAL = N(screen=N(headYaw=0, headPitch=-5), material=N(headYaw=0, headPitch=-25))
T0 = datetime(2027, 1, 2, 12, 0, 0)
STEP = timedelta(seconds=0.2)


def face(yaw=0.0, pitch=-5.0, roll=0.0, size=0.15):
    return {"facePresent": True, "headYaw": yaw, "headPitch": pitch, "headRoll": roll,
            "faceSize": size, "irisOffsetX": 0.0}


NO_FACE = {"facePresent": False, "headYaw": None, "headPitch": None, "headRoll": None,
           "faceSize": None, "irisOffsetX": None}


def run(seq, judge=None):
    """0.2초 간격(초당 5회)으로 특징값을 넣고 프레임마다의 결과를 돌려준다."""
    judge, frames, out = judge or AwayGazeJudge(), [], []
    for i, features in enumerate(seq):
        now = T0 + i * STEP
        frames = [f for f in frames if (now - f.at).total_seconds() <= 40] + [Frame(now, features)]
        out.append(judge.evaluate(FrameContext(now, features, tuple(frames), CAL, None)))
    return out


def shaking(n=20):
    return [face(yaw=60 if i % 2 else -60) for i in range(n)]


def test_정상_작업의_작은_떨림은_불안정이_아니다():
    seq = [face(yaw=(i % 3) - 1, pitch=-5 + (i % 4) * 0.5, size=0.15 + (i % 2) * 0.005) for i in range(100)]
    assert not any(r.unknown for r in run(seq))


def test_각도가_프레임마다_크게_튀면_판정을_보류한다():
    r = run([face()] * 20 + shaking())[-1]
    assert r.unknown and not r.gaze_off and not r.away


def test_얼굴_크기가_프레임마다_크게_튀어도_판정을_보류한다():
    seq = [face()] * 20 + [face(size=0.15 if i % 2 else 0.4) for i in range(20)]
    assert run(seq)[-1].unknown


def test_불안정한_동안에는_옆을_보는_각도여도_시선_이탈로_세지_않는다():
    seq = [face(yaw=40 + (60 if i % 2 else 0)) for i in range(30)]
    assert not any(r.gaze_off for r in run(seq)[10:])


def test_빠르게_한_번_고개를_돌리는_정상_동작은_불안정이_아니다():
    seq = [face()] * 20 + [face(yaw=20), face(yaw=45), face(yaw=45)] + [face(yaw=45)] * 20
    r = run(seq)
    assert not any(x.unknown for x in r)
    assert r[-1].gaze_off


def test_불안정이_멈추면_보류_시간_뒤_해제된다():
    r = run(shaking() + [face()] * 30)
    assert r[20].unknown and r[22].unknown          # 멈춘 직후에는 보류가 이어짐
    assert not r[-1].unknown                        # 1.5초가 지나면 풀림


def test_얼굴이_사라지면_불안정이_아니라_자리_이탈_규칙을_따른다():
    r = run([face()] * 30 + [NO_FACE] * 10)[-1]
    assert r.away and not r.unknown


def test_얼굴_검출이_깜빡이는_것만으로는_불안정이_아니다():
    # 노트북 웹캠은 책을 보려고 고개를 숙이거나 젖힐 때 얼굴이 정상적으로 깜빡인다
    seq = [face()] * 20 + [face(pitch=-18), NO_FACE, face(pitch=-19), NO_FACE, face(pitch=-30), NO_FACE, face(pitch=-5), face(pitch=-4)]
    assert not any(x.unknown for x in run(seq))


def test_reset하면_보류가_풀린다():
    judge = AwayGazeJudge()
    run(shaking(), judge)
    judge.reset()
    assert not run([face()] * 10, judge)[-1].unknown