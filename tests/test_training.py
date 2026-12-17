"""학습 코드: 로그 → 데이터셋 → 평가 (담당: 송유진)."""
import csv
from datetime import datetime, timedelta

import pytest

from app.feature_log import FeatureLogger
from training import evaluate
from training.build_dataset import build
from training.labels import FOCUSED, intervals, label_at
from training.logs import load_log
from tests.helpers import CAL, T0, face, frames

S = timedelta(seconds=1)


def long_blinks(i):
    return face(eye=0.05) if i % 25 < 4 else face()


def write_session(base, session_id, user_id, start, parts, markers=(), events=()):
    """parts: [(초, 라벨 또는 None, 특징값 함수)] 순서대로 이어 붙인다."""
    logger = FeatureLogger(str(base), session_id, user_id, start)
    logger.calibration(start, CAL)
    at = start
    for seconds, label, make in parts:
        if label:
            logger.marker("segment_start", at, label=label)
        for t, f in frames(at, seconds, make):
            logger.frame(t, f, None)
        at += timedelta(seconds=seconds)
        if label:
            logger.marker("segment_end", at, label=label)
    for name, when, extra in markers:
        logger.marker(name, when, **extra)
    for e in events:
        logger.label(*e)
    logger.close()
    return at


SCRIPT = [(120, "FOCUSED_SCREEN", lambda i: face()),
          (120, "DROWSY", long_blinks),
          (120, "FOCUSED_MATERIAL", lambda i: face(yaw=0.5, pitch=-27.5, eye=0.21))]


@pytest.fixture
def logs(tmp_path):
    for user in (1, 2, 3):
        write_session(tmp_path / "raw", 100 + user, user, T0 + user * timedelta(hours=1), SCRIPT)
    return tmp_path


def test_라벨_출처별_구간():
    from training.logs import SessionLog
    from pathlib import Path
    log = SessionLog(Path("session-1-user-1-000000.jsonl"), 1, 1)
    iso = lambda t: t.isoformat(timespec="milliseconds")
    log.markers = [
        {"name": "self_report", "at": iso(T0 + 600 * S), "value": 8},
        {"name": "quick_label", "at": iso(T0 + 300 * S), "label": "DROWSY"},
    ]
    log.events = [
        {"eventType": "GAZE_OFF", "startedAt": iso(T0 + 100 * S), "endedAt": iso(T0 + 130 * S),
         "falsePositive": True, "correctedLabel": "FOCUSED"},
        {"eventType": "AWAY", "startedAt": iso(T0 + 400 * S), "endedAt": iso(T0 + 450 * S),
         "falsePositive": False, "correctedLabel": None},
    ]
    found = intervals(log)
    assert label_at(found, T0 + 110 * S).label == FOCUSED                # 오탐 버튼 → 집중 (자기평가보다 우선)
    assert label_at(found, T0 + 270 * S).source == "quick"               # 직접 표시 직전 60초
    assert label_at(found, T0 + 420 * S).weak                            # 버튼 없는 반응은 정답 아님 → 자기평가만
    assert label_at(found, T0 - 10 * S) is None


def test_로그에서_30초_구간_데이터셋을_만든다(logs):
    out = logs / "dataset.csv"
    n = build(logs / "raw", out)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert n == len(rows) > 150
    labels = {r["label"] for r in rows}
    assert {"FOCUSED_SCREEN", "DROWSY", "FOCUSED_MATERIAL"} <= labels
    drowsy = [r for r in rows if r["label"] == "DROWSY"]
    assert all(r["label_source"] == "scripted" for r in drowsy)
    assert max(float(r["drowsy_long_closures"]) for r in drowsy) >= 5
    focused = [r for r in rows if r["label"].startswith("FOCUSED")]
    assert max(float(r["drowsy_rule_score"]) for r in focused) < 0.8
    assert {r["participant"] for r in rows} == {"U1", "U2", "U3"}


def test_기준값이_없는_로그는_건너뛴다(tmp_path):
    logger = FeatureLogger(str(tmp_path / "raw"), 9, 9, T0)
    for t, f in frames(T0, 60, lambda i: face()):
        logger.frame(t, f, None)
    logger.close()
    assert build(tmp_path / "raw", tmp_path / "d.csv") == 0


def test_규칙_평가는_오탐_없이_졸음을_잡는다(logs):
    build(logs / "raw", logs / "dataset.csv")
    rows, _ = evaluate.load(str(logs / "dataset.csv"), "DROWSY", use_weak=True)
    m = evaluate.metrics(rows, evaluate.rule_predictions(rows, "DROWSY", 0.8), 5)
    assert m["false_alerts_per_hour"] == 0
    assert m["episodes"] == 3 and m["episode_recall"] == 1.0
    assert m["median_latency_s"] <= 30


def test_지속_조건을_걸면_반응이_늦어진다(logs):
    build(logs / "raw", logs / "dataset.csv")
    rows, _ = evaluate.load(str(logs / "dataset.csv"), "DROWSY", use_weak=True)
    raw = evaluate.rule_predictions(rows, "DROWSY", 0.8)
    fast = evaluate.metrics(rows, raw, 5)["median_latency_s"]
    slow = evaluate.metrics(rows, evaluate.apply_hold(rows, raw, 6, 5), 5)["median_latency_s"]
    assert slow > fast


def test_시간당_오탐은_반응이_새로_시작된_횟수로_센다():
    t = lambda s: T0 + s * S
    rows = [evaluate.Row("U1", "1", t(5 * i), False, False, {}) for i in range(720)]   # 음성 1시간
    pred = [i in (10, 11, 12, 300) for i in range(720)]                                 # 반응 2번
    assert evaluate.metrics(rows, pred, 5)["false_alerts_per_hour"] == 2


def test_모델은_사람_단위로_나눠_평가한다(logs):
    pytest.importorskip("sklearn")
    build(logs / "raw", logs / "dataset.csv")
    rows, names = evaluate.load(str(logs / "dataset.csv"), "DROWSY", use_weak=True)
    pred = evaluate.model_predictions(rows, names, 0.5)
    m = evaluate.metrics(rows, pred, 5)
    assert m["recall"] > 0.5 and m["false_alerts_per_hour"] <= 1


# ===== 수집 도구(tools/collector) 표시 =====

def collector_log(markers, seconds=900):
    from training.logs import SessionLog
    from pathlib import Path
    from app.detection.base import Frame
    log = SessionLog(Path("session-1-user-1-000000.jsonl"), 1, 1)
    log.frames = [Frame(T0 + i * S, face()) for i in range(seconds)]
    iso = lambda t: t.isoformat(timespec="milliseconds")
    log.markers = [dict(m, at=iso(m["at"])) for m in markers]
    return log


def test_이_단계_다시로_중단한_구간은_버린다():
    log = collector_log([
        {"name": "segment_start", "at": T0 + 10 * S, "label": "GAZE_OFF"},
        {"name": "segment_end", "at": T0 + 30 * S, "label": "GAZE_OFF", "value": "ABORT"},
        {"name": "segment_start", "at": T0 + 40 * S, "label": "GAZE_OFF"},
        {"name": "segment_end", "at": T0 + 100 * S, "label": "GAZE_OFF"},
    ])
    found = intervals(log)
    assert label_at(found, T0 + 20 * S) is None
    assert label_at(found, T0 + 50 * S).label == "GAZE_OFF"


def test_캘리브레이션_구간은_집중으로_본다():
    log = collector_log([
        {"name": "segment_start", "at": T0, "label": "CALIBRATION_MATERIAL"},
        {"name": "segment_end", "at": T0 + 5 * S, "label": "CALIBRATION_MATERIAL"},
    ])
    assert label_at(intervals(log), T0 + 2 * S).label == "FOCUSED_MATERIAL"


def test_자리_비워요부터_돌아왔어요까지가_AWAY():
    log = collector_log([
        {"name": "quick_label", "at": T0 + 100 * S, "label": "AWAY"},
        {"name": "quick_label", "at": T0 + 400 * S, "label": "RETURNED"},
    ])
    found = intervals(log)
    assert label_at(found, T0 + 90 * S) is None             # 누르기 전은 자리 이탈 아님
    assert label_at(found, T0 + 250 * S).label == "AWAY"
    assert label_at(found, T0 + 410 * S) is None
    assert all(iv.label != "RETURNED" for iv in found)


def test_돌아왔어요를_안_누르면_기록_끝까지_최대_30분():
    log = collector_log([{"name": "quick_label", "at": T0 + 100 * S, "label": "AWAY"}], seconds=600)
    away, = [iv for iv in intervals(log) if iv.label == "AWAY"]
    assert away.end == T0 + 599 * S
