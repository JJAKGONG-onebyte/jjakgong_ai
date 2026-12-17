"""수집 도구가 브라우저에서 저장한 파일 읽기."""
import json

from training.build_dataset import load_sessions
from training.client_log import is_client_log, load_client_log

T0 = 1797492589000  # ms


def feat(pitch=2.0, eye=0.8):
    return {"facePresent": True, "headYaw": -1.0, "headPitch": pitch, "headRoll": 0.0,
            "leftEyeOpenness": eye, "rightEyeOpenness": eye, "irisOffsetX": 0.0,
            "irisOffsetY": 0.0, "mouthOpenness": 0.01, "faceSize": 0.06}


def write(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def client_rows(abort_material=False):
    rows = [{"type": "collect.session", "ts": T0, "participant": "P07", "mode": "연출", "glasses": "착용"}]
    ms = T0

    def frames(n, **kw):
        nonlocal ms
        for _ in range(n):
            ms += 200
            rows.append({"type": "features", "ts": ms, "features": feat(**kw)})

    def marker(kind, label, value=None):
        rows.append({"type": "collect.marker", "kind": kind, "label": label, "value": value, "ts": ms})

    marker("segment_start", "CALIBRATION_SCREEN"); frames(25); marker("segment_end", "CALIBRATION_SCREEN")
    marker("segment_start", "CALIBRATION_MATERIAL"); frames(25, pitch=-20.0, eye=0.5)
    marker("segment_end", "CALIBRATION_MATERIAL", "ABORT" if abort_material else None)
    marker("segment_start", "FOCUSED_SCREEN"); frames(200); marker("segment_end", "FOCUSED_SCREEN")
    return rows


def test_브라우저_파일을_읽고_캘리브레이션_구간으로_기준값을_다시_계산한다(tmp_path):
    s = load_client_log(write(tmp_path / "P07_연출.jsonl", client_rows()))
    assert s.participant == "P07"
    assert s.meta["glasses"] == "착용"
    assert len(s.frames) == 250
    cal = s.calibrations[-1][1]
    assert cal.screen.headPitch == 2.0
    assert cal.material.headPitch == -20.0
    assert [m["name"] for m in s.markers].count("segment_start") == 3


def test_중단한_캘리브레이션은_기준값으로_쓰지_않는다(tmp_path):
    s = load_client_log(write(tmp_path / "P07.jsonl", client_rows(abort_material=True)))
    assert s.calibrations[-1][1].material is None


def test_서버_로그와_브라우저_파일을_구분한다(tmp_path):
    client = write(tmp_path / "P07.jsonl", client_rows())
    server = write(tmp_path / "session-1-user-1-1.jsonl", [{"kind": "frame", "at": "2026-12-17T16:00:00", "features": feat()}])
    assert is_client_log(client) and not is_client_log(server)


def test_브라우저_파일만으로_데이터셋을_만든다(tmp_path):
    write(tmp_path / "P07.jsonl", client_rows())
    sessions = load_sessions(None, tmp_path)
    assert [s.participant for s in sessions] == ["P07"]
