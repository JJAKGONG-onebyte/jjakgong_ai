"""영상 → jsonl 변환 (영상 처리 부분은 가짜로 바꿔서 파일 구성만 확인)."""
import math

from training import video_to_jsonl as v
from training.client_log import load_client_log
from training.labels import intervals


def fake_features(eye):
    return {"facePresent": True, "headYaw": 1.0, "headPitch": -3.0, "headRoll": 0.0,
            "leftEyeOpenness": eye, "rightEyeOpenness": eye, "irisOffsetX": 0.0,
            "irisOffsetY": 0.1, "mouthOpenness": 0.02, "faceSize": 0.08}


def test_RLDD_참가자를_또렷함·졸림_두_파일로_만든다(tmp_path, monkeypatch):
    folder = tmp_path / "Fold1_part1" / "03"
    folder.mkdir(parents=True)
    (folder / "0.MOV").write_bytes(b"")
    (folder / "10.mp4").write_bytes(b"")
    eyes = {"0.MOV": 0.8, "10.mp4": 0.2}
    monkeypatch.setattr(v, "video_features",
                        lambda path, model: [(i * 200, fake_features(eyes[path.name])) for i in range(300)])
    paths = v.convert_rldd_participant(folder, tmp_path / "m.task", tmp_path, "Fold1_part1")
    alert, drowsy = (load_client_log(p) for p in paths)
    assert alert.participant == drowsy.participant == "RLDD03"
    # 졸림 파일도 기준값은 또렷함 영상 앞 5초로 잡는다
    assert drowsy.calibrations[-1][1].screen.eye_openness == 0.8
    assert {i.label for i in intervals(alert)} == {"FOCUSED_SCREEN", "FOCUSED"}
    assert "DROWSY" in {i.label for i in intervals(drowsy)}
    assert alert.frames[-1].at < drowsy.frames[0].at


def test_고개_각도는_수집_도구_계산과_같다():
    # 고개를 숙이면(앞 방향 벡터 y가 음수) pitch가 음수
    a = math.radians(-20)
    m = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    m[1][2], m[2][2] = math.sin(a), math.cos(a)
    m[1][1], m[2][1] = math.cos(a), -math.sin(a)
    assert v.head_pose(m)["headPitch"] == -20.0
