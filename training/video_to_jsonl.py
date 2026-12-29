"""영상 → 수집 도구 형식 jsonl (외부 데이터용, 예: UTA-RLDD).

브라우저 수집 도구(tools/collector/features.js)와 같은 MediaPipe 모델과 같은 계산으로 특징값을 만든다.
결과 파일은 training.client_log 가 그대로 읽는다 (build_dataset --client-logs, 재생 스크립트 등).

  pip install mediapipe opencv-python-headless
  # face_landmarker.task: 수집 도구가 쓰는 모델 파일 (features.js의 MODEL 주소)
  python -m training.video_to_jsonl --model face_landmarker.task --rldd <Fold 폴더> --out <출력 폴더>

RLDD 폴더 구조: <Fold>/<참가자 01..>/{0,5,10}.{mov,MOV,mp4}  (0=또렷함, 5=약간 졸림, 10=졸림)
참가자마다 두 파일을 만든다.
  RLDD{번호}_alert.jsonl  : 앞 5초 = 화면 캘리브레이션, 나머지 = FOCUSED
  RLDD{번호}_drowsy.jsonl : 또렷함 영상 앞 5초를 캘리브레이션으로 붙이고, 영상 전체 = DROWSY
약간 졸림(5)은 라벨이 애매해서 쓰지 않는다.
※ 외부 데이터는 비상업·연구용. 영상과 결과 파일을 GitHub·팀 드라이브에 올리지 않는다.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

FPS = 5                      # 수집 도구와 같은 0.2초 간격
MAX_WIDTH = 640              # 웹캠 해상도 근처로 줄여서 처리 (속도, 수집 도구와 비슷한 조건)
CALIBRATION_MS = 5000
BASE_TS = 1767193200000      # 2026-01-01 00:00 KST. 참가자끼리 시간이 겹치지 않게 번호마다 띄운다
PARTICIPANT_GAP_MS = 10 ** 8
VIDEO_EXT = (".mov", ".mp4", ".avi", ".mkv")

EMPTY = {"facePresent": False, "headYaw": None, "headPitch": None, "headRoll": None,
         "leftEyeOpenness": None, "rightEyeOpenness": None, "irisOffsetX": None,
         "irisOffsetY": None, "mouthOpenness": None, "faceSize": None}


def _clamp(v, lo, hi):
    return min(hi, max(lo, v))


def head_pose(m) -> dict:
    """features.js headPose 와 같음. m: 4x4 numpy (행 우선) = JS column-major 배열의 전치."""
    def norm(x, y, z):
        n = math.hypot(x, y, z)
        return x / n, y / n, z / n
    up = norm(m[0][1], m[1][1], m[2][1])       # JS m[4], m[5], m[6]
    fwd = norm(m[0][2], m[1][2], m[2][2])      # JS m[8], m[9], m[10]
    deg = math.degrees
    return {"headYaw": round(deg(math.atan2(-fwd[0], fwd[2])), 1),
            "headPitch": round(deg(math.asin(_clamp(fwd[1], -1, 1))), 1),
            "headRoll": round(deg(math.atan2(-up[0], up[1])), 1)}


def iris_offset(lm, w, h) -> dict:
    """features.js irisOffset 와 같음."""
    def eye(iris, a, b):
        def p(i):
            return lm[i].x * w, lm[i].y * h
        (ix, iy), (ax, ay), (bx, by) = p(iris), p(a), p(b)
        half = math.hypot(bx - ax, by - ay) / 2
        ux, uy = (bx - ax) / (2 * half), (by - ay) / (2 * half)
        dx, dy = ix - (ax + bx) / 2, iy - (ay + by) / 2
        return -(dx * ux + dy * uy) / half, (dx * uy - dy * ux) / half
    r, l = eye(468, 33, 133), eye(473, 362, 263)
    return {"irisOffsetX": round(_clamp((r[0] + l[0]) / 2, -1, 1), 3),
            "irisOffsetY": round(_clamp((r[1] + l[1]) / 2, -1, 1), 3)}


def to_features(result, w, h) -> dict:
    """features.js toFeatures 와 같음."""
    if not result.face_landmarks or not result.facial_transformation_matrixes or not result.face_blendshapes:
        return dict(EMPTY)
    lm = result.face_landmarks[0]
    s = {c.category_name: c.score for c in result.face_blendshapes[0]}
    xs, ys = [p.x for p in lm], [p.y for p in lm]
    area = (max(xs) - min(xs)) * (max(ys) - min(ys))
    return {"facePresent": True, **head_pose(result.facial_transformation_matrixes[0]),
            "leftEyeOpenness": round(1 - s["eyeBlinkLeft"], 3),
            "rightEyeOpenness": round(1 - s["eyeBlinkRight"], 3),
            **iris_offset(lm, w, h),
            "mouthOpenness": round(s["jawOpen"], 3),
            "faceSize": round(_clamp(area, 0, 1), 3)}


def video_features(path: Path, model: Path) -> list[tuple[int, dict]]:
    """(영상 시작부터 ms, 특징값) 목록. 0.2초마다 한 프레임."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없음: {path}")
    out, next_ms, step = [], 0.0, 1000 / FPS
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok = cap.grab()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC)
            if t + 1e-6 < next_ms:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w > MAX_WIDTH:
                frame = cv2.resize(frame, (MAX_WIDTH, round(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ms = int(round(next_ms))
            out.append((ms, to_features(landmarker.detect_for_video(image, ms), w, h)))
            next_ms += step
    cap.release()
    return out


def _rows(meta: dict, frames: list[tuple[int, dict]], segments: list[tuple[int, int, str]]):
    """frames, segments 는 절대 시각(ms). 세션 정보는 맨 앞에 둔다."""
    start = min([ts for ts, _ in frames] + [a for a, _, _ in segments])
    rows = [{"type": "collect.session", "ts": start, **meta}]
    for a, b, label in segments:
        rows.append({"type": "collect.marker", "kind": "segment_start", "label": label, "value": None, "ts": a})
        rows.append({"type": "collect.marker", "kind": "segment_end", "label": label, "value": None, "ts": b})
    rows += [{"type": "features", "ts": ts, "features": f} for ts, f in frames]
    return sorted(rows, key=lambda r: (r["ts"], r["type"] != "collect.session"))


def _write(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".part")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    tmp.replace(path)


def _find(folder: Path, stem: str) -> Path | None:
    for p in sorted(folder.iterdir()):
        if p.stem == stem and p.suffix.lower() in VIDEO_EXT:
            return p
    return None


class _Budget(Exception):
    """--max-videos 만큼 새로 처리했으면 멈춘다 (한 번에 오래 못 돌리는 환경용)."""


_new_videos = {"left": None}


def _cached_features(path: Path, model: Path, cache: Path) -> list[tuple[int, dict]]:
    """영상 하나씩 중간 저장해서, 도중에 멈춰도 다시 돌리면 이어서 한다."""
    if cache.exists():
        return [tuple(x) for x in json.loads(cache.read_text(encoding="utf-8"))]
    if _new_videos["left"] is not None:
        if _new_videos["left"] <= 0:
            raise _Budget
        _new_videos["left"] -= 1
    result = video_features(path, model)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".part")
    tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache)
    return result


def convert_rldd_participant(folder: Path, model: Path, out_dir: Path, fold: str) -> list[Path]:
    number = folder.name
    alert_path, drowsy_path = _find(folder, "0"), _find(folder, "10")
    if alert_path is None or drowsy_path is None:
        print(f"[건너뜀] {folder}: 0 또는 10 영상 없음", flush=True)
        return []
    pid = f"RLDD{number}"
    base = BASE_TS + int(number) * PARTICIPANT_GAP_MS
    meta = {"participant": pid, "mode": "외부-RLDD", "fold": fold, "glasses": "", "light": "",
            "webcam": "", "place": "", "writing": "", "memo": ""}
    done = []

    cache = out_dir / "_cache"
    alert = _cached_features(alert_path, model, cache / f"{pid}_alert.json")
    end = alert[-1][0] if alert else 0
    rows = _rows({**meta, "state": "alert", "source": f"{fold}/{number}/{alert_path.name}"},
                 [(base + ms, f) for ms, f in alert],
                 [(base, base + CALIBRATION_MS, "CALIBRATION_SCREEN"), (base + CALIBRATION_MS, base + end, "FOCUSED")])
    path = out_dir / f"{pid}_alert.jsonl"
    _write(path, rows)
    done.append(path)

    # 졸림 영상: 또렷함 영상의 앞 5초를 캘리브레이션으로 앞에 붙인다 (졸린 상태로 기준값을 잡지 않도록)
    calibration = [(ms, f) for ms, f in alert if ms < CALIBRATION_MS]
    drowsy = _cached_features(drowsy_path, model, cache / f"{pid}_drowsy.json")
    d0 = base + PARTICIPANT_GAP_MS // 2
    cal_start = d0 - CALIBRATION_MS - 1000
    rows = _rows({**meta, "state": "drowsy", "source": f"{fold}/{number}/{drowsy_path.name}"},
                 [(cal_start + ms, f) for ms, f in calibration] + [(d0 + ms, f) for ms, f in drowsy],
                 [(cal_start, cal_start + CALIBRATION_MS, "CALIBRATION_SCREEN"),
                  (d0, d0 + (drowsy[-1][0] if drowsy else 0), "DROWSY")])
    path = out_dir / f"{pid}_drowsy.jsonl"
    _write(path, rows)
    done.append(path)
    return done


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--rldd", required=True, type=Path, nargs="+", help="Fold 폴더 (안에 참가자 폴더)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--only", nargs="*", help="참가자 번호만 (예: 01 02)")
    p.add_argument("--max-videos", type=int, help="이번 실행에서 새로 처리할 영상 수 (나머지는 다음 실행에서 이어서)")
    args = p.parse_args(argv)
    _new_videos["left"] = args.max_videos
    args.out.mkdir(parents=True, exist_ok=True)
    for fold in args.rldd:
        parts = sorted(d for d in fold.rglob("*") if d.is_dir() and d.name.isdigit())
        for d in parts:
            if args.only and d.name not in args.only:
                continue
            if (args.out / f"RLDD{d.name}_drowsy.jsonl").exists():
                print(f"[완료됨] {d.name}", flush=True)
                continue
            t0 = time.time()
            try:
                paths = convert_rldd_participant(d, args.model, args.out, fold.name)
            except _Budget:
                print("[멈춤] 이번 실행 분량 끝. 다시 실행하면 이어서 합니다.", flush=True)
                return 0
            for path in paths:
                print(f"[저장] {path.name}", flush=True)
            print(f"[{d.name}] {time.time() - t0:.0f}초", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
