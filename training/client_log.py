"""수집 도구가 브라우저에서 저장한 파일(JSONL) → SessionLog.

AI 서버 없이(토큰 없이) 수집한 사람은 이 파일만 남는다. 서버 로그와 형식이 달라서 여기서 맞춘다.
  {"type": "collect.session", "ts": ms, "participant": "P01", "mode": "연출", "glasses": ..., ...}
  {"type": "features", "ts": ms, "features": {...}}
  {"type": "collect.marker", "kind": "segment_start", "label": ..., "value": ..., "ts": ms}
기준값은 서버가 저장하지 않았으니 캘리브레이션 구간(CALIBRATION_SCREEN/MATERIAL) 프레임으로
서버와 같은 방식(compute_view)으로 다시 계산한다.
토큰 없이 수집하면 브라우저가 "자세 흔들림(UNSTABLE)" 실패를 알려 주지 못해 다시 측정하지 않은 채 수집이 이어진다.
그런 파일도 버리지 않도록, 흔들림으로 실패하면 중앙값으로 기준값을 만든다 (평균보다 흔들림에 덜 민감).
"""
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from statistics import median

from app.detection.base import Frame
from app.detection.calibration import VIEW_FIELDS, Calibration, CalibrationFailed, View, compute_view
from app.timeutil import KST
from training.logs import SessionLog

log = logging.getLogger(__name__)
CALIBRATION_PHASES = {"CALIBRATION_SCREEN": "SCREEN", "CALIBRATION_MATERIAL": "MATERIAL"}
ABORT = "ABORT"


def _robust_view(samples: list[dict]) -> View:
    """서버 기준(compute_view)으로 계산하고, 자세 흔들림으로만 실패했으면 중앙값으로 만든다."""
    try:
        return compute_view(samples)
    except CalibrationFailed as e:
        if e.reason != "UNSTABLE":
            raise
        usable = [s for s in samples
                  if s.get("facePresent") and all(s.get(k) is not None for k in VIEW_FIELDS)]
        return View(**{k: round(median(s[k] for s in usable), 4) for k in VIEW_FIELDS})


def _time(ms: int | float) -> datetime:
    return datetime.fromtimestamp(ms / 1000, KST).replace(tzinfo=None)


def _participant_number(participant: str) -> int:
    digits = re.sub(r"\D", "", participant or "")
    return int(digits) if digits else 0


def is_client_log(path: Path) -> bool:
    """첫 줄이 수집 도구 형식(type 키)인지."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                return "type" in json.loads(line)
    return False


def load_client_log(path: Path) -> SessionLog:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r.get("ts", 0))
    if not rows:
        raise ValueError(f"빈 파일입니다: {path.name}")

    meta = next((r for r in rows if r.get("type") == "collect.session"), {})
    participant = meta.get("participant") or path.stem.split("_")[0]
    session = SessionLog(path, session_id=int(rows[0]["ts"] // 1000),
                         user_id=_participant_number(participant),
                         participant_key=participant,
                         meta={k: v for k, v in meta.items() if k not in ("type", "ts")})

    open_calibration: dict[str, int] = {}     # 단계 → 시작 프레임 위치
    screen = material = None
    for row in rows:
        kind, at = row.get("type"), _time(row["ts"])
        if kind == "features":
            session.frames.append(Frame(at, row["features"]))
        elif kind == "collect.marker":
            name, label, value = row.get("kind"), row.get("label"), row.get("value")
            session.markers.append({"kind": "marker", "name": name, "at": at.isoformat(timespec="milliseconds"),
                                    "label": label, "value": value})
            phase = CALIBRATION_PHASES.get(label)
            if phase and name == "segment_start":
                open_calibration[phase] = len(session.frames)
            elif phase and name == "segment_end" and phase in open_calibration:
                start = open_calibration.pop(phase)
                if value == ABORT:
                    continue
                try:
                    view = _robust_view([fr.features for fr in session.frames[start:]])
                except CalibrationFailed as e:
                    log.warning("%s: %s 기준값 계산 실패(%s), 건너뜀", path.name, phase, e.reason)
                    continue
                if phase == "SCREEN":
                    screen = view
                else:
                    material = view
                if screen is not None:
                    session.calibrations.append((at, Calibration(screen, material)))
    return session
