"""AI 서버가 남긴 특징값 로그(JSONL) 읽기. 수집 도구가 브라우저에서 저장한 파일은 client_log.py."""
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from app.detection.base import Frame
from app.detection.calibration import Calibration, View

_NAME = re.compile(r"session-(?P<session>\d+)-user-(?P<user>\d+)-")


@dataclass
class SessionLog:
    path: Path
    session_id: int
    user_id: int
    frames: list[Frame] = field(default_factory=list)
    calibrations: list[tuple[datetime, Calibration]] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)     # kind=label: 반응과 버튼 결과
    markers: list[dict] = field(default_factory=list)    # kind=marker: pause/end, 수집 라벨 표시
    participant_key: str | None = None                   # 수집 도구 파일은 참가자 번호(P01)
    meta: dict = field(default_factory=dict)             # 수집 도구 파일의 환경 정보(안경·조명 등)

    @property
    def participant(self) -> str:
        """평가를 사람 단위로 나눌 때 쓰는 키."""
        return self.participant_key or f"U{self.user_id}"

    def calibration_at(self, at: datetime) -> Calibration | None:
        """그 시각에 쓰이던 기준값 (세션 중 다시 측정하면 바뀜)."""
        current = None
        for when, cal in self.calibrations:
            if when <= at:
                current = cal
        return current


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def load_log(path: Path) -> SessionLog:
    match = _NAME.search(path.name)
    if not match:
        raise ValueError(f"로그 파일 이름 형식이 아닙니다: {path.name}")
    log = SessionLog(path, int(match["session"]), int(match["user"]))
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            kind = row.get("kind")
            if kind == "frame":
                log.frames.append(Frame(_time(row["at"]), row["features"]))
            elif kind == "calibration":
                material = row.get("materialView")
                log.calibrations.append((_time(row["at"]), Calibration(
                    View.from_dict(row["screenView"]), View.from_dict(material) if material else None)))
            elif kind == "label":
                log.events.append(row)
            elif kind == "marker":
                log.markers.append(row)
    log.frames.sort(key=lambda fr: fr.at)
    log.calibrations.sort(key=lambda item: item[0])
    return log


def find_logs(base_dir: str | Path) -> list[Path]:
    return sorted(Path(base_dir).rglob("session-*-user-*.jsonl"))
