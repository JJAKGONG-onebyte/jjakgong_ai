"""로그 속 표시들로 '언제 어떤 상태였는지' 정답 구간을 만든다.

라벨 출처 (믿을 수 있는 순서)
  scripted : 연출 수집 구간 (segment_start ~ segment_end)
  quick    : "방금 졸았어요" 같은 직접 표시 → 표시 직전 60초
  feedback : 반응 버튼. 오탐 = 그 구간은 집중, 확인 = 판정한 상태가 맞음
  report   : 졸림 자기평가(1~9). 7 이상 = 직전 10분 졸음, 3 이하 = 직전 10분 집중 → 약한 라벨(weak)
버튼 없이 풀린 반응은 모델이 스스로 낸 판정이라 정답으로 쓰지 않는다.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta

from training.logs import SessionLog

FOCUSED_SCREEN, FOCUSED_MATERIAL = "FOCUSED_SCREEN", "FOCUSED_MATERIAL"
FOCUSED = "FOCUSED"          # 버튼·자기평가처럼 화면/자료를 구분할 수 없을 때
# 한 시점에 라벨이 겹치면 앞쪽이 이긴다 (AI 서버 반응 우선순위와 같음)
PRIORITY = ("AWAY", "PRONE", "DROWSY", "DROWSY_ACTED", "GAZE_OFF", "UNKNOWN",
            FOCUSED_SCREEN, FOCUSED_MATERIAL, FOCUSED)

QUICK_LABEL_SECONDS = 60
REPORT_SECONDS = 600
REPORT_DROWSY_MIN = 7
REPORT_FOCUSED_MAX = 3


@dataclass(frozen=True)
class Interval:
    start: datetime
    end: datetime
    label: str
    source: str
    weak: bool = False

    def covers(self, at: datetime) -> bool:
        return self.start <= at <= self.end


def intervals(log: SessionLog) -> list[Interval]:
    result: list[Interval] = []
    open_segments: dict[str, datetime] = {}
    for m in sorted(log.markers, key=lambda m: m["at"]):
        at, name, label = datetime.fromisoformat(m["at"]), m["name"], m.get("label")
        if name == "segment_start" and label:
            open_segments[label] = at
        elif name == "segment_end" and label in open_segments:
            result.append(Interval(open_segments.pop(label), at, label, "scripted"))
        elif name == "quick_label" and label:
            result.append(Interval(at - timedelta(seconds=QUICK_LABEL_SECONDS), at, label, "quick"))
        elif name == "self_report" and isinstance(m.get("value"), int):
            start = at - timedelta(seconds=REPORT_SECONDS)
            if m["value"] >= REPORT_DROWSY_MIN:
                result.append(Interval(start, at, "DROWSY", "report", weak=True))
            elif m["value"] <= REPORT_FOCUSED_MAX:
                result.append(Interval(start, at, FOCUSED, "report", weak=True))

    for e in log.events:
        start, end = datetime.fromisoformat(e["startedAt"]), datetime.fromisoformat(e["endedAt"])
        if e.get("falsePositive"):
            result.append(Interval(start, end, FOCUSED, "feedback"))
        elif e.get("correctedLabel") == e.get("eventType"):
            result.append(Interval(start, end, e["eventType"], "feedback"))
    return result


def label_at(found: list[Interval], at: datetime) -> Interval | None:
    covering = [iv for iv in found if iv.covers(at)]
    if not covering:
        return None
    strong = [iv for iv in covering if not iv.weak] or covering
    return min(strong, key=lambda iv: PRIORITY.index(iv.label) if iv.label in PRIORITY else len(PRIORITY))


def window_label(found: list[Interval], times: list[datetime]) -> Interval | None:
    """구간 안 프레임의 절반 이상이 같은 라벨이면 그 라벨. 아니면 None."""
    if not times:
        return None
    counts: dict[tuple[str, str, bool], int] = {}
    picked: dict[tuple[str, str, bool], Interval] = {}
    for at in times:
        iv = label_at(found, at)
        if iv is None:
            continue
        key = (iv.label, iv.source, iv.weak)
        counts[key] = counts.get(key, 0) + 1
        picked.setdefault(key, iv)
    if not counts:
        return None
    best = max(counts, key=counts.get)
    return picked[best] if counts[best] * 2 >= len(times) else None
