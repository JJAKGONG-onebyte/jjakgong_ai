"""특징값 로그 → 학습용 CSV (30초 구간, 5초 간격).

  python -m training.build_dataset --logs data/raw --client-logs data/client --out data/dataset.csv

--logs        : AI 서버가 남긴 로그 (session-*-user-*.jsonl)
--client-logs : 수집 도구가 브라우저에서 저장한 파일 (토큰 없이 수집한 사람). 하위 폴더까지 *.jsonl 전부.
같은 수집이 양쪽에 다 있으면(서버를 켜고 수집한 경우) 시간이 겹치는 브라우저 파일은 건너뛴다.
"""
import argparse
import csv
import logging
from bisect import bisect_left, bisect_right
from datetime import timedelta
from pathlib import Path

from app.detection.thresholds import BUFFER_SECONDS
from training.features import WINDOW_SECONDS, context, window_features
from training.labels import intervals, window_label
from training.client_log import is_client_log, load_client_log
from training.logs import SessionLog, find_logs, load_log

log = logging.getLogger(__name__)
STRIDE_SECONDS = 5
META = ["participant", "session_id", "window_end", "label", "label_source", "weak"]


def session_rows(session: SessionLog, stride: float = STRIDE_SECONDS) -> list[dict]:
    if not session.frames or not session.calibrations:
        log.warning("기준값이나 프레임이 없어 건너뜀: %s", session.path.name)
        return []
    found = intervals(session)
    times = [fr.at for fr in session.frames]
    rows = []
    end = times[0] + timedelta(seconds=WINDOW_SECONDS)
    while end <= times[-1]:
        calibration = session.calibration_at(end)
        if calibration is not None:
            lo = bisect_left(times, end - timedelta(seconds=BUFFER_SECONDS))
            hi = bisect_right(times, end)
            frames = session.frames[lo:hi]
            in_window = [t for t in times[bisect_left(times, end - timedelta(seconds=WINDOW_SECONDS)):hi]]
            feats = window_features(context(frames, end, calibration))
            label = window_label(found, in_window)
            rows.append({
                "participant": session.participant,
                "session_id": session.session_id,
                "window_end": end.isoformat(timespec="seconds"),
                "label": label.label if label else "",
                "label_source": label.source if label else "",
                "weak": int(label.weak) if label else 0,
                **feats,
            })
        end += timedelta(seconds=stride)
    return rows


def _span(session: SessionLog):
    return (session.frames[0].at, session.frames[-1].at) if session.frames else None


def _overlap_ratio(a, b) -> float:
    start, end = max(a[0], b[0]), min(a[1], b[1])
    shorter = min((a[1] - a[0]).total_seconds(), (b[1] - b[0]).total_seconds())
    return max(0.0, (end - start).total_seconds()) / shorter if shorter > 0 else 0.0


def load_sessions(log_dir: str | Path | None, client_dir: str | Path | None = None) -> list[SessionLog]:
    sessions = [load_log(p) for p in find_logs(log_dir)] if log_dir and Path(log_dir).exists() else []
    server_spans = [s for s in map(_span, sessions) if s]
    if client_dir and Path(client_dir).exists():
        for path in sorted(Path(client_dir).rglob("*.jsonl")):
            if not is_client_log(path):
                continue
            session = load_client_log(path)
            span = _span(session)
            if span and any(_overlap_ratio(span, s) > 0.5 for s in server_spans):
                log.info("서버 로그와 같은 수집이라 건너뜀: %s", path.name)
                continue
            sessions.append(session)
    return sessions


def build(log_dir: str | Path | None, out: str | Path, client_dir: str | Path | None = None) -> int:
    rows = []
    for session in load_sessions(log_dir, client_dir):
        rows.extend(session_rows(session))
    feature_names = sorted({k for r in rows for k in r} - set(META))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=META + feature_names, restval="")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--logs", default="data/raw")
    p.add_argument("--client-logs", default="data/client")
    p.add_argument("--out", default="data/dataset.csv")
    args = p.parse_args()
    n = build(args.logs, args.out, args.client_logs)
    print(f"{n}개 구간 → {args.out}")


if __name__ == "__main__":
    main()
