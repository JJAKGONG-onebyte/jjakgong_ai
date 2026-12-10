"""특징값 로그 → 학습용 CSV (30초 구간, 5초 간격).

  python -m training.build_dataset --logs data/raw --out data/dataset.csv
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


def build(log_dir: str | Path, out: str | Path) -> int:
    rows = []
    for path in find_logs(log_dir):
        rows.extend(session_rows(load_log(path)))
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
    p.add_argument("--out", default="data/dataset.csv")
    args = p.parse_args()
    n = build(args.logs, args.out)
    print(f"{n}개 구간 → {args.out}")


if __name__ == "__main__":
    main()
