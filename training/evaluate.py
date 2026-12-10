"""학습용 CSV로 판정 성능 평가. 사람 단위로 나눈다 (한 명씩 빼고 학습 → 그 사람으로 평가).

  python -m training.evaluate --dataset data/dataset.csv --target DROWSY
  python -m training.evaluate --dataset data/dataset.csv --target DROWSY --hold 6   # NORMAL처럼 30초 지속해야 반응

결과 지표
  정밀도·재현율   : 구간 단위
  시간당 오탐     : 정답이 '아님'인 시간 1시간 동안 반응이 몇 번 시작되는지 (가장 중요)
  상황 검출률·지연 : 정답 상황(연속된 정답 구간)마다 잡았는지, 시작 후 몇 초 만에 잡았는지
"""
import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from statistics import median

from training.build_dataset import META, STRIDE_SECONDS

# 정답에서 빼는 라벨 (판정 대상별)
IGNORE = {
    "DROWSY": {"DROWSY_ACTED", "PRONE", "UNKNOWN"},
    "GAZE_OFF": {"UNKNOWN"},
    "AWAY": {"UNKNOWN", "PRONE"},
}
RULE_SCORE = {"DROWSY": "drowsy_rule_score"}


@dataclass
class Row:
    participant: str
    session_id: str
    at: datetime
    positive: bool
    weak: bool
    features: dict[str, float]


def load(path: str, target: str, use_weak: bool) -> tuple[list[Row], list[str]]:
    ignore = IGNORE.get(target, set())
    rows, names = [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        names = [c for c in reader.fieldnames if c not in META]
        for r in reader:
            label = r["label"]
            if not label or label in ignore or (r["weak"] == "1" and not use_weak):
                continue
            feats = {n: float(r[n]) if r[n] != "" else math.nan for n in names}
            rows.append(Row(r["participant"], r["session_id"], datetime.fromisoformat(r["window_end"]),
                            label == target, r["weak"] == "1", feats))
    rows.sort(key=lambda r: (r.session_id, r.at))
    return rows, names


def apply_hold(rows: list[Row], raw: list[bool], hold: int, stride: float) -> list[bool]:
    """연속 hold개 구간이 모두 양성일 때만 반응 (실서비스의 지속 시간 조건 흉내)."""
    out, streak = [], 0
    for i, (row, p) in enumerate(zip(rows, raw)):
        continuous = i > 0 and rows[i - 1].session_id == row.session_id \
            and (row.at - rows[i - 1].at).total_seconds() <= stride
        streak = (streak + 1 if continuous else 1) if p else 0
        out.append(streak >= hold)
    return out


def metrics(rows: list[Row], pred: list[bool], stride: float) -> dict:
    tp = sum(r.positive and p for r, p in zip(rows, pred))
    fp = sum((not r.positive) and p for r, p in zip(rows, pred))
    fn = sum(r.positive and not p for r, p in zip(rows, pred))
    negatives = sum(not r.positive for r in rows)

    # 시간당 오탐: 음성 구간에서 반응이 새로 시작된 횟수
    alerts, prev = 0, (None, None, False)
    for r, p in zip(rows, pred):
        prev_session, prev_at, prev_alert = prev
        continuous = prev_session == r.session_id and prev_at is not None \
            and (r.at - prev_at).total_seconds() <= stride
        if p and not r.positive and not (continuous and prev_alert):
            alerts += 1
        prev = (r.session_id, r.at, p)
    neg_hours = negatives * stride / 3600

    # 정답 상황별 검출과 지연
    episodes, latencies, current = 0, [], None
    for r, p in zip(rows, pred):
        if current and (current["session"] != r.session_id
                        or (r.at - current["last"]).total_seconds() > stride or not r.positive):
            episodes += 1
            if current["hit"] is not None:
                latencies.append((current["hit"] - current["start"]).total_seconds())
            current = None
        if r.positive:
            if current is None:
                current = {"session": r.session_id, "start": r.at, "last": r.at, "hit": None}
            current["last"] = r.at
            if p and current["hit"] is None:
                current["hit"] = r.at
    if current:
        episodes += 1
        if current["hit"] is not None:
            latencies.append((current["hit"] - current["start"]).total_seconds())

    return {
        "windows": len(rows),
        "positives": tp + fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_alerts_per_hour": alerts / neg_hours if neg_hours else None,
        "episodes": episodes,
        "episode_recall": len(latencies) / episodes if episodes else None,
        "median_latency_s": median(latencies) if latencies else None,
    }


def rule_predictions(rows: list[Row], target: str, threshold: float) -> list[bool]:
    column = RULE_SCORE.get(target)
    if column is None:
        raise SystemExit(f"{target}에는 규칙 점수 열이 없습니다.")
    return [not math.isnan(r.features.get(column, math.nan)) and r.features[column] >= threshold for r in rows]


def model_predictions(rows: list[Row], names: list[str], threshold: float) -> list[bool] | None:
    """한 사람씩 빼고 학습해서 그 사람을 예측 (leave-one-person-out)."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError:
        raise SystemExit("scikit-learn이 필요합니다: pip install -r requirements-train.txt")
    people = sorted({r.participant for r in rows})
    if len(people) < 2:
        return None
    pred = [False] * len(rows)
    by_person = defaultdict(list)
    for i, r in enumerate(rows):
        by_person[r.participant].append(i)
    for person in people:
        test = by_person[person]
        train = [i for i, r in enumerate(rows) if r.participant != person]
        y = [rows[i].positive for i in train]
        if len(set(y)) < 2:
            continue
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
        model.fit([[rows[i].features[n] for n in names] for i in train], y)
        proba = model.predict_proba([[rows[i].features[n] for n in names] for i in test])[:, 1]
        for i, pr in zip(test, proba):
            pred[i] = pr >= threshold
    return pred


def _fmt(value) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="data/dataset.csv")
    p.add_argument("--target", default="DROWSY")
    p.add_argument("--rule-threshold", type=float, default=0.8, help="규칙 점수 기준 (NORMAL 0.8)")
    p.add_argument("--model-threshold", type=float, default=0.5)
    p.add_argument("--hold", type=int, default=1, help="연속 몇 구간(5초 간격)이 양성이어야 반응할지")
    p.add_argument("--no-weak", action="store_true", help="자기평가로 붙은 약한 라벨 제외")
    p.add_argument("--rule-only", action="store_true")
    args = p.parse_args()

    rows, names = load(args.dataset, args.target, use_weak=not args.no_weak)
    if not rows:
        raise SystemExit("평가할 라벨 구간이 없습니다.")
    people = sorted({r.participant for r in rows})
    print(f"{args.target}: 구간 {len(rows)}개, 참가자 {len(people)}명, 정답 구간 {sum(r.positive for r in rows)}개")

    results = {"rule": apply_hold(rows, rule_predictions(rows, args.target, args.rule_threshold),
                                  args.hold, STRIDE_SECONDS)}
    if not args.rule_only:
        model_pred = model_predictions(rows, names, args.model_threshold)
        if model_pred is None:
            print("참가자가 2명 미만이라 모델 평가는 건너뜁니다.")
        else:
            results["model"] = apply_hold(rows, model_pred, args.hold, STRIDE_SECONDS)

    keys = ["precision", "recall", "false_alerts_per_hour", "episodes", "episode_recall", "median_latency_s"]
    print("\n" + "판정".ljust(8) + "".join(k.rjust(24) for k in keys))
    for name, pred in results.items():
        m = metrics(rows, pred, STRIDE_SECONDS)
        print(name.ljust(8) + "".join(_fmt(m[k]).rjust(24) for k in keys))


if __name__ == "__main__":
    main()
