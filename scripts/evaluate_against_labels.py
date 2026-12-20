"""
scripts/evaluate_against_labels.py
=====================================
拿人工標註（scripts/make_label_sheet.py 產生的頁面下載的 JSON）對照 sweep
結果，算驗證判斷與警報等級的準確率。

對照方式：
- 驗證判斷：依 --target 選標註的哪一題——box（峰值時框內的人，檢驗影像端
  定位）或 scene（整個畫面，檢驗該不該發警報，預設）。第一版標註只有一題
  occurred（問的是框內），兩種 target 都退回用它。標註「有發生」應判 support；「沒有發生」判 contradict 或
  uncertain 都算對（兩者都不會發出警報）；「看不出來」不計入。
- 通報：標註 attention 或 danger 應該通報（warning、critical 都算有通報），
  none 不該通報；應通報卻是 info 算漏報，不該通報卻發出算誤報。
- 等級：只看「應該通報、也有通報」的事件，danger 應為 critical、attention
  應為 warning；danger 只拿到 warning 算低估，attention 拿到 critical 算高估。
  舊版把 danger 直接對應 critical、低於標註就算漏報，但警報規則
  （services/alert_service.py）只有 panic 類與場景模型的爆炸／縱火／槍擊會發
  critical，標成 danger 的 fight 拿到 warning 其實有通報，卻被算成漏報。
- 通知：有通報的事件中，沒有併入同一支攝影機較早警報（merged_into，見
  services/alert_throttle.py）、實際另外通知的則數。

驗證判斷只記在 log（VisualVerifier 那一行），所以要一起給 sweep 的 .out。

信賴區間（--bootstrap N）：同一支影片的事件彼此相關（同一場景、同一段
異常），有效樣本數接近「影片數」而不是事件數（Abdulaziz & Bondarev,
arXiv 2608.11985），所以以影片為單位重抽 N 次、每次保留該影片的所有事件，
取 2.5／97.5 百分位當 95% 信賴區間。漏報率、誤報率各算一個；有兩組以上時
另外算每組減第一組的配對差（同一組重抽樣本上相減），區間不含 0 才算真的
有差。--compare 另一個 sweep 目錄時，對同名組別算「本次減對照」的配對差。
只有一支影片（video 7）時無法以影片重抽，退回以事件重抽並註明。

使用方式（在 project/ 目錄下執行）：
    python scripts/evaluate_against_labels.py data/labels_video7.json \
        reports/sweep_566003 logs/model-sweep_566003.out
    python scripts/evaluate_against_labels.py data/labels_ucf2_gt.json reports/sweep_793568 --details
    python scripts/evaluate_against_labels.py data/labels_ucf_gt.json reports/sweep_975706 \
        --bootstrap 2000 --compare reports/sweep_974459
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 順序要跟 run_model_sweep.sbatch 的 ARMS 相同：log 裡的驗證結果依執行順序配對
_ARMS = ["baseline", "vlm_7b", "llm_27b", "both_mid", "qwen3vl_4b"]
_LEVEL_RANK = {"info": 0, "warning": 1, "critical": 2}
_DANGER_TO_LEVEL = {"none": "info", "attention": "warning", "danger": "critical"}
_VERDICT_RE = re.compile(r"VisualVerifier record_id=(\S+) verdict=(\w+)")
# record_id -> 影片：去掉批次前綴後的第一段影片名（Normal_Videos_050、Arrest001…）
_VIDEO_RE = re.compile(r"^(?:ucf\d*|tinyformer\d+)_(Normal_Videos_?\d+|[A-Za-z]+\d+)")

# 每筆事件的通報結果：(影片, 是否應通報, 是否有通報)；應通報未知（看不出來）不列入
Outcome = Tuple[str, bool, bool]


def _video_of(record_id: str) -> str:
    if record_id.startswith("v4_"):  # v4_<影片>__<開始幀>（scripts/build_v4_events.py）
        return record_id[3:].rsplit("__", 1)[0]
    m = _VIDEO_RE.match(record_id)
    return m.group(1) if m else record_id.split("_")[0]


def _rates(outcomes: List[Outcome]) -> Tuple[Optional[float], Optional[float]]:
    """(漏報率, 誤報率)；分母為 0 時回傳 None。"""
    should = [alerted for _, s, alerted in outcomes if s]
    shouldnt = [alerted for _, s, alerted in outcomes if not s]
    miss = sum(not a for a in should) / len(should) if should else None
    fa = sum(shouldnt) / len(shouldnt) if shouldnt else None
    return miss, fa


def _bootstrap(outcome_sets: Dict[str, List[Outcome]], n: int, seed: int = 0):
    """以影片為單位重抽 n 次；回傳 {組別: [(漏報率, 誤報率), ...]}，各組共用同一組重抽樣本。"""
    videos = sorted({v for outs in outcome_sets.values() for v, _, _ in outs})
    by_event = len(videos) == 1  # 只有一支影片就改以事件重抽
    grouped = {}
    for arm, outs in outcome_sets.items():
        g = defaultdict(list)
        for i, o in enumerate(outs):
            g[i if by_event else o[0]].append(o)
        grouped[arm] = g
    units = sorted({u for g in grouped.values() for u in g}, key=str)
    rng = random.Random(seed)
    samples = {arm: [] for arm in outcome_sets}
    for _ in range(n):
        pick = [rng.choice(units) for _ in units]
        for arm, g in grouped.items():
            samples[arm].append(_rates([o for u in pick for o in g.get(u, [])]))
    return samples, by_event, len(units)


def _ci(values: List[Optional[float]]) -> str:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return "-"
    lo, hi = vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]
    return f"[{lo:.0%}, {hi:.0%}]"


def _diff_ci(a: List[Tuple], b: List[Tuple], k: int) -> str:
    """配對差 a-b 的 95% 區間；區間不含 0 時加 *。"""
    diffs = sorted(x[k] - y[k] for x, y in zip(a, b) if x[k] is not None and y[k] is not None)
    if not diffs:
        return "-"
    lo, hi = diffs[int(0.025 * (len(diffs) - 1))], diffs[int(0.975 * (len(diffs) - 1))]
    mark = " *" if lo > 0 or hi < 0 else ""
    return f"[{lo:+.0%}, {hi:+.0%}]{mark}"


def _evaluate(labels, sweep_dir, verdicts, target, details, print_rows=True) -> Dict[str, List[Outcome]]:
    """逐組印出結果（同舊版），回傳每組的通報結果供信賴區間使用。"""
    vi = 0
    outcome_sets: Dict[str, List[Outcome]] = {}
    for arm in _ARMS:
        path = Path(sweep_dir) / f"{arm}.json"
        if not path.exists():
            continue
        results = json.loads(path.read_text(encoding="utf-8"))["results"]
        v_ok = v_n = 0
        should = shouldnt = miss = false_alarm = 0
        both = lvl_ok = under = over = 0
        alerted = notified = 0
        notes = []
        outcomes: List[Outcome] = []
        for r in results:
            rid = r["record_id"]
            verdict = None
            if vi < len(verdicts) and verdicts[vi][0] == rid:
                verdict = verdicts[vi][1]
                vi += 1
            label = labels.get(rid)
            if r["status"] != "ok" or not label:
                continue
            short = rid.replace("tinyformer7_", "")

            occurred = label.get(f"occurred_{target}", label.get("occurred"))
            if verdict and occurred in ("yes", "no"):
                v_n += 1
                correct = (verdict == "support") == (occurred == "yes")
                v_ok += correct
                if not correct:
                    notes.append(f"{short} 判 {verdict}（實際{'有' if occurred == 'yes' else '沒有'}）")

            got = r["output"]["alert_level"]
            if got != "info":
                alerted += 1
                notified += not r["output"].get("merged_into")

            truth = _DANGER_TO_LEVEL.get(label.get("danger"))
            if truth:
                outcomes.append((_video_of(rid), truth != "info", got != "info"))
            if truth == "info":
                shouldnt += 1
                if got != "info":
                    false_alarm += 1
                    notes.append(f"{short} 誤報 {got}")
            elif truth:
                should += 1
                if got == "info":
                    miss += 1
                    notes.append(f"{short} 漏報（應為 {truth}）")
                    continue
                both += 1
                diff = _LEVEL_RANK[got] - _LEVEL_RANK[truth]
                lvl_ok += diff == 0
                under += diff < 0
                over += diff > 0
                if diff:
                    notes.append(f"{short} {'低估' if diff < 0 else '高估'} {got}（應為 {truth}）")

        outcome_sets[arm] = outcomes
        if not print_rows:
            continue
        v_text = f"{v_ok}/{v_n}" if v_n else "-"
        print(
            f"{arm:<10}{v_text:>8}{f'{miss}/{should}':>8}{f'{false_alarm}/{shouldnt}':>8}"
            f"{f'{lvl_ok}/{both}':>8}{under:>6}{over:>6}{f'{notified}/{alerted}':>10}"
        )
        if details:
            for note in notes:
                print(f"    {note}")
    return outcome_sets


def main() -> None:
    parser = argparse.ArgumentParser(description="用人工標註評估 sweep 結果")
    parser.add_argument("labels", help="人工標註 JSON")
    parser.add_argument("sweep_dir", help="reports/sweep_<jobid>")
    parser.add_argument("log", nargs="?", help="logs/model-sweep_<jobid>.out（沒有就只評估警報等級）")
    parser.add_argument("--target", choices=["box", "scene"], default="scene", help="驗證判斷對照框內或整體畫面")
    parser.add_argument("--details", action="store_true", help="逐筆列出判錯、漏報、誤報與等級不符的事件")
    parser.add_argument("--bootstrap", type=int, default=0, metavar="N", help="以影片為單位重抽 N 次算 95%% 信賴區間（建議 2000）")
    parser.add_argument("--compare", help="另一個 sweep 目錄：同名組別算本次減對照的配對差（需搭配 --bootstrap）")
    args = parser.parse_args()

    labels = {x["record_id"]: x for x in json.loads(Path(args.labels).read_text(encoding="utf-8"))["labels"]}

    # log 依組別順序執行，每組每筆事件一行驗證結果，依序配對
    verdicts = _VERDICT_RE.findall(Path(args.log).read_text(encoding="utf-8", errors="replace")) if args.log else []

    print(f"{'組別':<10}{'驗證判對':>8}{'漏報':>8}{'誤報':>8}{'等級一致':>8}{'低估':>6}{'高估':>6}{'通知':>10}")
    outcome_sets = _evaluate(labels, args.sweep_dir, verdicts, args.target, args.details)
    if not args.bootstrap:
        return

    sets = dict(outcome_sets)
    compare_arms = []
    if args.compare:
        for arm, outs in _evaluate(labels, args.compare, [], args.target, False, print_rows=False).items():
            if arm in outcome_sets:
                sets[f"對照:{arm}"] = outs
                compare_arms.append(arm)
    samples, by_event, n_units = _bootstrap(sets, args.bootstrap)
    unit = "事件（只有一支影片）" if by_event else "影片"
    print(f"\n95% 信賴區間：以{unit}重抽 {args.bootstrap} 次，共 {n_units} 個{unit[:2]}")
    print(f"{'組別':<14}{'漏報率':>10}{'區間':>16}{'誤報率':>10}{'區間':>16}")
    for arm, outs in sets.items():
        miss, fa = _rates(outs)
        fmt = lambda x: "-" if x is None else f"{x:.0%}"
        print(f"{arm:<14}{fmt(miss):>10}{_ci([s[0] for s in samples[arm]]):>16}"
              f"{fmt(fa):>10}{_ci([s[1] for s in samples[arm]]):>16}")

    pairs = []
    arms = list(outcome_sets)
    pairs += [(a, arms[0]) for a in arms[1:]]
    pairs += [(a, f"對照:{a}") for a in compare_arms]
    if pairs:
        print("\n配對差（前者減後者，* = 95% 區間不含 0）")
        print(f"{'比較':<34}{'漏報率差':>18}{'誤報率差':>18}")
        for a, b in pairs:
            print(f"{a + ' - ' + b:<34}{_diff_ci(samples[a], samples[b], 0):>18}{_diff_ci(samples[a], samples[b], 1):>18}")


if __name__ == "__main__":
    main()
