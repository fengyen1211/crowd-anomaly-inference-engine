"""
scripts/simulate_alert_controller.py
=====================================
離線模擬「時間控制層」：用已經跑完的 sweep 結果，試不同的正式警報規則，
看標準答案時段的召回、誤報段數和延遲怎麼變。不重跑模型。

為什麼要試
----------
Instruct2Alert（arXiv 2612.12805，WACV 2027）的結論：只把逐幀判斷做得更好
（他們是改 prompt），時段召回 0.745 -> 0.940，但誤報段數 125.7 -> 221.3；
加上一層時間控制（啟動門檻 + 固定的解除容忍時間，把逐幀判斷組成警報區間），
誤報段數降到 66.3、召回仍有 0.934，代價是延遲變長。我們目前的時間處理只有
services/alert_throttle.py 的合併（20 秒內不重複通知），沒有「要持續才發」。

規則（每支影片視為一支攝影機）
------------------------------
只看系統有通報的事件（alert_level 不是 info）。時間 t = frame_idx / 30。
- 啟動：最近 W 秒內（含這一筆）有通報的事件達到 k 筆，就發正式警報，開始
  一段「警報區間」。--confirmed-activates 時，VLM 已確認（vlm_confirmed）的
  事件自己就能啟動，不用湊滿 k 筆（把 verifier 的 support 當成額外證據）
- 延續：區間內的新事件併入，不另外通知
- 解除：超過 C 秒沒有新事件，區間結束；之後要重新湊滿 k 筆才會再啟動
還沒啟動前的事件只有初步警報（畫面上顯示「待確認」），不算正式通知。
k=1、C=20 大致等於現在的合併規則（現在是距離上次「發出」20 秒，這裡是距離
上一筆事件 C 秒，所以長時段會併得比較多）。

指標（參考 Instruct2Alert 的時段召回／誤報段數／延遲）
-------------------------------------------------------
- 時段召回：標準答案時段裡，至少有一筆事件發生時警報區間是啟動中的段數。事件
  有起訖（start/end_frame_idx，第三批與 v4）時看事件區間跟時段有沒有重疊，沒有
  就看代表幀。分母只算「有事件的影片」的時段：影像端整支沒偵測到的不算在內
- 誤報段：警報區間裡沒有任何一筆事件落在標準答案時段內
- 延遲：被召回的時段中，正式警報（或併入的區間）比時段內第一筆有通報的事件
  晚了幾秒；這是控制層額外造成的延遲，不含影像端本身的延遲
- 正式通知數：啟動的警報區間數（每段只通知一次）

使用方式（在 project/ 目錄下執行）：
    python scripts/simulate_alert_controller.py data/ucf_noncluster_events.json \
        data/labels_ucf_gt.json reports/sweep_975706 --arm qwen3vl_4b
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_against_labels import _video_of  # noqa: E402

_FPS = 30.0
_NOTE_TRUTH_RE = re.compile(r"標準答案 (.+?)（")
_CAPTION_SEGMENT_RE = re.compile(r"異常區間 frame (\d+)-(\d+)")
_GRID_K = (1, 2, 3)
_GRID_W = (10, 30, 60)
_GRID_C = (10, 20, 60)

Segments = List[Tuple[float, float]]


def _truth(labels_path: Path) -> Dict[str, Segments]:
    """每支影片的標準答案時段（從 build_ucf_labels.py 寫的 note 還原）；正常影片為空。"""
    truth: Dict[str, Segments] = {}
    for label in json.loads(labels_path.read_text(encoding="utf-8"))["labels"]:
        video = _video_of(label["record_id"])
        m = _NOTE_TRUTH_RE.search(label.get("note", ""))
        segs = [(float(a), float(b)) for a, b in re.findall(r"([\d.]+)–([\d.]+)s", m.group(1))] if m else []
        truth.setdefault(video, segs)
    return truth


def _load_events(events_path: Path, sweep_dir: Path, arm: str, truth: Dict[str, Segments]):
    records = {r["record_id"]: r for r in json.loads(events_path.read_text(encoding="utf-8"))["records"]}
    results = json.loads((sweep_dir / f"{arm}.json").read_text(encoding="utf-8"))["results"]
    by_video: Dict[str, List[dict]] = {}
    for r in results:
        if r["status"] != "ok" or r["output"]["alert_level"] == "info":
            continue
        video = _video_of(r["record_id"])
        rec = records[r["record_id"]]
        t = rec["frame_idx"] / _FPS
        # 有事件起訖（第三批、v4）就看區間重疊，否則看代表幀（1128 報告：第三批 11 筆
        # 代表幀在時段外、區間卻跟時段重疊）
        m = _CAPTION_SEGMENT_RE.search(rec.get("caption", ""))
        if rec.get("start_frame_idx") is not None and rec.get("end_frame_idx") is not None:
            a0, b0 = rec["start_frame_idx"] / _FPS, rec["end_frame_idx"] / _FPS
        elif m:  # 第三批事件 JSON 沒留 start/end_frame_idx，從 caption 讀
            a0, b0 = int(m.group(1)) / _FPS, int(m.group(2)) / _FPS
        else:
            a0 = b0 = t
        seg = next((i for i, (a, b) in enumerate(truth.get(video, [])) if a <= b0 and a0 <= b), None)
        by_video.setdefault(video, []).append(
            {"t": t, "seg": seg, "confirmed": bool(r["output"].get("vlm_confirmed"))}
        )
    for evs in by_video.values():
        evs.sort(key=lambda e: e["t"])
    return by_video


def simulate(by_video, truth, k: int, window: float, clear: float, confirmed_activates: bool):
    episodes = []  # 每段：{"video", "start", "in_gt"}
    covered = {}  # (video, seg) -> 正式警報涵蓋的最早時間
    first_seen = {}  # (video, seg) -> 時段內第一筆有通報的事件時間
    for video, evs in by_video.items():
        active = None  # 目前的警報區間
        last_t = None
        for i, e in enumerate(evs):
            if e["seg"] is not None:
                first_seen.setdefault((video, e["seg"]), e["t"])
            if active and e["t"] - last_t > clear:
                active = None
            if not active:
                recent = sum(1 for x in evs[: i + 1] if e["t"] - x["t"] <= window)
                if recent >= k or (confirmed_activates and e["confirmed"]):
                    active = {"video": video, "start": e["t"], "in_gt": False}
                    episodes.append(active)
            if active:
                if e["seg"] is not None:
                    active["in_gt"] = True
                    covered.setdefault((video, e["seg"]), e["t"])
            last_t = e["t"]
    n_segments = sum(len(s) for s in truth.values())
    delays = [covered[s] - first_seen[s] for s in covered]
    return {
        "recall": len(covered),
        "n_segments": n_segments,
        "episodes": len(episodes),
        "false_episodes": sum(not ep["in_gt"] for ep in episodes),
        "delay_median": statistics.median(delays) if delays else None,
        "delay_max": max(delays) if delays else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="離線模擬時間控制層（啟動門檻 + 解除容忍時間）")
    parser.add_argument("events", type=Path, help="事件 JSON（取 frame_idx）")
    parser.add_argument("labels", type=Path, help="build_ucf_labels.py 產生的標準答案標註")
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--arm", default="qwen3vl_4b")
    args = parser.parse_args()

    truth = _truth(args.labels)
    by_video = _load_events(args.events, args.sweep_dir, args.arm, truth)
    n_alerted = sum(len(v) for v in by_video.values())
    print(f"{args.sweep_dir.name}/{args.arm}：有通報的事件 {n_alerted} 筆，{len(by_video)} 支影片，"
          f"標準答案時段 {sum(len(s) for s in truth.values())} 段（{len(truth)} 支影片有標註）")
    print(f"{'規則':<26}{'時段召回':>10}{'通知段數':>10}{'誤報段':>8}{'延遲中位':>10}{'延遲最大':>10}")
    rows = [("不控制（每筆都通知）", 1, 0, 0, False)]
    rows += [(f"k={k} W={w}s C={c}s", k, w, c, False) for k in _GRID_K for w in (_GRID_W if k > 1 else (0,)) for c in _GRID_C]
    rows += [(f"k={k} W={w}s C={c}s +確認", k, w, c, True) for k in (2, 3) for w in (30, 60) for c in (20, 60)]
    for name, k, w, c, conf in rows:
        s = simulate(by_video, truth, k, w, c, conf)
        fmt = lambda x: "-" if x is None else f"{x:.1f}s"
        print(f"{name:<26}{s['recall']:>6}/{s['n_segments']:<3}{s['episodes']:>10}{s['false_episodes']:>8}"
              f"{fmt(s['delay_median']):>10}{fmt(s['delay_max']):>10}")


if __name__ == "__main__":
    main()
