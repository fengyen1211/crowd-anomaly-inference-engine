"""
scripts/probe_logit_verifier.py
==================================
實驗：讓 VLM 直接看圖回答 yes/no 問題，用第一個 token 的機率 P(yes) 當驗證
分數，取代「VLM 寫描述 → LLM 只看文字判 support/uncertain/contradict」。

文獻依據（1128 文獻整理）：
- Parser-Free VLM Verification（arXiv 2609.07455）：讀 yes/no logit，不生成文字
- VERA（CVPR 2025）／QVAD（2026）：把判斷拆成針對事件類型的小問題
- LAVAD（CVPR 2024）／AnomalyRuler（ECCV 2024）：多張影格的分數做時間平滑

想回答的問題：
1. P(yes) 能不能分出「事件時段內／外」（AUROC），比現行 verifier 的判決好嗎
2. 快多少：每題只生成 1 個 token
3. 穩不穩：同一題重問（--repeats）分數差多少
4. 前後脈絡幀一起平均有沒有幫助

用法（project/ 下；Windows 先 set PYTHONIOENCODING=utf-8）：

    # 1. 問 VLM（可續跑，中斷後重下同一指令會跳過已完成的事件）
    python scripts/probe_logit_verifier.py probe --events data/ucf_batch2_events.json \
        --output reports/logit_probe/ucf2_qwen25vl3b.json

    # 2. 對標註彙整，--sweep 給現行 verifier 的結果一起比較
    python scripts/probe_logit_verifier.py summarize reports/logit_probe/ucf2_qwen25vl3b.json \
        --labels data/labels_ucf2_gt.json --sweep reports/sweep_793568/baseline.json

VLM 看的畫面跟 VLM_VIEW=full 相同（整張畫面、畫上紅框）。問題用英文：
Ollama 的 top_logprobs 是 token，英文的 Yes/No 各是單一 token，比較好加總。
"""

import argparse
import base64
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings  # noqa: E402
from services.frame_service import FrameLoaderService  # noqa: E402
from utils.http_retry import post_json_with_retry  # noqa: E402
from utils.schemas import RawEventRecord  # noqa: E402

_SUFFIX = " Answer Yes or No."

# --clip：同一則訊息帶多張連續影格（scripts/extract_event_clips.py 抽的，預設 5 張、間隔 0.5 秒）
_CLIP_STEP_SEC = 0.5
_CLIP_PREFIX = ("The {n} images are consecutive frames from the same surveillance camera, "
                "{step} seconds apart, in time order. The red box marks the detected area. ")

# 每個事件都問：框裡是不是人（「信任影像端、VLM 只抓框錯」的設計要的就是這題）
_PERSON_Q = "Is there at least one real person inside the red box?"

# 事件類型對應的行為問題，寫法跟 prompts/verification_prompt.py 的行為說明一致
_EVENT_QUESTIONS = {
    "fight": "Are two or more people in physical conflict in this image, "
             "such as hitting, pushing, grabbing or wrestling each other?",
    "sprint_spike": "Is anyone in this image running?",
    "panic_scatter": "Are many people in this image running away or scattering in different directions?",
    "panic_dispersal": "Are many people in this image running away or scattering in different directions?",
    "crowd_locked": "Are many people (more than five) packed closely together in this image?",
    "abnormal_gathering": "Are many people (more than five) gathered closely together in this image?",
    "counter_flow": "Is anyone in this image moving in the opposite direction to most other people?",
    "reverse_flow": "Is anyone in this image moving in the opposite direction to most other people?",
}
_SCENE_Q = ("Is there anything abnormal or dangerous in this image, such as fire, smoke, an explosion, "
            "damage, a weapon, people fighting, or a person lying on the ground?")


def questions_for(event_type: str) -> Dict[str, str]:
    event_q = _SCENE_Q if event_type.startswith("scene_") else _EVENT_QUESTIONS.get(event_type)
    qs = {"person": _PERSON_Q}
    if event_q:
        qs["event"] = event_q
    return qs


def p_yes(top_logprobs: List[dict]) -> Optional[float]:
    """第一個 token 的 top_logprobs 裡，yes 類 token 機率 ÷（yes＋no），兩者都沒出現回 None。"""
    yes = sum(math.exp(t["logprob"]) for t in top_logprobs if t["token"].strip().lower() == "yes")
    no = sum(math.exp(t["logprob"]) for t in top_logprobs if t["token"].strip().lower() == "no")
    return yes / (yes + no) if yes + no > 0 else None


class LogitAsker:
    def __init__(self, model: str, top_logprobs: int = 20) -> None:
        settings = get_settings()
        self._url = settings.ollama_base_url.rstrip("/") + "/api/chat"
        self._model = model
        self._top = top_logprobs

    def ask(self, image, question: str) -> dict:
        """image 可以是一張圖（bytes）或依時間排序的多張圖（list，--clip 模式）。"""
        images = image if isinstance(image, list) else [image]
        if len(images) > 1:
            question = _CLIP_PREFIX.format(n=len(images), step=_CLIP_STEP_SEC) + question
        payload = {
            "model": self._model,
            "stream": False,
            "logprobs": True,
            "top_logprobs": self._top,
            "messages": [{
                "role": "user",
                "content": question + _SUFFIX,
                "images": [base64.b64encode(img).decode("ascii") for img in images],
            }],
            "options": {"num_predict": 1, "temperature": 0},
        }
        if len(images) > 1:
            # video 7 是 1280×720，5 張約 6,000 token，超過 Ollama 預設的 4096 context
            payload["options"]["num_ctx"] = 8192
        start = time.time()
        resp = post_json_with_retry(self._url, payload, timeout=300, context=f"logit probe {self._model}").json()
        sec = time.time() - start
        if resp["message"].get("thinking") or not resp["message"].get("content"):
            # job 879411：qwen3-vl:4b／8b 預設標籤是 Thinking 版，第一個 token 進了 thinking、
            # content 是空的，logprobs 量到的是思考內容，分數沒有意義。改用 *-instruct 標籤
            raise RuntimeError(f"{self._model} 沒有直接回答（可能是思考模式的模型），請改用 instruct 版本")
        lp = (resp.get("logprobs") or [{}])[0]
        return {
            "p_yes": p_yes(lp.get("top_logprobs", [])),
            "token": resp["message"]["content"],
            "sec": round(sec, 3),
        }


def probe(args) -> None:
    records = json.loads(Path(args.events).read_text(encoding="utf-8"))["records"]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {
        "model": args.model, "events": args.events, "clip": args.clip, "items": {}
    }
    frames = FrameLoaderService()
    asker = LogitAsker(args.model)

    # 先問一題暖機，第一題的模型載入時間不算進延遲
    first = RawEventRecord.model_validate(records[0])
    asker.ask(frames.vlm_view_image(frames.load_full_frame(first), first.spatial_bbox, "full"), _PERSON_Q)

    for i, raw in enumerate(records, 1):
        rid = raw["record_id"]
        if rid in results["items"]:
            continue
        record = RawEventRecord.model_validate(raw)
        images = {"main": frames.vlm_view_image(frames.load_full_frame(record), record.spatial_bbox, "full")}
        if args.clip:
            # 一次看整段：images["main"] 換成多張圖的 list，summarize 不用改
            images = {"main": [
                frames.vlm_view_image(frames.load_context_frame(f"clips/{rid}_{k}.jpg", rid), record.spatial_bbox, "full")
                for k in range(args.clip)
            ]}
        elif args.context:
            for name, f in (("before", record.before_frame_file), ("after", record.after_frame_file)):
                if f:
                    images[name] = frames.vlm_view_image(
                        frames.load_context_frame(f, record.record_id), record.spatial_bbox, "full"
                    )

        answers = {}
        for qname, question in questions_for(record.predicted_event_type).items():
            answers[qname] = {
                frame_name: [asker.ask(img, question) for _ in range(args.repeats)]
                for frame_name, img in images.items()
            }
        results["items"][rid] = {"event_type": record.predicted_event_type, "answers": answers}
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

        brief = " ".join(
            f"{q}={a['main'][0]['p_yes']:.2f}" if a["main"][0]["p_yes"] is not None else f"{q}=NA"
            for q, a in answers.items()
        )
        print(f"[{i}/{len(records)}] {rid} ({record.predicted_event_type}) {brief}", flush=True)


# ---------------- summarize ----------------

def auroc(pos: List[float], neg: List[float]) -> Optional[float]:
    """Mann-Whitney U / (n_pos * n_neg)，同分算 0.5。"""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def score_of(item: dict, qname: str, use_context: bool) -> Optional[float]:
    per_frame = item["answers"].get(qname)
    if not per_frame:
        return None
    frames = per_frame.items() if use_context else [("main", per_frame["main"])]
    vals = [a[0]["p_yes"] for _, a in frames if a[0]["p_yes"] is not None]
    return statistics.mean(vals) if vals else None


def fmt(x: Optional[float]) -> str:
    return "  -  " if x is None else f"{x:.3f}"


def summarize(args) -> None:
    probe_data = json.loads(Path(args.probe).read_text(encoding="utf-8"))
    items = probe_data["items"]
    labels = {}
    for path in args.labels:
        for lab in json.loads(Path(path).read_text(encoding="utf-8"))["labels"]:
            # 第一輪照片標註（data/labels_video7.json）只有 occurred 一欄
            lab.setdefault("occurred_scene", lab.get("occurred"))
            lab.setdefault("occurred_box", lab.get("occurred"))
            labels[lab["record_id"]] = lab
    verdicts = {}
    if args.sweep:
        for r in json.loads(Path(args.sweep).read_text(encoding="utf-8"))["results"]:
            if r.get("status") == "ok":
                verdicts[r["record_id"]] = r["output"].get("verification_verdict")

    target = args.target
    print(f"probe: {args.probe}（model={probe_data['model']}，{len(items)} 筆）  標註欄位：occurred_{target}")

    # 延遲與重問穩定度
    secs, spreads = [], []
    for item in items.values():
        for per_frame in item["answers"].values():
            for answers in per_frame.values():
                secs.extend(a["sec"] for a in answers)
                ps = [a["p_yes"] for a in answers if a["p_yes"] is not None]
                if len(ps) > 1:
                    spreads.append(max(ps) - min(ps))
    if secs:
        print(f"每題耗時：平均 {statistics.mean(secs):.2f}s，中位數 {statistics.median(secs):.2f}s，最長 {max(secs):.2f}s（{len(secs)} 題）")
    if spreads:
        print(f"重問穩定度：同一題重問 P(yes) 最大差距 {max(spreads):.4f}，平均 {statistics.mean(spreads):.4f}")
    missing = sum(
        a["p_yes"] is None
        for item in items.values() for pf in item["answers"].values() for ans in pf.values() for a in ans
    )
    print(f"top_logprobs 裡找不到 Yes/No 的題數：{missing}")

    def groups():
        yield "全部", lambda et: True
        yield "fight", lambda et: et == "fight"
        yield "scene_*", lambda et: et.startswith("scene_")
        yield "群聚類", lambda et: et in _EVENT_QUESTIONS and et != "fight"

    print()
    print(f"{'分組':<8}{'n(+/-)':>9}  {'event':>7}{'event+ctx':>10}{'person':>8}{'min(p,e)':>9}{'verifier':>9}   P(yes) 平均 +/-（event）")
    for gname, pred in groups():
        rows = [(rid, it) for rid, it in items.items()
                if pred(it["event_type"]) and labels.get(rid, {}).get(f"occurred_{target}") in ("yes", "no")]
        if not rows:
            continue
        is_pos = {rid: labels[rid][f"occurred_{target}"] == "yes" for rid, _ in rows}
        n_pos = sum(is_pos.values())

        def col(fn):
            pos = [v for rid, it in rows if is_pos[rid] and (v := fn(rid, it)) is not None]
            neg = [v for rid, it in rows if not is_pos[rid] and (v := fn(rid, it)) is not None]
            return auroc(pos, neg), pos, neg

        ev, ev_pos, ev_neg = col(lambda rid, it: score_of(it, "event", False))
        evc, _, _ = col(lambda rid, it: score_of(it, "event", True))
        per, _, _ = col(lambda rid, it: score_of(it, "person", False))

        def combined(rid, it):
            p, e = score_of(it, "person", False), score_of(it, "event", False)
            return None if p is None or e is None else min(p, e)

        comb, _, _ = col(combined)
        ver_map = {"support": 1.0, "uncertain": 0.5, "contradict": 0.0}
        ver, _, _ = col(lambda rid, it: ver_map.get(verdicts.get(rid)))
        means = f"{fmt(statistics.mean(ev_pos) if ev_pos else None)} / {fmt(statistics.mean(ev_neg) if ev_neg else None)}"
        print(f"{gname:<8}{n_pos:>4}/{len(rows) - n_pos:<4}  {fmt(ev):>7}{fmt(evc):>10}{fmt(per):>8}{fmt(comb):>9}{fmt(ver):>9}   {means}")

    print("\n（AUROC：0.5 = 跟亂猜一樣；verifier = 現行 support/uncertain/contradict 判決換成 1/0.5/0）")

    # 門檻：P(event) 低於門檻就撤回，時段內被撤回幾筆、時段外被撤回幾筆
    rows = [(rid, it) for rid, it in items.items()
            if labels.get(rid, {}).get(f"occurred_{target}") in ("yes", "no") and score_of(it, "event", False) is not None]
    if rows:
        print("\n若「P(event) < 門檻就撤回」：")
        print(f"{'門檻':>6}{'時段內被撤回':>14}{'時段外被撤回':>14}")
        n_in = sum(labels[r][f"occurred_{target}"] == "yes" for r, _ in rows)
        for t in (0.05, 0.1, 0.2, 0.3, 0.5):
            r_in = sum(labels[r][f"occurred_{target}"] == "yes" and score_of(it, "event", False) < t for r, it in rows)
            r_out = sum(labels[r][f"occurred_{target}"] == "no" and score_of(it, "event", False) < t for r, it in rows)
            print(f"{t:>6}{f'{r_in}/{n_in}':>14}{f'{r_out}/{len(rows) - n_in}':>14}")

    if args.details:
        print("\n逐筆：")
        for rid, it in items.items():
            lab = labels.get(rid, {})
            print(f"  {rid:<40}{it['event_type']:<16}{lab.get(f'occurred_{target}', '?'):<5}"
                  f"event={fmt(score_of(it, 'event', False))} ctx={fmt(score_of(it, 'event', True))} "
                  f"person={fmt(score_of(it, 'person', False))} verifier={verdicts.get(rid)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe", help="問 VLM yes/no 問題，記錄 P(yes)")
    p.add_argument("--events", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="qwen2.5vl:3b")
    p.add_argument("--repeats", type=int, default=1, help="同一題重問次數（量穩定度）")
    p.add_argument("--no-context", dest="context", action="store_false", help="不問前後脈絡幀")
    p.add_argument("--clip", type=int, default=0,
                   help="改成一次看 N 張連續影格（frames/clips/，見 scripts/extract_event_clips.py）")
    p.set_defaults(func=probe)

    s = sub.add_parser("summarize", help="對標註算 AUROC、跟現行 verifier 比較")
    s.add_argument("probe")
    s.add_argument("--labels", nargs="+", required=True)
    s.add_argument("--sweep", help="sweep 的 baseline.json，比較現行 verifier 判決")
    s.add_argument("--target", choices=["scene", "box"], default="scene")
    s.add_argument("--details", action="store_true")
    s.set_defaults(func=summarize)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
