"""
scripts/build_v4_events.py
===========================
把影像端 v4（result_v4_3b，2026-11 底，群聚模型逐秒輸出 + 單人事件）轉成
推論端的事件 JSON 與標準答案標註，可以直接給 run_model_sweep.sbatch 和
scripts/evaluate_against_labels.py、scripts/simulate_alert_controller.py 使用。

v4 跟前幾批的差別
-----------------
- 149 支影片，來源混合：video 7、9–13（CG 模擬）、med、umn、avenue、
  ShanghaiTech、UT、UCF-Crime（含 10 支正常影片）。eval_mode 是「留一驗證」
- 沒有 engine_records，也沒有框；每支影片有 fused_events（群聚事件與單人事件
  合併後的區間，level = crowd／single／crowd+single），本腳本**一筆 fused_event
  轉成一筆推論端事件**，不再自己切段
- 畫面每 15 幀（0.5 秒）一張，放在 frames/<影片>/<BEFORE|DURING|AFTER>/，
  frames/index.csv 是索引；不需要原始影片
- 標準答案：gt_events（群聚）＋ gt_single（單人）兩種區間的聯集；兩者都沒有的
  40 支（UCF 正常影片、大部分 ShanghaiTech 測試片、med_21–24）當成「整支沒有
  異常」。逐幀 gt 欄與這些區間 99% 一致（17349 張中 145 張落在邊界上不一致）

這裡做的選擇（2026-12-21 已跟影像端確認）
-----------------------------------------
- 事件類型：區間內重疊最多的群聚類型優先（_CROWD_TYPES，群聚標註 55 段中類型
  對 51 段），沒有群聚才用單人類型：
  - source=rule（奔跑、逆行、騎車、跌倒）照細類型對應（_SINGLE_TYPES）
  - source=scene（場景模型）只用大類 group（_SCENE_GROUP_TYPES）：細類型 13 類
    在對得上的 7 段裡只對 3 段（逮捕被說成攻擊、打架被說成槍擊），大類對 5 段。
    細類型 type_zh 只寫進 caption 當候選
  - low_confidence=true（v4.5 起才有）-> 記錄的 low_confidence=True，警報固定 info
- 代表幀：有群聚成分的事件取區間內 per_second 的 p_during 最高的那一秒（影像端
  建議：偵測到的開始時間平均差約 2 秒，開始後 1 秒不一定最明顯）；只有單人
  成分的事件 p_during 跟它無關，仍取開始後 1 秒（短於 2 秒的事件取中點）
- 框：v4 沒有框，給整張畫面（VLM_VIEW=full 時本來就看整張）
- 前後脈絡畫面：sprint_spike 取代表幀前後 0.5 秒（原本 ±15 幀），panic_scatter／
  counter_flow 取事件開始前、結束後 1 秒（原本 ±30 幀）
- 標註：事件**區間**跟標準答案區間有重疊就算「時段內」（前幾批只看代表幀，
  見 1117 報告的更正），同時記下代表幀是否在時段內與 tIoU 供對照；群聚 panic
  時段 danger、其他時段 attention、時段外 none

使用方式（在 project/ 目錄下執行）：
    python scripts/build_v4_events.py --root ../result_v4_3b
    python scripts/build_v4_events.py --root ../result_v4_3b --videos 7 ucf_Arrest001

輸出：data/v4_events.json、data/labels_v4_gt.json，畫面複製到 frames/（v4_ 前綴）。
"""

import argparse
import csv
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from app.dependencies import get_visual_embedding_client  # noqa: E402
from config.settings import get_settings  # noqa: E402
from utils.schemas import RawEventRecord  # noqa: E402

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_PREFIX = "v4"
_REP_OFFSET_SEC = 1.0
_PEAK_CONTEXT_SEC = 0.5
_SEGMENT_CONTEXT_SEC = 1.0

_CROWD_TYPES = {
    "panic": "panic_scatter",
    "fight": "fight",
    "gathering": "abnormal_gathering",
    "vehicle": "scene_traffic",
    "other": "scene_uncertain",
}
_SINGLE_TYPES = {
    "fight": "fight", "fighting": "fight", "assault": "fight", "abuse": "fight",
    "running": "sprint_spike",
    "individual_counter_flow": "counter_flow",
    "shooting": "scene_violence", "arrest": "scene_violence",
    "robbery": "scene_property", "stealing": "scene_property",
    "burglary": "scene_property", "vandalism": "scene_property",
    "arson": "scene_fire_explosion", "explosion": "scene_fire_explosion",
    "road_accident": "scene_traffic",
    "riding": "scene_uncertain", "fall_down": "scene_uncertain",
}
# 場景模型（source=scene）只用大類，細類型不可靠（見檔案頂端）
_SCENE_GROUP_TYPES = {
    "violence": "scene_violence",    # 暴力衝突：打架、攻擊、虐待、逮捕
    "danger": "scene_danger",        # 危險事件：槍擊、縱火、爆炸、車禍
    "property": "scene_property",    # 財物犯罪：搶劫、偷竊、闖空門
    "vandalism": "scene_vandalism",  # 破壞
}
_PEAK_CONTEXT_TYPES = {"sprint_spike"}
_SEGMENT_CONTEXT_TYPES = {"panic_scatter", "counter_flow"}

Interval = Tuple[float, float]


def _safe(name: str) -> str:
    """影片名可能有空白或連字號（'Video Project 1'），record_id 裡換成底線以外的安全字元。"""
    return re.sub(r"[^0-9A-Za-z_]+", "-", name)


def _overlap(a: Interval, b: Interval) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _tiou(a: Interval, b: Interval) -> float:
    inter = _overlap(a, b)
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def _map_part(key: str, part: Dict[str, Any]) -> Tuple[str, str]:
    """一個組成部分 -> (推論端類型, 原始類型)。場景模型的單人事件用大類。"""
    if key == "crowd":
        return _CROWD_TYPES.get(part["type"], "scene_uncertain"), part["type"]
    if part.get("source") == "scene":
        return _SCENE_GROUP_TYPES.get(part.get("group", ""), "scene_uncertain"), part["type"]
    return _SINGLE_TYPES.get(part["type"], "scene_uncertain"), part["type"]


def _event_type(event: Dict[str, Any]) -> Tuple[str, str, bool]:
    """(推論端類型, v4 原始類型, 是否低信心)：重疊最多的群聚類型優先，否則單人類型。"""
    span = (event["start_sec"], event["end_sec"])
    for key in ("crowd", "single"):
        parts = [p for p in event.get(key) or [] if _overlap(span, (p["start_sec"], p["end_sec"])) > 0]
        if parts:
            best = max(parts, key=lambda p: _overlap(span, (p["start_sec"], p["end_sec"])))
            return (*_map_part(key, best), bool(best.get("low_confidence")))
    # 組成部分都沒重疊（邊界取整造成）：退回第一個
    for key in ("crowd", "single"):
        if event.get(key):
            first = event[key][0]
            return (*_map_part(key, first), bool(first.get("low_confidence")))
    return "scene_uncertain", "unknown", False


def _rep_time(event: Dict[str, Any], per_second: List[Dict[str, Any]]) -> Tuple[float, str]:
    """代表幀時間與選法：有群聚成分取區間內 p_during 最高的那一秒，否則開始後 1 秒。"""
    start, end = event["start_sec"], event["end_sec"]
    if event.get("crowd"):
        secs = [p for p in per_second if start - 0.5 <= p["sec"] <= end and p.get("p_during") is not None]
        if secs:
            peak = max(secs, key=lambda p: p["p_during"])
            # per_second 的 sec 視為那一秒的開始，取那一秒的中間，夾在事件區間內
            return min(max(peak["sec"] + 0.5, start), end), f"p_during 峰值 {peak['p_during']:.2f}（{peak['sec']}s）"
    return start + min(_REP_OFFSET_SEC, (end - start) / 2), "開始後 1 秒"


def _nearest(frames: List[Dict[str, Any]], t: float) -> Dict[str, Any]:
    return min(frames, key=lambda f: abs(f["time"] - t))


def _caption(video: str, event: Dict[str, Any], event_type: str, raw_type: str) -> str:
    parts = []
    for key, zh in (("crowd", "群聚模型"), ("single", "單人事件")):
        for p in event.get(key) or []:
            if p.get("source") == "scene":
                name = f"{p.get('group_zh', p.get('group'))}（細類型候選：{p.get('type_zh', p['type'])}，僅供參考）"
            else:
                name = p.get("type_zh", p["type"])
            flag = "，低信心" if p.get("low_confidence") else ""
            parts.append(f"{zh}：{name} {p['start_sec']:.1f}s-{p['end_sec']:.1f}s{flag}")
    return (
        f"【影像端 v4 群聚模型與單人事件合併結果，未經人工驗證】來源影片：{video}，"
        f"異常區間約 {event['start_sec']:.1f}s-{event['end_sec']:.1f}s（{event['level']}）。"
        f"推論端依重疊最多的部分歸為 {event_type}（影像端原始類型 {raw_type}）。"
        f"區間內的組成：{'；'.join(parts) or '無'}。影像端沒有提供人物框，代表畫面是整張畫面。"
    )


def _build_video(json_path: Path, frame_rows: List[Dict[str, str]], frames_root: Path,
                 out_frames: Path, clip: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    video = data["video"]
    fps = float(data["fps"])
    safe = _safe(video)
    frames = sorted(
        ({"file": r["file"], "frame": int(r["frame"]), "time": float(r["time_sec"])} for r in frame_rows),
        key=lambda f: f["frame"],
    )
    truth: List[Tuple[Interval, str]] = [
        ((e["start_sec"], e["end_sec"]), e["type"]) for e in data.get("gt_events") or []
    ] + [((e["start_sec"], e["end_sec"]), "single") for e in data.get("gt_single") or []]
    truth_text = "、".join(f"{a:g}–{b:g}s" for (a, b), _ in sorted(truth))

    copied: Dict[str, str] = {}

    def copy(frame: Dict[str, Any]) -> str:
        if frame["file"] not in copied:
            name = f"{_PREFIX}_{safe}_frame_{frame['frame']:05d}.jpg"
            (out_frames / name).write_bytes((frames_root / video / frame["file"]).read_bytes())
            copied[frame["file"]] = name
        return copied[frame["file"]]

    records, labels = [], []
    for event in data.get("fused_events") or []:
        start, end = event["start_sec"], event["end_sec"]
        event_type, raw_type, low_conf = _event_type(event)
        rep_t, rep_how = _rep_time(event, data.get("per_second") or [])
        rep = _nearest(frames, rep_t)
        frame_bytes = (frames_root / video / rep["file"]).read_bytes()
        width, height = Image.open(io.BytesIO(frame_bytes)).size

        before = after = None
        if event_type in _PEAK_CONTEXT_TYPES:
            before = copy(_nearest(frames, rep["time"] - _PEAK_CONTEXT_SEC))
            after = copy(_nearest(frames, rep["time"] + _PEAK_CONTEXT_SEC))
        elif event_type in _SEGMENT_CONTEXT_TYPES:
            before = copy(_nearest(frames, start - _SEGMENT_CONTEXT_SEC))
            after = copy(_nearest(frames, end + _SEGMENT_CONTEXT_SEC))

        members = sorted({
            m for s in data.get("single_events") or []
            if _overlap((start, end), (s["start_sec"], s["end_sec"])) > 0
            for m in s.get("member_ids") or []
        })
        record_id = f"{_PREFIX}_{safe}__{int(round(start * fps)):05d}"
        embedding = clip.embed_image([frame_bytes])[0]
        record = {
            "record_id": record_id,
            "group_id": f"{_PREFIX}_{safe}_during",
            "member_ids": members,
            "member_count": len(members),
            "frame_file": copy(rep),
            "frame_idx": rep["frame"],
            "start_frame_idx": int(round(start * fps)),
            "end_frame_idx": int(round(end * fps)),
            "before_frame_file": before,
            "after_frame_file": after,
            "spatial_bbox": [0.0, 0.0, float(width), float(height)],
            "bbox_kind": "full_frame",
            "predicted_event_type": event_type,
            "label_source": "v4_crowd_single_fused_unvalidated",
            "confidence": 0.0,
            "low_confidence": low_conf,
            "collective_motion": None,
            "caption": _caption(video, event, event_type, raw_type),
            "embedding": embedding,
            "embedding_model": "openai/clip-vit-base-patch32",
            "embedding_is_simulated": False,
            "embedding_dim": len(embedding),
        }
        RawEventRecord.model_validate(record)
        records.append(record)

        hits = [(iv, t) for iv, t in truth if _overlap((start, end), iv) > 0]
        rep_in = any(a <= rep["time"] <= b for (a, b), _ in truth)
        best_tiou = max((_tiou((start, end), iv) for iv, _ in truth), default=0.0)
        if hits:
            danger = "danger" if any(t == "panic" for _, t in hits) else "attention"
        else:
            danger = "none"
        note = (
            f"事件 {start:.1f}–{end:.1f}s，代表幀 frame {rep['frame']}（{rep['time']:.1f}s，{rep_how}）"
            f"{'在' if rep_in else '不在'}時段內；"
            + (f"標準答案 {truth_text}（v4 gt）內，最大 tIoU {best_tiou:.2f}" if truth
               else "這支影片沒有異常時段（正常影片）")
        )
        labels.append({
            "record_id": record_id,
            "event_type": event_type,
            "occurred_box": "unknown",
            "occurred_scene": "yes" if hits else "no",
            "danger": danger,
            "rep_in_window": rep_in,
            "tiou": round(best_tiou, 3),
            "note": note,
        })
    return records, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="影像端 v4（result_v4_3b）-> 推論端事件 JSON 與標註")
    parser.add_argument("--root", type=Path, required=True, help="result_v4_3b 資料夾（含 json/ 與 frames/）")
    parser.add_argument("--videos", nargs="+", help="只處理這幾支（v4 的影片名，例如 7 ucf_Arrest001）")
    parser.add_argument("--output", type=Path, default=_DATA_DIR / "v4_events.json")
    parser.add_argument("--labels", type=Path, default=_DATA_DIR / "labels_v4_gt.json")
    args = parser.parse_args()

    rows_by_video: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    with open(args.root / "frames" / "index.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows_by_video[row["video"]].append(row)

    out_frames = Path(get_settings().frames_dir)
    out_frames.mkdir(parents=True, exist_ok=True)
    clip = get_visual_embedding_client()

    json_files = sorted((args.root / "json").glob("*.json"))
    if args.videos:
        wanted = set(args.videos)
        json_files = [p for p in json_files if p.stem in wanted]
        missing = wanted - {p.stem for p in json_files}
        if missing:
            raise SystemExit(f"找不到影片：{sorted(missing)}")

    records: List[Dict[str, Any]] = []
    labels: List[Dict[str, Any]] = []
    for path in json_files:
        video = json.loads(path.read_text(encoding="utf-8"))["video"]
        r, lab = _build_video(path, rows_by_video[video], args.root / "frames", out_frames, clip)
        records += r
        labels += lab
        print(f"{video}：{len(r)} 筆（時段內 {sum(x['occurred_scene'] == 'yes' for x in lab)}）")

    args.output.write_text(json.dumps({"records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    args.labels.write_text(json.dumps({
        "video": "v4 (result_v4_3b)",
        "method": "auto from v4 gt_events ∪ gt_single; event interval overlapping any GT interval = occurred",
        "labels": labels,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    n_in = sum(x["occurred_scene"] == "yes" for x in labels)
    print(f"\n已寫入 {len(records)} 筆事件（時段內 {n_in}、時段外 {len(records) - n_in}；"
          f"代表幀在時段內 {sum(x['rep_in_window'] for x in labels)}）：{args.output}、{args.labels}")


if __name__ == "__main__":
    main()
