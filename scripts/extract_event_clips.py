"""
scripts/extract_event_clips.py
=================================
從原始影片抽出每個事件前後的連續影格，給 scripts/probe_logit_verifier.py
的 --clip 模式用（讓 VLM 一次看一小段，而不是單張靜態畫面）。

輸出 frames/clips/<record_id>_<k>.jpg，k = 0..N-1 依時間排序，中間那張是
事件的代表幀。frames/clips/ 不進版控（.gitignore），影片也不在 repo 裡，
所以要在有影片的機器上抽完、再把 frames/clips/ 傳到 Nano4。

影片依 record_id 找：
- ucf2_<名稱>_... → --ucf2-root 底下的 tinyformer_clean_<名稱>.mp4
- ucf_<名稱>_...  → --ucf-root  底下的 tinyformer_clean_<名稱>.mp4
- tinyformer7_... → --video7

frame_idx 是影片中的絕對影格編號：UCF 兩批抽樣比對 frames/ 裡的代表幀，
同一格的平均像素差約 2（JPEG 壓縮雜訊），前後一格明顯較大。

用法（project/ 下）：
    python scripts/extract_event_clips.py --events data/ucf_batch2_events.json \
        --ucf2-root ../非群聚資料_給推論端_第二批_1116
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2


def find_video(record_id: str, roots: Dict[str, Optional[Path]], video7: Optional[Path]) -> Optional[Path]:
    prefix, name = record_id.split("_")[:2]
    if prefix == "tinyformer7":
        return video7
    root = roots.get(prefix)
    if root is None:
        return None
    hits = list(root.rglob(f"tinyformer_clean_{name}.mp4"))
    return hits[0] if hits else None


def offsets_sec(n: int, span: float) -> List[float]:
    """以 0 為中心、總長 span 秒、n 張等間隔。"""
    if n == 1:
        return [0.0]
    return [-span / 2 + span * i / (n - 1) for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", nargs="+", required=True)
    ap.add_argument("--ucf2-root", type=Path)
    ap.add_argument("--ucf-root", type=Path, help="第一批的 mp4 所在目錄（zip 解開後）")
    ap.add_argument("--video7", type=Path)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--span", type=float, default=2.0, help="總長秒數，預設 2 秒（前後各 1 秒）")
    ap.add_argument("--out", type=Path, default=Path("frames/clips"))
    args = ap.parse_args()

    roots = {"ucf2": args.ucf2_root, "ucf": args.ucf_root}
    args.out.mkdir(parents=True, exist_ok=True)
    written, missing = 0, set()
    for events in args.events:
        for r in json.loads(Path(events).read_text(encoding="utf-8"))["records"]:
            video = find_video(r["record_id"], roots, args.video7)
            if video is None:
                missing.add(r["record_id"].split("_")[1])
                continue
            cap = cv2.VideoCapture(str(video))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for k, off in enumerate(offsets_sec(args.frames, args.span)):
                idx = min(max(int(round(r["frame_idx"] + off * fps)), 0), total - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"{video} 讀不到第 {idx} 格（record_id={r['record_id']}）")
                cv2.imwrite(str(args.out / f"{r['record_id']}_{k}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                written += 1
            cap.release()
    print(f"寫出 {written} 張到 {args.out}")
    if missing:
        print(f"找不到影片（沒給對應的 root？）：{sorted(missing)}")


if __name__ == "__main__":
    main()
