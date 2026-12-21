"""
services/alert_throttle.py
=============================
同一支攝影機短時間內的警報合併。

影像端常在同一段異常裡連續觸發好幾筆事件（第二批 UCF 的 Explosion013 有
7 筆、Shooting043 有 6 筆落在標準答案時段外），每筆都發一則警報會讓值班
人員被重複的通知淹沒。這裡把每支攝影機的警報當成一段「警報區間」：
- 新事件距離這段區間的**上一筆事件** ALERT_MERGE_SEC 秒內、等級沒有更高，
  就併進這則警報（前端更新既有警報，不另外跳通知），並把區間延長到這筆
- 超過 ALERT_MERGE_SEC 秒沒有新事件，區間結束，下一筆另外發出
- 等級升高（warning -> critical）照發
- 區間從發出起超過 ALERT_MAX_EPISODE_SEC 秒，下一筆照發一次（提醒值班
  人員狀況還在持續；也避免熱鬧的場景讓一則警報永遠延續下去）

依據
----
1117 第一版只看「距離上次發出」20 秒（sweep_792767 離線模擬：96 -> 51 則）。
1221 參考 Instruct2Alert（arXiv 2612.12805）的「解除容忍時間」改成從上一筆
事件算，scripts/simulate_alert_controller.py 用四批 sweep 模擬 60 秒：通知
b1 98 -> 12、b2 96 -> 24、b3 43 -> 26、v4 302 -> 122，標準答案時段的召回
完全不變（b2 25/26、v4 107/184）；誤報段 b2 53 -> 0、v4 167 -> 35。同一篇
的另一半「要連續出現 k 筆才發」在我們的資料上不適用：每支影片通常只有
1～3 筆事件，k=2 時第三批召回 25/26 -> 6/26。

被合併的事件照樣跑完 VLM 驗證與完整分析，結果寫進 Alert.merged_into 指向
的那則警報，資訊不會遺失；這裡只決定要不要另外通知。

時間用影像端的 frame_idx / VIDEO_FPS（不是處理當下的時鐘時間）：批次跑
歷史影片時事件是連續送進來的，時鐘時間跟影片裡的時間對不上。

攝影機以 group_id 區分。第二批 UCF 的 group_id 是 ucf2_<影片>_during，一支
影片一個；之後影像端若提供攝影機 ID，改 _camera_key() 即可。
"""

import threading
from dataclasses import dataclass
from typing import Dict, Optional

from utils.logger import get_logger
from utils.schemas import AlertSeverity, RawEventRecord

logger = get_logger(__name__)

_RANK = {AlertSeverity.INFO: 0, AlertSeverity.WARNING: 1, AlertSeverity.CRITICAL: 2}


@dataclass
class _OpenAlert:
    record_id: str
    start_sec: float  # 這則警報發出時的影片時間
    last_sec: float  # 區間內最後一筆事件的影片時間
    severity: AlertSeverity


def _camera_key(record: RawEventRecord) -> str:
    return record.group_id


class AlertThrottle:
    """記住每支攝影機上次發出的警報，決定新事件要另發還是合併。"""

    def __init__(self, window_sec: float, fps: float, max_episode_sec: float = 0.0) -> None:
        self._window_sec = window_sec
        self._fps = fps
        self._max_episode_sec = max_episode_sec  # 0 表示不限
        self._open: Dict[str, _OpenAlert] = {}
        # FastAPI 背景任務可能同時處理多筆事件
        self._lock = threading.Lock()

    def decide(self, record: RawEventRecord, severity: AlertSeverity) -> Optional[str]:
        """
        回傳要併入的警報 record_id；None 表示另外發出（並成為這支攝影機目前的警報）。

        info（略過）不通報，也不影響之後的判斷。
        """
        if severity == AlertSeverity.INFO:
            return None
        key = _camera_key(record)
        time_sec = record.frame_idx / self._fps
        with self._lock:
            prev = self._open.get(key)
            if (
                prev is not None
                and 0 <= time_sec - prev.last_sec <= self._window_sec
                and _RANK[severity] <= _RANK[prev.severity]
                and not (self._max_episode_sec > 0 and time_sec - prev.start_sec > self._max_episode_sec)
            ):
                logger.info(
                    "AlertThrottle 合併：record_id=%s 併入 %s（距上一筆 %.1f 秒）",
                    record.record_id, prev.record_id, time_sec - prev.last_sec,
                )
                prev.last_sec = max(prev.last_sec, time_sec)
                return prev.record_id
            self._open[key] = _OpenAlert(record.record_id, time_sec, time_sec, severity)
            return None

    def release(self, record: RawEventRecord) -> None:
        """這則警報被撤回（驗證判 contradict）時呼叫：之後的事件不再併進一則已撤回的警報。"""
        key = _camera_key(record)
        with self._lock:
            prev = self._open.get(key)
            if prev is not None and prev.record_id == record.record_id:
                del self._open[key]
