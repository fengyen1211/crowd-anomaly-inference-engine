"""
services/schemas.py
======================
定義 OrchestratorService 對外輸出的最終結果格式。

這是整個推論端 pipeline（JSON -> VLM -> Embedding -> Retriever ->
Knowledge -> LLM）的最終輸出，是給呼叫端（Web / API）看的精簡結果，
不是內部各模組的完整資料結構——那些細節分別在 vlm.schemas.VLMObservation、
rag.schemas.RetrievedContext、llm.schemas.AnalysisResult、
utils.schemas.Alert 裡，這裡只保留最外部呼叫端在意的欄位。
"""

from typing import List, Optional

from pydantic import BaseModel

from utils.schemas import AlertSeverity


class PipelineOutput(BaseModel):
    """OrchestratorService.process_event() 的最終回傳結果。"""

    summary: str
    event_type: str
    possible_causes: List[str]
    recommendation: List[str]
    alert_level: AlertSeverity
    # 初步警報等級：影像端偵測到就發，只看事件類型（見
    # AlertComposerService.compose_preliminary()）。跟 alert_level 不同代表
    # 驗證判 contradict、初步警報被撤回
    preliminary_alert_level: Optional[AlertSeverity] = None
    # 驗證結論（support／uncertain／contradict），略過的事件沒有
    verification_verdict: Optional[str] = None
    # 沒進入判斷流程的原因（例如畫面是插圖，見 services/frame_filter.py）；
    # 有值時 alert_level 固定 info，summary 就是這個原因
    skipped_reason: Optional[str] = None
    # 併入同一支攝影機較早發出的警報時，那則警報的 record_id（不另外通知），
    # 見 services/alert_throttle.py
    merged_into: Optional[str] = None
    # 驗證判 support 且沒被撤回（見 utils.schemas.Alert.vlm_confirmed）
    vlm_confirmed: bool = False
