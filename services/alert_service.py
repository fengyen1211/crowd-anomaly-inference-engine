"""
services/alert_service.py
============================
對應架構設計中的 [6] Alert Composer。

負責：
- 依事件類型與驗證結論（llm/visual_verifier.py 的 verification_verdict /
  visual_confidence）套用規則，決定警報等級（info / warning / critical）
- 組成給 Web 介面顯示的警報內容（標題/簡短訊息/完整報告）

等級採「信任影像端」：影像端偵測到就發，驗證只在 contradict（描述明顯是
別的事）時把它降成 info，uncertain 照發。見 _severity() 的說明。
2026-12-06 起撤回預設關（VLM_RETRACTION，見 config/settings.py 的
vlm_retraction）：qwen3-vl 撤錯真事件的代價大於少掉的誤報，contradict
現在只是不標「VLM 已確認」。

驗證判 support 不改等級，只在警報加 vlm_confirmed（標題標「VLM 已確認」），
列表／推播用 alert_sort_key() 讓同等級裡 VLM 已確認的排前面（2026-12-03 決定，
見 utils.schemas.Alert.vlm_confirmed 的數據）。

最終警報的等級跟初步警報一樣只看驗證結論，不看推論 LLM 的 final_verdict。
sweep_565835 裡 gemma3:4b 的推論把驗證判為 contradict（描述寫「觀眾隨音樂
擺動，沒有明顯四散」）的 panic_scatter 事件判成 confirmed、升成 critical；
固定描述比較（verifiers_565780）也顯示專職驗證的 qwen3:8b 判斷比推論 LLM
可靠。所以推論 LLM 只負責摘要、可能原因與應變建議，它的判定寫進報告供
參考，不改變等級——最終警報與初步警報的等級因此一致。

★ 這個模組是「純規則邏輯」，不需要任何 LLM/VLM 呼叫 ★
警報等級不應該受 LLM 生成內容不穩定性影響，規則判斷比較可預測、
可稽核；文字內容目前用簡單的字串模板組成（不是 LLM 生成），
如果之後需要更自然的警報文字，可以另外接上
prompts/alert_prompt.py + LLM（那是「表達」而不是「決策」，
應該是可選的加強，不應該取代這裡的規則判斷）。
"""

from typing import Optional

from config.settings import get_settings
from llm.schemas import AnalysisResult
from utils.logger import get_logger
from utils.schemas import Alert, AlertSeverity, PredictedEventType, RawEventRecord
from vlm.schemas import VerificationVerdict, VLMObservation

logger = get_logger(__name__)

# 「恐慌性移動」在不同影像端格式下的命名不同：舊版規則系統輸出
# PredictedEventType.PANIC_DISPERSAL（"panic_dispersal"），較新的
# TinyFormer+SAM2 逐幀偵測格式輸出 "panic_scatter"——語意相同（人群
# 突然加速、四散），但字串不同，比對時兩者都要算。
_PANIC_EVENT_TYPES = {PredictedEventType.PANIC_DISPERSAL.value, "panic_scatter"}

# 場景異常模型（影像端第二批）推測為爆炸、縱火、槍擊的事件：直接危及人身安全，
# 跟恐慌性移動一樣發 critical。推測類別常常不準（Explosion007 被標成
# scene_arson），但這三類在第二批 11 筆中有 7 筆落在標準答案時段內，是場景
# 類型裡比例最高的。設定 SCENE_CRITICAL=false 可關掉。
# 第三批（2026-11-29）場景類別改成大類：scene_fire_explosion 對應爆炸／縱火
# （3 筆中 2 筆在標準答案時段內）；槍擊被併進 scene_violence（打架、攻擊、搶劫、
# 槍擊、虐待），範圍太廣，維持 warning。舊名稱保留給第二批資料。
_CRITICAL_SCENE_TYPES = {"scene_explosion", "scene_arson", "scene_shooting", "scene_fire_explosion"}


class AlertComposerService:
    """
    依規則將 AnalysisResult 轉換成 Alert。
    """

    def compose(
        self,
        event_record: RawEventRecord,
        analysis_result: AnalysisResult,
        vlm_observation: VLMObservation,
    ) -> Alert:
        """
        組成最終的警報內容：等級依驗證結論（見檔案頂端說明），文字來自推論 LLM。
        """
        severity = _severity_from_verification(event_record, vlm_observation)
        confirmed = _vlm_confirmed(vlm_observation)

        title = f"[{severity.value.upper()}{_CONFIRMED_TAG if confirmed else ''}] {event_record.predicted_event_type} 事件"
        short_message = analysis_result.summary
        full_report = "\n".join(
            [
                f"事件摘要：{analysis_result.summary}",
                f"視覺驗證：{vlm_observation.verification_verdict.value}"
                f"（信心分數：{vlm_observation.visual_confidence:.2f}，決定警報等級）",
                f"推論模型判定：{analysis_result.final_verdict.value}"
                f"（信心分數：{analysis_result.final_confidence:.2f}，僅供參考）",
                "可能原因：" + "、".join(analysis_result.possible_causes),
                "應變建議：" + "、".join(analysis_result.recommended_actions),
            ]
        )

        alert = Alert(
            record_id=event_record.record_id,
            severity=severity,
            title=title,
            short_message=short_message,
            full_report=full_report,
            recommended_actions=analysis_result.recommended_actions,
            frame_file=event_record.frame_file,
            vlm_confirmed=confirmed,
        )
        logger.info(
            "AlertComposerService 組成警報：record_id=%s severity=%s",
            event_record.record_id, severity.value,
        )
        return alert

    def compose_preliminary(self, event_record: RawEventRecord) -> Alert:
        """
        影像端偵測到就發的「初步警報」，不等 VLM（信任影像端，見 _severity()）。

        等級只看事件類型：panic 類 critical，其他 warning。VLM 驗證完成後由
        compose_verified() 確認或撤回。
        """
        severity = _severity(event_record.predicted_event_type, rejected=False,
                             low_confidence=event_record.low_confidence)
        alert = Alert(
            record_id=event_record.record_id,
            severity=severity,
            title=f"[{severity.value.upper()}・初步] {event_record.predicted_event_type} 事件",
            short_message=f"影像端偵測到 {event_record.predicted_event_type}，畫面確認中。",
            full_report="初步警報：影像端偵測到即發出，視覺模型確認與完整分析（原因、應變建議）產生中。",
            frame_file=event_record.frame_file,
        )
        logger.info(
            "AlertComposerService 組成初步警報：record_id=%s severity=%s",
            event_record.record_id, severity.value,
        )
        return alert

    def compose_verified(
        self, event_record: RawEventRecord, vlm_observation: VLMObservation, preliminary_alert: Alert
    ) -> Alert:
        """
        VLM 描述與驗證完成後確認或撤回初步警報，不等 RAG + LLM。

        開了 VLM_RETRACTION 且驗證判 contradict 時等級降成 info，標題標「撤回」，
        讓前端把已送出的初步警報收回；其餘情況維持初步警報的等級，補上畫面觀察。
        """
        severity = _severity_from_verification(event_record, vlm_observation)
        revoked = severity != preliminary_alert.severity
        confirmed = not revoked and _vlm_confirmed(vlm_observation)
        tag = "撤回" if revoked else "確認" + (_CONFIRMED_TAG if confirmed else "")
        verification = (
            f"視覺驗證：{vlm_observation.verification_verdict.value}"
            f"（信心分數：{vlm_observation.visual_confidence:.2f}）"
            + (f"，依據：{vlm_observation.verification_reason}" if vlm_observation.verification_reason else "")
        )
        alert = Alert(
            record_id=event_record.record_id,
            severity=severity,
            title=f"[{severity.value.upper()}・{tag}] {event_record.predicted_event_type} 事件",
            short_message=vlm_observation.visual_description,
            full_report="\n".join(
                [
                    ("初步警報已撤回：畫面描述與偵測結果明顯不符。" if revoked
                     else "初步警報維持：畫面描述沒有推翻偵測結果。完整分析（原因、應變建議）產生中。"),
                    f"畫面觀察：{vlm_observation.visual_description}",
                    verification,
                ]
            ),
            frame_file=event_record.frame_file,
            vlm_confirmed=confirmed,
        )
        logger.info(
            "AlertComposerService 驗證後警報：record_id=%s severity=%s（%s）",
            event_record.record_id, severity.value, tag,
        )
        return alert

    @staticmethod
    def mark_merged(alert: Alert, merged_into: Optional[str]) -> Alert:
        """
        標成併入同一支攝影機較早發出的警報（見 services/alert_throttle.py）：
        標題加「合併」，前端據 merged_into 更新那則警報、不另外通知。
        """
        if merged_into is None:
            return alert
        return alert.model_copy(
            update={"merged_into": merged_into, "title": alert.title.replace("]", "・合併]", 1)}
        )

    def compose_skipped(self, event_record: RawEventRecord, reason: str) -> Alert:
        """畫面沒進入判斷流程（例如是插圖，見 services/frame_filter.py）時的初步警報，固定 info。"""
        logger.info("AlertComposerService 略過事件：record_id=%s（%s）", event_record.record_id, reason)
        return Alert(
            record_id=event_record.record_id,
            severity=AlertSeverity.INFO,
            title=f"[INFO・略過] {event_record.predicted_event_type} 事件",
            short_message=reason,
            full_report=reason,
            frame_file=event_record.frame_file,
        )


_CONFIRMED_TAG = "・VLM 已確認"
_SEVERITY_RANK = {AlertSeverity.CRITICAL: 0, AlertSeverity.WARNING: 1, AlertSeverity.INFO: 2}


def _vlm_confirmed(vlm_observation: VLMObservation) -> bool:
    return vlm_observation.verification_verdict == VerificationVerdict.SUPPORT


def alert_sort_key(alert: Alert) -> tuple:
    """
    警報列表／推播的排序：先依等級（critical > warning > info），同等級內
    VLM 已確認的排前面。呼叫端再自行加上時間（新的在前）當第三順位：
        sorted(alerts, key=alert_sort_key)
    """
    return (_SEVERITY_RANK[alert.severity], not alert.vlm_confirmed)


def _severity_from_verification(event_record: RawEventRecord, vlm_observation: VLMObservation) -> AlertSeverity:
    """
    依驗證結論決定等級：只有 contradict 會推翻影像端的判斷，而且要開
    VLM_RETRACTION（預設關，見 config/settings.py 的 vlm_retraction）。
    """
    return _severity(
        event_record.predicted_event_type,
        rejected=(
            get_settings().vlm_retraction
            and vlm_observation.verification_verdict == VerificationVerdict.CONTRADICT
        ),
        low_confidence=event_record.low_confidence,
    )


def _severity(event_type: str, rejected: bool, low_confidence: bool = False) -> AlertSeverity:
    """
    純規則邏輯（信任影像端）：
    1. 驗證判 contradict（描述明顯是別的事）且開了 VLM_RETRACTION -> info
    2. 恐慌性移動（見 _PANIC_EVENT_TYPES）-> critical，影響人身安全風險最高
    3. 場景模型推測的爆炸、縱火、槍擊（見 _CRITICAL_SCENE_TYPES）-> critical
    4. 其餘（support、uncertain）-> warning

    原本是「support 且信心 >= 0.6 才發」，uncertain 一律降成 info。1103 的
    離線重算（UCF 684501，99 筆）顯示這樣分不出真假：該通報的留下 18/47
    （38%）、不該通報的留下 19/52（37%），比例幾乎一樣；VLM 在 320x240 的
    監視器畫面上大多寫不出打架動作，verifier 只能判 uncertain，真事件就被
    擋掉。改成只有 contradict 降級後，同一批判斷重算為 45/47 有通報、
    48/52 誤報——漏報幾乎消失，誤報量改由影像端的準確度決定。

    contradict 不看信心：contradict >= 0.8 才降級的版本重算結果幾乎相同。

    影像端標成 low_confidence 的事件一律 info（影像端 2026-12 建議只提醒、
    不發警報），優先於以上規則。
    """
    if rejected or low_confidence:
        return AlertSeverity.INFO

    if event_type in _PANIC_EVENT_TYPES:
        return AlertSeverity.CRITICAL

    if event_type in _CRITICAL_SCENE_TYPES and get_settings().scene_critical:
        return AlertSeverity.CRITICAL

    return AlertSeverity.WARNING
