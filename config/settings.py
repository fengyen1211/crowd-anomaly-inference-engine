"""
config/settings.py
====================
本檔案負責定義整個推論端系統的「集中式設定」。

設計理念：
- 所有需要從環境變數 / .env 檔案讀取的設定值（API Key、模型名稱、
  資料庫路徑、向量資料庫路徑...等）都集中在這裡管理，
  避免設定值散落在各個模組中，難以維護。
- 使用 pydantic-settings 的 BaseSettings，可以自動從環境變數或 .env
  檔案讀取對應欄位，並且有型別驗證。
- Embedding / LLM / VLM 的 provider/model 選擇統一都在 config.yaml
  （見 config/yaml_config.py），因為那是「常態調整、需要被 git
  追蹤」的設定，跟這裡的機密/環境設定性質不同。這裡保留
  `openai_embedding_model` / `openai_llm_model` 純粹是 OpenAI Provider
  自己的內部預設模型名稱（僅 provider="openai" 時使用）。

TODO：
- [ ] 補上正式的環境變數驗證（例如 OPENAI_API_KEY 不可為空字串）
- [ ] 依部署環境（dev / staging / prod）切分不同的 .env 檔案
- [ ] 確認多 worker 環境下 lru_cache 單例是否符合預期行為
"""

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# pydantic-settings 的 env_file 只會把 .env 的值讀進 Settings 物件的欄位，
# 不會真的寫進 os.environ；但 huggingface_hub / sentence-transformers 這類
# 第三方套件是直接讀 os.environ 的 HF_HOME 等變數，不會理會 Settings。
# 這裡明確呼叫 load_dotenv()，讓 .env 裡任何變數（不只是 Settings 定義的
# 欄位）都真的進到行程環境變數，這樣使用者只要寫在 .env 就好，
# 不需要每次開新終端機都手動 export/$env: 設定一次。
load_dotenv()


class Settings(BaseSettings):
    """
    系統集中設定物件。

    每一個欄位都可以透過環境變數覆寫（大小寫不敏感），
    例如環境變數 OPENAI_API_KEY 會對應到 openai_api_key 欄位。
    """

    # ---------- 基本應用程式資訊 ----------
    app_name: str = "推論端 API（VLM + RAG + LLM）"
    app_version: str = "0.1.0"
    debug: bool = False

    # ---------- OpenAI 相關設定（可選 LLM / Embedding 供應商，非預設） ----------
    # 注意：這裡只放「設定值」，實際呼叫 OpenAI API 的程式碼
    # 分別在 llm/openai_llm.py、embedding/openai.py 中實作。
    # 本專案的 Embedding / LLM / VLM 預設都不依賴 OpenAI
    # （見 config.yaml），OpenAI 僅保留作為可選 provider。
    openai_api_key: str = ""
    openai_llm_model: str = "gpt-4o-mini"                   # 僅 provider="openai" 時使用
    openai_embedding_model: str = "text-embedding-3-small"  # 1536 維，僅 provider="openai" 時使用

    # ---------- 對外 API 身份驗證 ----------
    # /events/ingest 等端點會觸發真的 VLM/LLM 運算（單次 70-90 秒），
    # 沒有身份驗證的話任何人都能無限次呼叫耗盡運算資源，見
    # app/security.py。刻意不給預設值：沒有明確設定就該直接拒絕啟用
    # 服務，而不是安靜地放行所有請求。
    inference_api_key: str = ""

    # ---------- Ollama（本地 LLM/VLM 執行服務）設定 ----------
    # llm/ollama_llm.py、vlm/ollama_vlm.py 共用，透過 HTTP API 呼叫本地跑的
    # Ollama 服務（例如 Qwen3 / Gemma3 / Qwen2.5-VL / MiniCPM-V），
    # 模型量化、載入、記憶體管理都交給 Ollama 處理。
    ollama_base_url: str = "http://localhost:11434"
    # 每次請求帶給 Ollama 的 num_thread，0 表示不指定、交給 Ollama 自己決定。
    # Nano4 的計算節點有 112 核，Ollama 會照實體核數開 112 個執行緒，但 Slurm
    # 只配給 job 幾顆 CPU，執行緒互搶會拖慢生成；scripts/nano4/ollama_lib.sh
    # 會把它設成 job 實際配到的 CPU 數。
    ollama_num_thread: int = 0

    # ---------- 向量資料庫（ChromaDB）設定 ----------
    chroma_persist_dir: str = "./chroma_data"
    chroma_collection_visual: str = "event_visual_embeddings"
    chroma_collection_knowledge: str = "knowledge_base_documents"
    chroma_collection_news: str = "news_precedent_documents"

    # ---------- 畫面檔案（Frame）設定 ----------
    # FrameLoaderService 依 record.frame_file 到這個目錄底下找對應的圖片檔案
    frames_dir: str = "./frames"
    # VLM 看哪種畫面（環境變數 VLM_VIEW）：
    # - crop：依 spatial_bbox 外擴裁切的局部（原本的做法）
    # - full：整張畫面、用紅框標出 spatial_bbox
    # 加 full 的原因：sprint_spike 的框常常只框一個人，裁切後周圍真正在跑的人
    # 多半被切掉；panic_scatter 這種「一群人往四周散開」本來就要看整體。
    # - zoom：緊貼 spatial_bbox 裁切後放大（FrameLoaderService.zoom_bbox）
    # 加 zoom 的原因：UCF 畫面只有 320x240，crop 外擴後幾乎等於整張畫面，
    # 打架只佔角落一小塊，VLM 看不到肢體動作。
    # 視覺相似度檢索（CLIP）不受影響，一律用裁切圖。
    vlm_view: Literal["crop", "full", "zoom"] = "crop"
    # 插圖、卡通等非監視器畫面不進入判斷流程（環境變數 NON_CAMERA_FILTER，
    # 見 services/frame_filter.py）；只在 visual_embedding 是 clip 時生效
    non_camera_filter: bool = True
    # 驗證 prompt 的 contradict 條件（環境變數 VERIFIER_PROMPT），見
    # prompts/verification_prompt.py；信任影像端之後只有 contradict 會撤回警報。
    # 原本預設 contact：verifiers_752027（UCF 98 筆）default 撤回錯 2 筆（真打架
    # 被寫成接吻、擁抱），contact 0 筆；obvious 一筆都沒擋對。
    # 1221 起預設 benign（contradict 同 contact，support 要排除外觀相似的正常情況）：
    # 同一份 qwen3-vl 描述（verifiers_1075553/57/61，三批 237 筆、30 支影片）
    # 「VLM 已確認」的準確度 50% -> 54%（以影片重抽的 95% 區間 +1.9～+8.3 點），
    # 時段外判 support 42% -> 36%，時段內不變；每筆多約 0.2 秒
    verifier_prompt: Literal["default", "contact", "obvious", "benign"] = "benign"
    # 場景模型推測為爆炸、縱火、槍擊的事件發 critical（環境變數 SCENE_CRITICAL），
    # 見 services/alert_service.py 的 _CRITICAL_SCENE_TYPES
    scene_critical: bool = True
    # 驗證判 contradict 時是否撤回初步警報（環境變數 VLM_RETRACTION）。預設關：
    # temperature=0 的 sweep 974459（UCF batch 1，qwen3-vl:4b-instruct）13 次撤回裡
    # 4 次撤掉真事件（3 fight、1 crowd_locked），誤報只少 5 筆；batch 2／3 各只撤
    # 1 次。關掉後 contradict 維持影像端的等級，只是不標「VLM 已確認」。
    vlm_retraction: bool = False
    # 同一支攝影機距離上一筆事件幾秒內、等級沒有更高的新警報併進既有警報、
    # 不另外通知（環境變數 ALERT_MERGE_SEC，0 表示不合併），見
    # services/alert_throttle.py；VIDEO_FPS 用來把 frame_idx 換成秒數。
    # 1221 由 20 改 60（四批離線模擬召回不變、通知減少，見 alert_throttle.py）
    alert_merge_sec: float = 60.0
    # 一則警報從發出起最多延續幾秒，超過就再發一次（環境變數
    # ALERT_MAX_EPISODE_SEC，0 表示不限）；UCF 測試影片大多 1～3 分鐘，
    # 這個值在現有資料上幾乎不會觸發，是給長時間監看的保險
    alert_max_episode_sec: float = 300.0
    video_fps: float = 30.0

    # ---------- 文件切塊（Chunking）設定 ----------
    # 對應 rag/chunking/recursive_chunker.py 的預設值
    chunk_size: int = 500      # 每個 chunk 的最大字元數
    chunk_overlap: int = 50    # 相鄰 chunk 之間的重疊字元數，避免語意在邊界被切斷

    # ---------- 關聯式資料庫設定 ----------
    database_url: str = "sqlite:///./inference_engine.db"  # TODO: 之後可換成 PostgreSQL

    # ---------- Pydantic Settings 讀取設定 ----------
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """
    取得全域唯一的 Settings 實例（單例模式）。

    使用 lru_cache 確保整個應用程式生命週期中只會建立一次 Settings，
    並且方便在 FastAPI 的 Depends() 中注入使用。
    """
    return Settings()
