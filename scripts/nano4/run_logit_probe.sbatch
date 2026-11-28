#!/bin/bash
# ============================================================
# scripts/nano4/run_logit_probe.sbatch
# yes/no logit 驗證實驗（做法見 scripts/probe_logit_verifier.py）：
# 每個 VLM × 每份事件檔各跑一次 probe。彙整（summarize）需要標註檔，
# 把 reports/logit_probe_<jobid>/ 拉回本機再跑。
#
# 模型與事件檔可以在送 job 前用環境變數覆寫，例如：
#     MODELS="qwen2.5vl:3b qwen2.5vl:7b" EVENTS="data/ucf_batch2_events.json" sbatch ...
# REPEATS=2 會每題重問兩次，量穩定度。
#
# 使用方式（在登入節點，project/ 目錄下執行）：
#     sbatch -A <計畫代號> --mail-user=<email> scripts/nano4/run_logit_probe.sbatch
#
# 計畫代號與通知信箱不寫死在腳本裡，理由見 run_batch.sbatch。
# ============================================================
#SBATCH -p 8gpus
#SBATCH -J logit-probe
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --exclude=25a-hgpn001
#SBATCH -o logs/%x_%j.out
#SBATCH --mail-type=END,FAIL

set -eo pipefail   # 不用 -u：conda activate 會讀到未定義的變數而中斷

MODELS=${MODELS:-"qwen2.5vl:3b qwen2.5vl:7b"}
EVENTS=${EVENTS:-"data/tinyformer7_events.json data/ucf_noncluster_events.json data/ucf_batch2_events.json"}
REPEATS=${REPEATS:-1}

WORK=/work/$(id -un)   # 不用 $USER：從某些 ssh 連線送出的 job 會帶到錯的 USER
OUT_DIR=reports/logit_probe_${SLURM_JOB_ID}
mkdir -p "$OUT_DIR"

source "$WORK/miniconda3/etc/profile.d/conda.sh"
conda activate infer
export HF_HOME=$WORK/hf_cache
export PYTHONIOENCODING=utf-8

echo "節點：$(hostname)  GPU：${CUDA_VISIBLE_DEVICES:-}  commit：$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv

source scripts/nano4/ollama_lib.sh
start_ollama
"$OLLAMA_BIN" --version

FAILED=()
for model in $MODELS; do
    "$OLLAMA_BIN" pull "$model" || { FAILED+=("$model"); continue; }
    for events in $EVENTS; do
        name=$(basename "$events" .json)_${model//[:\/]/_}
        echo ""
        echo "================ probe：VLM=$model  events=$events ================"
        if ! python scripts/probe_logit_verifier.py probe --model "$model" --repeats "$REPEATS" \
            --events "$events" --output "$OUT_DIR/$name.json" 2>&1 | grep -v " INFO "; then
            FAILED+=("$model/$events")
        fi
    done
    "$OLLAMA_BIN" stop "$model" || true
done

if [ ${#FAILED[@]} -gt 0 ]; then
    echo "失敗：${FAILED[*]}"
    exit 1
fi
