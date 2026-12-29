#!/usr/bin/env bash
# =============================================================================
# CervantesLabs Loop — Batería A+B en 1x Nebius H200 Spot (~1.5-2.0h, ~$2-$2.50)
#
# Ejecuta 4 runs limpios de Minigolfo (3e17 FLOPs, dataset y tokenizador oficiales)
# + evaluación oficial lm-eval v1.2 de los 5 checkpoints + Stage-2 Halting Pareto:
#
#   [1/5] Run 1 (Control):     loop-modern-puro (r=0, K=3, AdamW/Cosine -> Qwen3 HF)
#   [2/5] Run 2 (Ablación A):  + RecallBridge(gated_concat) + SandwichNorm (K=3 -> Looped HF)
#   [3/5] Run 3 (Ablación A+B):+ K variable (1..5, E[K]=3, mismos FLOPs -> Looped HF)
#   [4/5] Run 4 (Bonus Muon):  loop-modern-puro + Muon + WSD (K=3 -> Qwen3 HF, leaderboard)
#   [5/5] Stage-2 Halting:     Ouro + PonderNet + 7 políticas + Pareto BPB v1.2 (K=1..8)
# =============================================================================

set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/resultados/nebius_h200}"
PG_DIR="${PG_DIR:-${REPO_ROOT}/../parametro-golfo}"
S3_URI="${NEBIUS_S3_BUCKET:-}"
MICROBATCH="${MICROBATCH:-64}"
SKIP_RUN4="${SKIP_RUN4:-0}"

mkdir -p "${OUT_ROOT}"

sync_s3() {
    if [[ -n "${S3_URI}" ]] && command -v aws >/dev/null 2>&1; then
        EP_ARGS=()
        [[ -n "${AWS_ENDPOINT_URL:-}" ]] && EP_ARGS=(--endpoint-url "${AWS_ENDPOINT_URL}")
        aws s3 sync "${OUT_ROOT}" "${S3_URI}" "${EP_ARGS[@]}" --exclude "*.pt" || true
    fi
}

echo "=== [0/5] Verificando entorno, parametro-golfo y SHA-256 oficiales ==="
if [[ ! -d "${PG_DIR}" ]]; then
    git clone https://github.com/cervanteslabs/parametro-golfo.git "${PG_DIR}"
fi

# Entorno aislado con versiones exactas de Parámetro Golfo (transformers<5, lm_eval==0.4.13)
if [[ ! -d "${REPO_ROOT}/.venv" ]]; then
    if command -v apt-get >/dev/null 2>&1 && ! dpkg -s python3.12-dev >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq python3.12-dev python3.12-venv || true
    fi
    if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        python3 -m venv --system-site-packages "${REPO_ROOT}/.venv"
    else
        python3 -m venv "${REPO_ROOT}/.venv"
    fi
fi
# shellcheck disable=SC1091
source "${REPO_ROOT}/.venv/bin/activate"

python -c "import torch, transformers, lm_eval, pyarrow, matplotlib, safetensors; assert torch.cuda.is_available(); assert int(transformers.__version__.split('.')[0]) == 4" 2>/dev/null || {
    echo "[Setup] Instalando dependencias exactas de Parámetro Golfo en .venv..."
    python -m pip install -q --upgrade pip
    if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        python -m pip install -q torch
    fi
    python -m pip install -q 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5' pyarrow matplotlib safetensors
}

python -c "import torch, transformers; print('GPU:', torch.cuda.get_device_name(0), '| torch:', torch.__version__, '| transformers:', transformers.__version__)"
python "${PG_DIR}/tokenizer/spanislm-16k-baseline/verify.py"
python "${PG_DIR}/evals/bpb_heldout/tools/verify_bpb_heldout.py"
python tests/test_loop.py

eval_run_lm_eval() {
    local run_name="$1"
    local run_dir="$2"
    local trust_flag="$3" # "1" o "0"
    local eval_out="${OUT_ROOT}/evals/${run_name}"
    mkdir -p "${eval_out}"

    for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
        local ck_path="${run_dir}/${ck}"
        local ck_eval="${eval_out}/${ck}"
        if [[ -d "${ck_eval}" ]] && find "${ck_eval}" -name 'results_*.json' | grep -q .; then
            echo "[Skip] ${run_name}/${ck} ya evaluado"
            continue
        fi
        local margs="pretrained=${ck_path},prefix_token_id=1"
        if [[ "${trust_flag}" == "1" ]]; then
            margs="${margs},trust_remote_code=True"
        fi
        echo "[lm_eval] Evaluando ${run_name}/${ck}..."
        lm_eval --model hf --model_args "${margs}" \
            --tasks spanislm_bpb_heldout \
            --include_path "${PG_DIR}/evals/bpb_heldout/tasks" \
            --batch_size auto \
            --output_path "${ck_eval}"
        python "${PG_DIR}/evals/bpb_heldout/tools/bpb_ponderado.py" "${ck_eval}" \
            | tee "${ck_eval}/bpb_ponderado.txt"
    done
}

echo "=== [1/5] Run 1 (Control): loop-modern-puro (r=0, K=3, AdamW/Cosine) ==="
RUN1="${OUT_ROOT}/minigolfo_loop_modern_puro"
if [[ ! -f "${RUN1}/resumen.json" ]]; then
    python src/train.py \
        --etapa minigolfo \
        --microbatch "${MICROBATCH}" \
        --lora-rank 0 \
        --export-format qwen3 \
        --salida "${RUN1}"
else
    echo "[Skip] Run 1 ya completado (${RUN1}/resumen.json)"
fi
eval_run_lm_eval "loop_modern_puro" "${RUN1}" "0"
sync_s3

echo "=== [2/5] Run 2 (Ablación A): + RecallBridge(gated_concat) + SandwichNorm (K=3) ==="
RUN2="${OUT_ROOT}/minigolfo_loop_recall_sandwich"
if [[ ! -f "${RUN2}/resumen.json" ]]; then
    python src/train.py \
        --etapa minigolfo \
        --microbatch "${MICROBATCH}" \
        --lora-rank 0 \
        --recall-bridge gated_concat \
        --sandwich-norm \
        --export-format looped_hf \
        --salida "${RUN2}"
else
    echo "[Skip] Run 2 ya completado (${RUN2}/resumen.json)"
fi
eval_run_lm_eval "loop_recall_sandwich" "${RUN2}" "1"
sync_s3

echo "=== [3/5] Run 3 (Ablación A+B): + K variable (1..5, E[K]=3, mismos FLOPs) ==="
RUN3="${OUT_ROOT}/minigolfo_loop_recall_sandwich_vark"
if [[ ! -f "${RUN3}/resumen.json" ]]; then
    python src/train.py \
        --etapa minigolfo \
        --microbatch "${MICROBATCH}" \
        --lora-rank 0 \
        --recall-bridge gated_concat \
        --sandwich-norm \
        --variable-k --k-min 1 --k-max 5 \
        --export-format looped_hf \
        --salida "${RUN3}"
else
    echo "[Skip] Run 3 ya completado (${RUN3}/resumen.json)"
fi
eval_run_lm_eval "loop_recall_sandwich_vark" "${RUN3}" "1"
sync_s3

if [[ "${SKIP_RUN4}" != "1" ]]; then
    echo "=== [4/5] Run 4 (Bonus Leaderboard): loop-modern-puro + Muon + WSD ==="
    RUN4="${OUT_ROOT}/minigolfo_loop_modern_muon_wsd"
    if [[ ! -f "${RUN4}/resumen.json" ]]; then
        python src/train.py \
            --etapa minigolfo \
            --microbatch "${MICROBATCH}" \
            --lora-rank 0 \
            --optimizer muon --muon-lr 0.004 --lr 0.0008 --weight-decay 0.05 \
            --schedule wsd \
            --export-format qwen3 \
            --salida "${RUN4}"
    else
        echo "[Skip] Run 4 ya completado (${RUN4}/resumen.json)"
    fi
    eval_run_lm_eval "loop_modern_muon_wsd" "${RUN4}" "0"
    sync_s3
fi

echo "=== [5/5] Stage-2 Halting + Frontera Pareto BPB v1.2 (K=1..8) ==="
python src/eval_halting.py \
    --checkpoint "${RUN3}/ck_100" \
    --eval-dir "${PG_DIR}/evals/bpb_heldout/data" \
    --out-dir "${OUT_ROOT}/halting_vark" \
    --max-loops 8 --ref-k 3 \
    --stage2-steps 400 --stage2-batch 8 --batch-size 16 \
    --title "Pareto BPB v1.2 vs K medio — Loop RecallBridge+Sandwich+VarK"

python src/eval_halting.py \
    --checkpoint "${RUN2}/ck_100" \
    --eval-dir "${PG_DIR}/evals/bpb_heldout/data" \
    --out-dir "${OUT_ROOT}/halting_fixedk" \
    --max-loops 8 --ref-k 3 --skip-stage2 --batch-size 16 \
    --title "Extrapolación K=1..8 — Loop RecallBridge+Sandwich (K=3 fijo)"

sync_s3
touch "${OUT_ROOT}/PIPELINE_DONE"
echo "=== TODO COMPLETADO! Revisa resultados en ${OUT_ROOT} ==="
