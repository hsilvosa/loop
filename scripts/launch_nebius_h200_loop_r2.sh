#!/usr/bin/env bash
# =============================================================================
# CervantesLabs Loop — Ronda 2 en 1x Nebius H200 Spot (~65-75 min, ~$1.35)
#
# Escalera limpia de 4 runs en Minigolfo (3e17 FLOPs, 500M tokens):
#   [1/4] Run A (Receta):     loop-modern-puro (55.1M, Qwen3 HF) + batch=25 (20k pasos)
#                             + Muon 0.012 + wsd_linear 45% + EMA
#   [2/4] Run B (Control LR): GQA-4 + GatedAttn + XSA + RecallBridge + SandwichNorm + Untied
#                             + Smear + Bigram(65k) a LR frío 0.003 (71.9M únicos)
#   [3/4] Run C (Campeón K3): GQA-6 + GatedAttn + XSA + Smear + Bigram(65k) + CausalCopyHead
#                             atado a Muon 0.012 (59.5M únicos, 97.8M ejec.)
#   [4/4] Run D (Campeón K2): Run C con 2+4x2+2 (K=2, 12L ejec., 73.5M únicos, 97.8M ejec.)
# =============================================================================

set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/resultados/nebius_h200_r2}"
PG_DIR="${PG_DIR:-${REPO_ROOT}/../parametro-golfo}"
mkdir -p "${OUT_ROOT}"

echo "=== [0/4] Verificando entorno, parametro-golfo y tests ==="
if [[ ! -d "${PG_DIR}" ]]; then
    git clone https://github.com/cervanteslabs/parametro-golfo.git "${PG_DIR}"
fi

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
    local trust_flag="$3"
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

COMMON_OPT=(
    --etapa minigolfo
    --batch 25 --microbatch 25
    --optimizer muon --muon-lr 0.012 --emb-lr 0.008 --head-lr 0.002 --lr 0.002
    --beta2 0.99 --weight-decay 0.04
    --schedule wsd_linear --warmup-steps 50 --cooldown-ratio 0.45 --floor 0.02
    --muon-momentum-warmup 100
    --ema --ema-min-alpha 0.005
)

echo "=== [1/4] Run A (Solo Receta): loop-modern-puro 55.1M + batch=25 + Muon 0.012 + EMA (Qwen3 HF) ==="
RUNA="${OUT_ROOT}/minigolfo_r2_a_recipe_qwen3"
if [[ ! -f "${RUNA}/resumen.json" ]]; then
    python src/train.py "${COMMON_OPT[@]}" \
        --lora-rank 0 \
        --export-format qwen3 \
        --salida "${RUNA}"
fi
eval_run_lm_eval "r2_a_recipe_qwen3" "${RUNA}" "0"

echo "=== [2/4] Run B (Arq. Loop SOTA sin Copy, control LR frío): ya completado o reproducible ==="
RUNB="${OUT_ROOT}/minigolfo_r2_b_loop_sota"
if [[ ! -f "${RUNB}/resumen.json" ]]; then
    python src/train.py \
        --etapa minigolfo --batch 25 --microbatch 25 \
        --optimizer muon --muon-lr 0.003 --emb-lr 0.004 --head-lr 0.001 --lr 0.0015 \
        --beta2 0.99 --weight-decay 0.04 \
        --schedule wsd_linear --warmup-steps 50 --cooldown-ratio 0.45 --floor 0.02 \
        --muon-momentum-warmup 100 --ema --ema-min-alpha 0.005 \
        --kv-heads 4 \
        --recall-bridge gated_concat --sandwich-norm \
        --gated-attn --xsa --untied-embeddings --smear-gate --bigram-buckets 65536 \
        --export-format looped_hf \
        --salida "${RUNB}"
fi
eval_run_lm_eval "r2_b_loop_sota" "${RUNB}" "1"

echo "=== [3/4] Run C (Campeón K=3, 59.5M): GQA-6 + GatedAttn + XSA + Smear + Bigram(65k) + CopyHead (TIED, Muon 0.012) ==="
RUNC="${OUT_ROOT}/minigolfo_r2_c_loop_sota_copy"
if [[ ! -f "${RUNC}/resumen.json" ]]; then
    python src/train.py "${COMMON_OPT[@]}" \
        --kv-heads 6 \
        --gated-attn --xsa --smear-gate --bigram-buckets 65536 \
        --copy-head \
        --export-format looped_hf \
        --salida "${RUNC}"
fi
eval_run_lm_eval "r2_c_loop_sota_copy" "${RUNC}" "1"

echo "=== [4/4] Run D (Campeón K=2, 73.5M): 2+4x2+2 + GQA-6 + GatedAttn + XSA + Smear + Bigram(65k) + CopyHead (TIED, Muon 0.012) ==="
RUND="${OUT_ROOT}/minigolfo_r2_d_loop_k2_sota_copy"
if [[ ! -f "${RUND}/resumen.json" ]]; then
    python src/train.py "${COMMON_OPT[@]}" \
        --prelude 2 --core 4 --coda 2 --loops 2 \
        --kv-heads 6 \
        --gated-attn --xsa --smear-gate --bigram-buckets 65536 \
        --copy-head \
        --export-format looped_hf \
        --salida "${RUND}"
fi
eval_run_lm_eval "r2_d_loop_k2_sota_copy" "${RUND}" "1"

touch "${OUT_ROOT}/PIPELINE_DONE"
echo "=== RONDA 2 COMPLETADA! Revisa resultados en ${OUT_ROOT} ==="
