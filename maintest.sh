#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

DATASET="${1:-all}"
THRESHOLD="0.50"
POLICY_SPEC="${11:-all_filtered:0.35,drop70:0.25,drop50:0.15,top_duration_3:0.10,cluster_3:0.10,single_top:0.05}"
SCORE_POWER="0.5"
SEED="0"
CKPT_DIR="${CKPT_DIR:-checkpoints/main}"
EPOCH="${2:-1}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "============================================"
echo "  UGSam Prompt-Ensemble Test"
echo "============================================"
echo "  Dataset:       ${DATASET}"
echo "  Epoch:         ${EPOCH}"
echo "  Checkpoints:   ${CKPT_DIR}"
echo "  Threshold:     ${THRESHOLD}"
echo "  Policy spec:   ${POLICY_SPEC}"
echo "  Score power:   ${SCORE_POWER}"
echo "  Duration filter: disabled (default)"
echo "  Seed:          ${SEED}"
echo "  CUDA device:   ${CUDA_VISIBLE_DEVICES}"
echo "============================================"

epoch="$(printf '%03d' "${EPOCH}")"
checkpoint="${CKPT_DIR}/prompt_policy_epoch${epoch}_point_fixation.pt"
if [[ ! -f "${checkpoint}" ]]; then
    echo "[WARN] Checkpoint not found: ${checkpoint}; nothing to test."
    exit 0
fi

echo "Epoch ${epoch}: duration filter disabled."
python test_prompt_ensemble.py \
    --config configs/default.yaml \
    --dataset "${DATASET}" \
    --checkpoint "${checkpoint}" \
    --output-dir "outputs/main" \
    --device cuda \
    --threshold "${THRESHOLD}" \
    --variants "${POLICY_SPEC}" \
    --score-power "${SCORE_POWER}" \
    --seed "${SEED}" \
    --amp True

echo "Requested epoch and datasets are complete."
