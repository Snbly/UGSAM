#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v python >/dev/null 2>&1; then
    echo "[ERROR] Python was not found on PATH."
    exit 1
fi

if ! python -c "import sam3" >/dev/null 2>&1; then
    echo "[ERROR] Python package 'sam3' is unavailable."
    echo "        Install the pinned dependencies with: python -m pip install -r requirements.txt"
    exit 1
fi

MODEL_CHECKPOINT="checkpoint/sam3.pt"
if [[ ! -f "${MODEL_CHECKPOINT}" ]]; then
    echo "[ERROR] Official SAM3 checkpoint not found: ${MODEL_CHECKPOINT}"
    echo "        Obtain authorized access separately and place the checkpoint at this path."
    exit 1
fi

DATASETS_ROOT="../datasets"
for dataset_name in Kvasir-SEG CVC-ClinicDB; do
    dataset_path="${DATASETS_ROOT}/${dataset_name}"
    if [[ ! -d "${dataset_path}" ]]; then
        echo "[ERROR] Required training dataset not found: ${dataset_path}"
        echo "        Expected the PraNet training datasets under ${DATASETS_ROOT}/."
        exit 1
    fi
done

LR="${1:-5e-6}"
BATCH="${2:-1}"
ACCUM="${3:-4}"
OUT_DIR="${4:-checkpoints/main}"
SIGMA_RATIO="${5:-0.035}"
GAMMA="${6:-1.8}"
TAU_CORE="${7:-0.40}"
TAU_BG="${8:-0.05}"
BG_MIN_DIST_RATIO="${9:-0.06}"
HEATMAP_EPS="${10:-1e-6}"
POLICY_SPEC="${11:-all_filtered:0.35,drop70:0.25,drop50:0.15,top_duration_3:0.10,cluster_3:0.10,single_top:0.05}"
SAVE_INTERVAL="${12:-1}"
SEED="${13:-0}"

AMP="True"
DEVICE="${DEVICE:-cuda}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "============================================"
echo "  UGSam Weak Training"
echo "============================================"
echo "  Epoch:             1"
echo "  LR:                ${LR}"
echo "  Batch:             ${BATCH} x accum ${ACCUM} = effective $((BATCH * ACCUM))"
echo "  Output dir:        ${OUT_DIR}"
echo "  sigma_ratio:       ${SIGMA_RATIO}"
echo "  gamma:             ${GAMMA}"
echo "  tau_core:          ${TAU_CORE}"
echo "  tau_bg:            ${TAU_BG}"
echo "  bg_min_dist_ratio: ${BG_MIN_DIST_RATIO}"
echo "  heatmap_eps:       ${HEATMAP_EPS}"
echo "  policy_spec:       ${POLICY_SPEC}"
echo "  save_interval:     ${SAVE_INTERVAL}"
echo "  seed:              ${SEED}"
echo "  amp:               ${AMP}"
echo "  device / CUDA:     ${DEVICE} / ${CUDA_VISIBLE_DEVICES}"
echo "============================================"

python weak_train_prompt_policy.py \
    --config configs/default.yaml \
    --device "${DEVICE}" \
    --batch-size "${BATCH}" \
    --lr "${LR}" \
    --accum-steps "${ACCUM}" \
    --save-interval "${SAVE_INTERVAL}" \
    --output-dir "${OUT_DIR}" \
    --seed "${SEED}" \
    --amp "${AMP}" \
    --sigma-ratio "${SIGMA_RATIO}" \
    --gamma "${GAMMA}" \
    --heatmap-eps "${HEATMAP_EPS}" \
    --tau-core "${TAU_CORE}" \
    --tau-bg "${TAU_BG}" \
    --bg-min-distance-ratio "${BG_MIN_DIST_RATIO}" \
    --policy-spec "${POLICY_SPEC}"

echo "Done. Checkpoints in ${OUT_DIR}/"
ls -lh "${OUT_DIR}"/*.pt 2>/dev/null || echo "  (no checkpoints saved)"
