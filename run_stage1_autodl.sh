#!/usr/bin/env bash
# ==============================================================================
# Words2Person AutoDL Runner (New Instance Only)
# Subcommands (mutually exclusive -- never runs all at once):
#   bash run_stage1_autodl.sh check     # Materialize splits, verify SHA256/GPU/env/disk, run fast tests
#   bash run_stage1_autodl.sh sanity    # Legacy checkpoint argmax sanity check on official test
#   bash run_stage1_autodl.sh train_a0  # Train A0 seed 0 on fit (evaluates dev-tune ONLY)
# ==============================================================================
set -euo pipefail

# ---------- 0. Hard Guard Against Old AutoDL Instance ----------
if [[ -e "/root/autodl-tmp/README_FIRST.md" || -e "/root/autodl-tmp/TAG-PR" ]]; then
  echo "[ERROR] 这是旧实例，禁止运行" >&2
  exit 1
fi

# ---------- 1. Configurable Paths & Defaults (all overridable via env vars) ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER5_ROOT="${PAPER5_ROOT:-/root/autodl-tmp/paper5}"
CODE_DIR="${CODE_DIR:-${PAPER5_ROOT}/code/Words2Person}"
SPLITS_DIR="${SPLITS_DIR:-${PAPER5_ROOT}/splits}"
RUNS_DIR="${RUNS_DIR:-${PAPER5_ROOT}/runs}"
TAG_DIR="${TAG_DIR:-${PAPER5_ROOT}/datasets/TAG-PEDES}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-${PAPER5_ROOT}/checkpoints}"
CLIP_CKPT="${CLIP_CKPT:-${CHECKPOINTS_DIR}/ViT-B-16.pt}"
LEGACY_DIR="${LEGACY_DIR:-${PAPER5_ROOT}/legacy}"
LEGACY_CKPT="${LEGACY_CKPT:-${LEGACY_DIR}/checkpoint_last.pth}"
ENV_DIR="${ENV_DIR:-${PAPER5_ROOT}/envs/paper5}"
PYTHON_BIN="${PYTHON_BIN:-${ENV_DIR}/bin/python}"

SPLIT_IDS_FILE="${SPLIT_IDS_FILE:-${CODE_DIR}/splits/split_ids.json}"
MIN_FREE_GB="${MIN_FREE_GB:-20}"
SANITY_EXP_NAME="${SANITY_EXP_NAME:-sanity_legacy_e3_c0_b0_seed0_argmax}"
TRAIN_A0_EXP_NAME="${TRAIN_A0_EXP_NAME:-diag_A0_seed0}"
MASTER_PORT_SANITY="${MASTER_PORT_SANITY:-29510}"
MASTER_PORT_TRAIN="${MASTER_PORT_TRAIN:-29511}"

# ---------- Expected SHA256 Checksums ----------
EXPECTED_CLIP_SHA256="5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
EXPECTED_TRAIN_SHA256="bf9d86bf3df91dee5c12c46503d806abcc6e875a7d824ac5ec3c86656d4b8588"
EXPECTED_TEST_SHA256="40d549b5669bcc46c98cb5a45ec5e4d79770899b90f5a4b92c8bf310d7b93b3b"
EXPECTED_LEGACY_SHA256="4f90ebc8156e8962c6611b21688f9eff6ff542a335953ce65b4b3a9af93a1d21"

die() {
  echo "[ERROR] $*" >&2
  exit 1
}

require_file() {
  local path="$1"
  local label="$2"
  [[ -f "${path}" ]] || die "Missing ${label}: ${path}"
}

check_sha256() {
  local expected="$1"
  local path="$2"
  local label="$3"
  require_file "${path}" "${label}"
  echo "${expected}  ${path}" | sha256sum -c - || die "SHA256 mismatch for ${label}: ${path}"
}

ensure_run_dir_unused() {
  local exp_name="$1"
  local today
  today="$(date +%Y%m%d)"
  local target_dir="${RUNS_DIR}/${today}_${exp_name}"
  if [[ -e "${target_dir}" ]]; then
    die "Run directory already exists (refusing to overwrite): ${target_dir}. Set a new exp_name to proceed."
  fi
}

check_disk_space() {
  mkdir -p "${RUNS_DIR}"
  local avail_kb
  avail_kb="$(df -Pk "${RUNS_DIR}" | awk 'NR==2 {print $4}')"
  local avail_gb=$((avail_kb / 1024 / 1024))
  echo "[CHECK] Free disk under ${RUNS_DIR}: ${avail_gb} GiB (required >= ${MIN_FREE_GB} GiB)"
  if (( avail_gb < MIN_FREE_GB )); then
    die "Insufficient disk space: ${avail_gb} GiB < ${MIN_FREE_GB} GiB"
  fi
}

check_python_and_gpu() {
  [[ -x "${PYTHON_BIN}" ]] || die "Python executable not found or not executable: ${PYTHON_BIN}"
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found"
  nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader

  "${PYTHON_BIN}" - <<'PY'
import sys, platform, torch, torchvision
print("python:", sys.version.replace("\n", " "))
print("platform:", platform.platform())
print("torch:", torch.__version__, "torchvision:", torchvision.__version__)
print("cuda_runtime:", torch.version.cuda, "cudnn:", torch.backends.cudnn.version())
assert torch.cuda.is_available(), "CUDA is not available in PyTorch!"
props = torch.cuda.get_device_properties(0)
print(f"gpu_0: {props.name} ({props.total_memory / 1024**3:.2f} GiB)")
for mod in ("yaml", "easydict", "ftfy", "PIL", "numpy", "scipy", "tqdm"):
    __import__(mod)
print("core_imports: OK")
PY
}

materialize_and_verify_splits() {
  require_file "${CODE_DIR}/scripts/materialize_splits.py" "materialize_splits.py"
  require_file "${SPLIT_IDS_FILE}" "splits/split_ids.json"
  require_file "${TAG_DIR}/train_reid.json" "official train_reid.json"
  mkdir -p "${SPLITS_DIR}"
  echo "[CHECK] Materializing splits via scripts/materialize_splits.py..."
  "${PYTHON_BIN}" "${CODE_DIR}/scripts/materialize_splits.py" \
    --train_anno "${TAG_DIR}/train_reid.json" \
    --split_ids "${SPLIT_IDS_FILE}" \
    --out_dir "${SPLITS_DIR}"
  require_file "${SPLITS_DIR}/splits.sha256" "splits.sha256"
  (cd "${SPLITS_DIR}" && sha256sum -c splits.sha256)
}

preflight_common() {
  echo "==================== PREFLIGHT CHECKS ===================="
  mkdir -p "${PAPER5_ROOT}" "${SPLITS_DIR}" "${RUNS_DIR}"
  [[ -d "${CODE_DIR}" ]] || die "Missing CODE_DIR: ${CODE_DIR}"
  [[ -x "${PYTHON_BIN}" ]] || die "Python executable not found or not executable: ${PYTHON_BIN}"
  echo "[CHECK] Code repo HEAD: $(git -C "${CODE_DIR}" rev-parse HEAD 2>/dev/null || echo 'not-a-git-repo')"

  # 1. Materialize splits first via materialize_splits.py (also verifies train_reid.json & all 3 output SHA256s)
  materialize_and_verify_splits

  # 2. Verify dataset annotations & CLIP checkpoint SHA256
  check_sha256 "${EXPECTED_TRAIN_SHA256}" "${TAG_DIR}/train_reid.json" "official train_reid.json"
  check_sha256 "${EXPECTED_TEST_SHA256}" "${TAG_DIR}/test_reid.json" "official test_reid.json"
  check_sha256 "${EXPECTED_CLIP_SHA256}" "${CLIP_CKPT}" "CLIP ViT-B-16.pt"

  # 3. Verify Python environment, CUDA/GPU, and free disk space
  check_python_and_gpu
  check_disk_space
  echo "==================== PREFLIGHT PASSED ===================="
}

cmd_check() {
  preflight_common
  echo "[CHECK] Running core fast unit tests..."
  (
    cd "${CODE_DIR}"
    TAG_PEDES_DIR="${TAG_DIR}" CLIP_VIT_B16_PATH="${CLIP_CKPT}" \
    "${PYTHON_BIN}" -m pytest \
      tests/test_runtime_config.py \
      tests/test_disable_moe_loss_ratios.py \
      tests/test_itc_block.py \
      tests/test_router_eval_mode.py \
      -q
  )
  echo "[OK] Check completed successfully."
}

cmd_sanity() {
  preflight_common
  check_sha256 "${EXPECTED_LEGACY_SHA256}" "${LEGACY_CKPT}" "legacy checkpoint_last.pth (under ${LEGACY_DIR})"
  ensure_run_dir_unused "${SANITY_EXP_NAME}"

  echo "[SANITY] Evaluating legacy checkpoint on official TAG-PEDES test_reid.json"
  echo "[SANITY] Purpose: ENVIRONMENT VERIFICATION ONLY (never for model/param/epoch selection)"
  echo "[SANITY] Expected deterministic argmax reference: R1=62.24551 (+/-0.02), mAP=48.99202 (+/-0.02)"

  cd "${CODE_DIR}"
  CUDA_VISIBLE_DEVICES=0 \
  RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 \
  MASTER_ADDR=127.0.0.1 MASTER_PORT="${MASTER_PORT_SANITY}" \
  OMP_NUM_THREADS=1 PYTHONHASHSEED=0 \
  "${PYTHON_BIN}" "${CODE_DIR}/main.py" \
    --config "${CODE_DIR}/config/config_diag_autodl.yaml" \
    --exp_name "${SANITY_EXP_NAME}" \
    --output_dir "${RUNS_DIR}" \
    --anno_dir "${TAG_DIR}" \
    --image_dir "${TAG_DIR}" \
    --clip_checkpoint "${CLIP_CKPT}" \
    --eval_only \
    --allow_test_sanity \
    --resume "${LEGACY_CKPT}" \
    --train_anno_file "${SPLITS_DIR}/fit_reid.json" \
    --eval_anno_file "${TAG_DIR}/test_reid.json" \
    --backbone ViT-B/16 \
    --no_disable_moe \
    --eval_router_mode argmax \
    --eval_seed 0 \
    --max_words 77 \
    --no_csls \
    --no_rerank \
    --seed 0
}

cmd_train_a0() {
  preflight_common
  ensure_run_dir_unused "${TRAIN_A0_EXP_NAME}"

  echo "[TRAIN_A0] Starting A0 seed 0 on fit (evaluates dev-tune ONLY; dev-decide is NOT passed)"
  cd "${CODE_DIR}"
  CUDA_VISIBLE_DEVICES=0 \
  RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 \
  MASTER_ADDR=127.0.0.1 MASTER_PORT="${MASTER_PORT_TRAIN}" \
  OMP_NUM_THREADS=1 PYTHONHASHSEED=0 \
  "${PYTHON_BIN}" "${CODE_DIR}/main.py" \
    --config "${CODE_DIR}/config/config_diag_autodl.yaml" \
    --exp_name "${TRAIN_A0_EXP_NAME}" \
    --output_dir "${RUNS_DIR}" \
    --anno_dir "${TAG_DIR}" \
    --image_dir "${TAG_DIR}" \
    --clip_checkpoint "${CLIP_CKPT}" \
    --train_anno_file "${SPLITS_DIR}/fit_reid.json" \
    --dev_tune_anno_file "${SPLITS_DIR}/dev_tune_reid.json" \
    --backbone ViT-B/16 \
    --batch_size 320 \
    --epoch 10 \
    --grad_checkpoint \
    --disable_moe \
    --save_last \
    --no_save_best \
    --itc_block_size 0 \
    --max_words 77 \
    --no_csls \
    --no_rerank \
    --margin_mode A0 \
    --margin_strength 0.0 \
    --seed 0
}

usage() {
  cat <<'EOF'
Usage: bash run_stage1_autodl.sh <subcommand>

Subcommands:
  check      Materialize splits, verify SHA256/GPU/env/disk, run core fast tests.
  sanity     Run deterministic argmax sanity check of legacy checkpoint on official test set ONLY.
  train_a0   Train A0 (seed 0) on fit and evaluate dev-tune only (never passes dev-decide).
EOF
  exit 2
}

[[ $# -eq 1 ]] || usage
case "$1" in
  check)    cmd_check ;;
  sanity)   cmd_sanity ;;
  train_a0) cmd_train_a0 ;;
  *)        usage ;;
esac
