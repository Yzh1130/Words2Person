#!/usr/bin/env bash
# ==============================================================================
# Words2Person Stage-2 AutoDL Runner (New Instance Only)
# Subcommands (mutually exclusive):
#   bash run_stage2_autodl.sh check   # Materialize splits, verify SHA256/GPU/env/disk, run tests
#   bash run_stage2_autodl.sh probe   # Run scripts/build_attribute_probe.py -> runs/stage2_probe
#   bash run_stage2_autodl.sh errors  # Run scripts/analyze_top1_errors.py -> runs/stage2_errors
# ==============================================================================
set -euo pipefail

# ---------- 0. Hard Guard Against Old AutoDL Instance (MUST BE FIRST) ----------
if [[ -e "/root/autodl-tmp/README_FIRST.md" || -e "/root/autodl-tmp/TAG-PR" ]]; then
  echo "[ERROR] 这是旧实例，禁止运行" >&2
  exit 1
fi

# ---------- 1. Configurable Paths & Defaults (all overridable via env vars) ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER5_ROOT="${PAPER5_ROOT:-/root/autodl-tmp/paper5}"
CODE_DIR="${CODE_DIR:-${SCRIPT_DIR}}"
SPLITS_DIR="${SPLITS_DIR:-${PAPER5_ROOT}/splits}"
RUNS_DIR="${RUNS_DIR:-${PAPER5_ROOT}/runs}"
LOGS_DIR="${LOGS_DIR:-${RUNS_DIR}/logs}"
TAG_DIR="${TAG_DIR:-${PAPER5_ROOT}/datasets/TAG-PEDES}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-${PAPER5_ROOT}/checkpoints}"
CLIP_CKPT="${CLIP_CKPT:-${CHECKPOINTS_DIR}/ViT-B-16.pt}"
ENV_DIR="${ENV_DIR:-${PAPER5_ROOT}/envs/paper5}"
PYTHON_BIN="${PYTHON_BIN:-${ENV_DIR}/bin/python}"

SPLIT_IDS_FILE="${SPLIT_IDS_FILE:-${CODE_DIR}/splits/split_ids.json}"
MIN_FREE_GB="${MIN_FREE_GB:-20}"

PROBE_OUT_DIR="${PROBE_OUT_DIR:-${RUNS_DIR}/stage2_probe}"
ERRORS_OUT_DIR="${ERRORS_OUT_DIR:-${RUNS_DIR}/stage2_errors}"
PROBE_SEED="${PROBE_SEED:-0}"
PROBE_BATCH_SIZE="${PROBE_BATCH_SIZE:-128}"
PROBE_NUM_WORKERS="${PROBE_NUM_WORKERS:-4}"
ERRORS_SEED="${ERRORS_SEED:-0}"

# ---------- Expected SHA256 Checksums ----------
EXPECTED_CLIP_SHA256="5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
EXPECTED_TRAIN_SHA256="bf9d86bf3df91dee5c12c46503d806abcc6e875a7d824ac5ec3c86656d4b8588"
EXPECTED_TEST_SHA256="40d549b5669bcc46c98cb5a45ec5e4d79770899b90f5a4b92c8bf310d7b93b3b"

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

ensure_output_dir_absent() {
  local target_dir="$1"
  if [[ -e "${target_dir}" ]]; then
    die "Output directory already exists (refusing to overwrite): ${target_dir}"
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
  echo "==================== STAGE-2 PREFLIGHT CHECKS ===================="
  mkdir -p "${PAPER5_ROOT}" "${SPLITS_DIR}" "${RUNS_DIR}" "${LOGS_DIR}"
  [[ -d "${CODE_DIR}" ]] || die "Missing CODE_DIR: ${CODE_DIR}"
  [[ -x "${PYTHON_BIN}" ]] || die "Python executable not found or not executable: ${PYTHON_BIN}"
  echo "[CHECK] CODE_DIR: ${CODE_DIR}"
  echo "[CHECK] Code repo HEAD: $(git -C "${CODE_DIR}" rev-parse HEAD 2>/dev/null || echo 'not-a-git-repo')"

  materialize_and_verify_splits
  check_sha256 "${EXPECTED_TRAIN_SHA256}" "${TAG_DIR}/train_reid.json" "official train_reid.json"
  check_sha256 "${EXPECTED_TEST_SHA256}" "${TAG_DIR}/test_reid.json" "official test_reid.json"
  check_sha256 "${EXPECTED_CLIP_SHA256}" "${CLIP_CKPT}" "CLIP ViT-B-16.pt"
  check_python_and_gpu
  check_disk_space
  echo "==================== PREFLIGHT PASSED ===================="
}

run_with_log() {
  local subcmd="$1"
  shift
  mkdir -p "${LOGS_DIR}"
  local ts
  ts="$(date +%Y%m%d_%H%M%S)"
  local log_path="${LOGS_DIR}/stage2_${subcmd}_${ts}.log"
  echo "[LOG] Mirroring output to ${log_path}"
  "$@" 2>&1 | tee -a "${log_path}"
}

_do_check() {
  preflight_common
  echo "[CHECK] Running tests/test_stage2_diagnostics.py and tests/test_diag_stage1.py..."
  (
    cd "${CODE_DIR}"
    TAG_PEDES_DIR="${TAG_DIR}" CLIP_VIT_B16_PATH="${CLIP_CKPT}" \
    "${PYTHON_BIN}" -m pytest \
      tests/test_stage2_diagnostics.py \
      tests/test_diag_stage1.py \
      -v -rs
  )
  echo "[OK] Stage-2 check completed successfully."
}

cmd_check() {
  run_with_log "check" _do_check
}

_do_probe() {
  preflight_common
  ensure_output_dir_absent "${PROBE_OUT_DIR}"

  echo "[PROBE] Running scripts/build_attribute_probe.py -> ${PROBE_OUT_DIR}"
  cd "${CODE_DIR}"
  CUDA_VISIBLE_DEVICES=0 \
  OMP_NUM_THREADS=1 PYTHONHASHSEED="${PROBE_SEED}" \
  "${PYTHON_BIN}" "${CODE_DIR}/scripts/build_attribute_probe.py" \
    --fit_anno "${SPLITS_DIR}/fit_reid.json" \
    --dev_tune_anno "${SPLITS_DIR}/dev_tune_reid.json" \
    --image_dir "${TAG_DIR}" \
    --clip_checkpoint "${CLIP_CKPT}" \
    --out_dir "${PROBE_OUT_DIR}" \
    --seed "${PROBE_SEED}" \
    --batch_size "${PROBE_BATCH_SIZE}" \
    --num_workers "${PROBE_NUM_WORKERS}"
  echo "[OK] Probe completed: ${PROBE_OUT_DIR}"
}

cmd_probe() {
  ensure_output_dir_absent "${PROBE_OUT_DIR}"
  run_with_log "probe" _do_probe
}

find_single_seed_csv() {
  local seed_idx="$1"
  shopt -s nullglob
  local matches=( "${RUNS_DIR}"/*_diag_A0_seed"${seed_idx}"/per_query_dev_tune.csv )
  shopt -u nullglob
  if (( ${#matches[@]} != 1 )); then
    die "Expected exactly 1 per_query_dev_tune.csv matching ${RUNS_DIR}/*_diag_A0_seed${seed_idx}/per_query_dev_tune.csv, found ${#matches[@]}: ${matches[*]:-<none>}"
  fi
  echo "${matches[0]}"
}

_do_errors() {
  preflight_common
  ensure_output_dir_absent "${ERRORS_OUT_DIR}"

  local attr_table="${PROBE_OUT_DIR}/attr_table_dev_tune.json"
  require_file "${attr_table}" "dev-tune attribute table (run 'probe' first)"

  local csv_s0 csv_s1 csv_s2
  csv_s0="$(find_single_seed_csv 0)"
  csv_s1="$(find_single_seed_csv 1)"
  csv_s2="$(find_single_seed_csv 2)"
  echo "[ERRORS] Matched per_query_dev_tune.csv files:"
  echo "  seed0: ${csv_s0}"
  echo "  seed1: ${csv_s1}"
  echo "  seed2: ${csv_s2}"
  echo "[ERRORS] Attribute table: ${attr_table}"
  echo "[ERRORS] Output dir: ${ERRORS_OUT_DIR}"

  cd "${CODE_DIR}"
  OMP_NUM_THREADS=1 PYTHONHASHSEED="${ERRORS_SEED}" \
  "${PYTHON_BIN}" "${CODE_DIR}/scripts/analyze_top1_errors.py" \
    --per_query_csv "${csv_s0}" "${csv_s1}" "${csv_s2}" \
    --dev_tune_anno "${SPLITS_DIR}/dev_tune_reid.json" \
    --attr_table "${attr_table}" \
    --out_dir "${ERRORS_OUT_DIR}" \
    --seed "${ERRORS_SEED}"
  echo "[OK] Error analysis completed: ${ERRORS_OUT_DIR}"
}

cmd_errors() {
  ensure_output_dir_absent "${ERRORS_OUT_DIR}"
  run_with_log "errors" _do_errors
}

usage() {
  cat <<'EOF'
Usage: bash run_stage2_autodl.sh <subcommand>

Subcommands:
  check   Materialize splits, verify SHA256/GPU/env/disk, run test_stage2_diagnostics.py and test_diag_stage1.py.
  probe   Build frozen CLIP attribute probes on fit and evaluate dev-tune -> runs/stage2_probe.
  errors  Analyze top-1 errors for *_diag_A0_seed{0,1,2} using stage2_probe attr table -> runs/stage2_errors.
EOF
  exit 2
}

[[ $# -eq 1 ]] || usage
case "$1" in
  check)  cmd_check ;;
  probe)  cmd_probe ;;
  errors) cmd_errors ;;
  *)      usage ;;
esac
