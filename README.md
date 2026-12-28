# Words2Person

Training, evaluation, and reproducible split tooling for aerial-ground text-based person retrieval on TAG-PEDES (ViT-B/16 and ViT-L/14 CLIP backbones).

## Provenance & License

- **Upstream codebase**: Derived from [Flame-Chasers/TAG-PR](https://github.com/Flame-Chasers/TAG-PR) (*Text-based Aerial-Ground Person Retrieval*, AAAI 2026, [arXiv:2511.08369](https://arxiv.org/abs/2511.08369)), via [Yzh1130/TAG-PR-Reproduction](https://github.com/Yzh1130/TAG-PR-Reproduction) (`infra/exp-management`, base commit `1d8f5c37da6a9292d0ad1f9c6b1b357d74aa55fc`).
- **License notice**: The upstream repository [Flame-Chasers/TAG-PR](https://github.com/Flame-Chasers/TAG-PR) states in its `README.md` that the project is released under the MIT License, but does not include a standalone `LICENSE` file in its repository tree (verified against upstream commit `07de19aff6919a8f0e4bd0302f18938142d40594` and the live upstream repository root). Accordingly, this repository does not fabricate a standalone `LICENSE` file or third-party copyright header; see [NOTICE](NOTICE) for full attribution and preserved file-level notices.
- **Summary of main code changes over the base commit**:
  - Explicit annotation path arguments (`--train_anno_file`, `--dev_tune_anno_file`, `--dev_decide_anno_file`, `--eval_anno_file`, `--anno_dir`, `--image_dir`, `--clip_checkpoint`).
  - Reproducible split specification (`splits/split_ids.json`) and deterministic materializer (`scripts/materialize_splits.py`) with strict input/output SHA-256 verification.
  - Official test-set SHA-256 guard (`--allow_test_sanity` required with `--eval_only`), ID-level split boundary checks against `splits/split_ids.json`, `--final_full_train` guard, and checkpoint-bound `--locked_config` verification for held-out evaluation.
  - Controlled pairwise margin modes (`A0`–`A8`) in `misc/pair_margin.py` and `model/tbps_model_MoE.py`, strict pre-training attribute-table coverage validation, and structured English attribute parsing in `misc/text_attributes.py`.
  - Portable unit and end-to-end smoke tests under `tests/`.

## Environment

Tested environment (single GPU, RTX 5090 / CUDA 12.8):

- Python 3.10.12
- PyTorch 2.7.1 + torchvision 0.22.1 (CUDA 12.8)

### Installation (Two Steps)

Install PyTorch and torchvision from the official CUDA 12.8 wheel index first, then install the remaining packages from `requirements.txt`:

```bash
# Step 1: Install CUDA 12.8 builds of torch and torchvision
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

# Step 2: Install remaining project dependencies
pip install -r requirements.txt
```

## Data & Split Materialization

This repository does **not** ship dataset images, raw annotations, or pretrained weights.

1. Place official TAG-PEDES (`train_reid.json`, `test_reid.json`, and image subdirectories) under your dataset directory (e.g. `$TAG_PEDES_DIR`).
2. Place OpenAI CLIP `ViT-B-16.pt` under your checkpoints directory (e.g. `$CLIP_VIT_B16_PATH`).
3. Reconstruct the three split JSON files (`fit_reid.json`, `dev_tune_reid.json`, `dev_decide_reid.json`) locally from official `train_reid.json` and the tracked ID manifest `splits/split_ids.json`:

```bash
python scripts/materialize_splits.py \
  --train_anno /path/to/datasets/TAG-PEDES/train_reid.json \
  --split_ids splits/split_ids.json \
  --out_dir /path/to/splits
```

`materialize_splits.py` verifies both the official `train_reid.json` SHA-256 and all three output SHA-256 checksums, exiting with an error on any mismatch.

### AERI-PEDES Split Materialization

Reconstruct the five standardized AERI-PEDES JSON files (`aeri_fit_reid.json`, `aeri_dev_tune_reid.json`, `aeri_dev_decide_reid.json`, `aeri_train_full_reid.json`, `aeri_official_test_reid.json`) locally from official `train_caption.json`, `test_caption.json`, and `splits/aeri_split_ids.json`:

```bash
python scripts/materialize_aeri_splits.py \
  --train_anno /path/to/datasets/AERI-PEDES/train_caption.json \
  --test_anno /path/to/datasets/AERI-PEDES/test_caption.json \
  --split_ids splits/aeri_split_ids.json \
  --out_dir /path/to/aeri_splits
```

When running `main.py` on AERI-PEDES annotations, pass `--split_ids_file splits/aeri_split_ids.json` and set `--image_dir /path/to/datasets/AERI-PEDES`.

## Running Training & Evaluation

### Baseline Training (`A0`, evaluates `dev-tune` only)

```bash
CUDA_VISIBLE_DEVICES=0 \
RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 \
MASTER_ADDR=127.0.0.1 MASTER_PORT=29511 \
python main.py \
  --config config/config_diag_autodl.yaml \
  --exp_name baseline_a0_seed0 \
  --output_dir /path/to/runs \
  --anno_dir /path/to/datasets/TAG-PEDES \
  --image_dir /path/to/datasets/TAG-PEDES \
  --clip_checkpoint /path/to/checkpoints/ViT-B-16.pt \
  --train_anno_file /path/to/splits/fit_reid.json \
  --dev_tune_anno_file /path/to/splits/dev_tune_reid.json \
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
```

### Standalone `dev-decide` Evaluation (Locked Config Required)

`dev-decide` is blocked during training and may only be evaluated via `--eval_only` with `--locked_config`:

```bash
python main.py \
  --config config/config_diag_autodl.yaml \
  --exp_name eval_dev_decide \
  --output_dir /path/to/runs \
  --anno_dir /path/to/datasets/TAG-PEDES \
  --image_dir /path/to/datasets/TAG-PEDES \
  --clip_checkpoint /path/to/checkpoints/ViT-B-16.pt \
  --eval_only \
  --resume /path/to/checkpoint_last.pth \
  --train_anno_file /path/to/splits/fit_reid.json \
  --dev_tune_anno_file /path/to/splits/dev_tune_reid.json \
  --dev_decide_anno_file /path/to/splits/dev_decide_reid.json \
  --locked_config /path/to/locked_config.json \
  --disable_moe
```

### AutoDL Runner Scripts

`run_stage1_autodl.sh` provides three mutually exclusive subcommands (all paths overridable via environment variables):

```bash
bash run_stage1_autodl.sh check      # Materialize splits, verify SHA-256 / GPU / env / disk, run fast tests
bash run_stage1_autodl.sh sanity     # Deterministic argmax sanity check of a legacy checkpoint on official test
bash run_stage1_autodl.sh train_a0   # Train A0 seed 0 on fit (evaluates dev-tune only)
```

`run_stage2_autodl.sh` wraps the frozen CLIP attribute probe and dev-tune top-1 error analysis scripts:

```bash
bash run_stage2_autodl.sh check      # Materialize splits, verify SHA-256 / GPU / env / disk, run stage-1 & stage-2 tests
bash run_stage2_autodl.sh probe      # Run scripts/build_attribute_probe.py -> runs/stage2_probe
bash run_stage2_autodl.sh errors     # Run scripts/analyze_top1_errors.py on *_diag_A0_seed{0,1,2} -> runs/stage2_errors
```

Standalone script invocations:

```bash
python scripts/build_attribute_probe.py \
  --fit_anno /path/to/splits/fit_reid.json \
  --dev_tune_anno /path/to/splits/dev_tune_reid.json \
  --image_dir /path/to/datasets/TAG-PEDES \
  --clip_checkpoint /path/to/checkpoints/ViT-B-16.pt \
  --out_dir /path/to/runs/stage2_probe \
  --seed 0 --batch_size 128 --num_workers 4

python scripts/analyze_top1_errors.py \
  --per_query_csv /path/to/seed0/per_query_dev_tune.csv /path/to/seed1/per_query_dev_tune.csv /path/to/seed2/per_query_dev_tune.csv \
  --dev_tune_anno /path/to/splits/dev_tune_reid.json \
  --attr_table /path/to/runs/stage2_probe/attr_table_dev_tune.json \
  --out_dir /path/to/runs/stage2_errors \
  --seed 0
```

## Running Tests

Core unit tests run without external data or GPU (CPU uses `bfloat16` autocast):

```bash
python -m pytest tests/ -v
```

To also run optional dataset materialization and ViT-B/16 mini end-to-end tests, set:

```bash
export TAG_PEDES_DIR=/path/to/datasets/TAG-PEDES
export AERI_PEDES_DIR=/path/to/datasets/AERI-PEDES
export CLIP_VIT_B16_PATH=/path/to/checkpoints/ViT-B-16.pt
python -m pytest tests/ -v
```

## Citation

If you use the upstream TAG-CLIP architecture or TAG-PEDES dataset, please cite:

```bibtex
@article{zhou2025text,
  title={Text-based Aerial-Ground Person Retrieval},
  author={Zhou, Xinyu and Wu, Yu and Ma, Jiayao and Wang, Wenhao and Cao, Min and Ye, Mang},
  journal={arXiv preprint arXiv:2511.08369},
  year={2025}
}
```
