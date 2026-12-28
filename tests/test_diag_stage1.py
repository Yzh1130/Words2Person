"""Automated verification suite for split guards, pairwise margins (A0-A8), text attribute parsing,
and end-to-end mini runs.

Portability:
  - Contains NO hardcoded local paths.
  - Optional external inputs are supplied via environment variables:
      TAG_PEDES_DIR       : path to official TAG-PEDES directory (train_reid.json, test_reid.json)
      CLIP_VIT_B16_PATH   : path to OpenAI CLIP ViT-B-16.pt checkpoint
  - Tests requiring unavailable external assets explicitly skip with a clear reason.
  - Small-model tests run cleanly on CPU using bfloat16 autocast when CUDA is unavailable.
  - All test captions are hand-crafted synthetic sentences (never copied from dataset annotations).
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment import ExperimentDirectoryConflict, prepare_experiment_directory
from misc.pair_margin import (
    AttributeLookupTable,
    AttributeTableValidationError,
    PairMarginBuilder,
    apply_a8_balanced_logits,
    compute_a5_a6_score,
    compute_a8_row_balance_shift,
    compute_detailed_margin_diagnostics,
)
from misc.split_guard import (
    DEFAULT_SPLIT_IDS_PATH,
    DEV_DECIDE_ANNO_SHA256,
    OFFICIAL_TEST_ANNO_SHA256,
    DevDecideGuardError,
    LockedConfigValidationError,
    OfficialTestSetGuardError,
    SplitIDGuardError,
    check_annotation_file,
    current_git_commit,
    extract_checkpoint_locked_metadata,
    load_split_ids,
    sha256_file,
    validate_locked_config,
)
from misc.text_attributes import (
    SLOT_NAMES,
    SLOT_VOCAB,
    are_values_mutually_exclusive,
    build_mutex_matrices,
    encode_attributes_to_indices,
    parse_caption_attributes,
)
from model.tbps_model_MoE import CLIP
from scripts.materialize_splits import materialize_splits


def _env_path(var_name: str) -> Path | None:
    raw = os.environ.get(var_name, "").strip()
    return Path(raw).expanduser().resolve() if raw else None


TAG_PEDES_DIR = _env_path("TAG_PEDES_DIR")
CLIP_VIT_B16_PATH = _env_path("CLIP_VIT_B16_PATH")


def _make_toy_clip(
    margin_mode="A0",
    margin_strength=0.0,
    margin_max=0.0,
    attr_table=None,
    shuffle_seed=0,
    device=None,
):
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    class DummyVisual(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.conv1 = nn.Conv2d(3, d, kernel_size=1)
            self.proj = nn.Linear(d, d)
            self.position_grid_size = (2, 2)
            self.needs_positional_interpolation = False

        def forward(self, x, cam_id=None, training=False, return_dense=False):
            h = self.conv1(x).flatten(2).transpose(1, 2)
            dense = self.proj(h)
            cls = dense[:, 0, :]
            attn = torch.softmax(
                torch.ones(x.shape[0], dense.shape[1], dense.shape[1], device=x.device),
                dim=-1,
            )
            if return_dense:
                return cls, dense, {}, attn
            return cls, {}

    class DummyText(nn.Module):
        def __init__(self, d=16, ctx=16):
            super().__init__()
            self.context_length = ctx
            self.token_embedding = nn.Embedding(49408, d)
            self.proj = nn.Linear(d, d)

        def forward(self, tokens, return_dense=False, training=False):
            emb = self.token_embedding(tokens)
            dense = self.proj(emb)
            eos_idx = tokens.argmax(dim=-1)
            cls = dense[torch.arange(tokens.shape[0], device=tokens.device), eos_idx]
            attn = torch.softmax(
                torch.ones(tokens.shape[0], tokens.shape[1], tokens.shape[1], device=tokens.device),
                dim=-1,
            )
            if return_dense:
                return cls, dense, attn
            return cls, attn

    cfg = SimpleNamespace(
        device=device,
        expert_blocks=[],
        experiment=SimpleNamespace(
            view_prompt=False,
            nrw_mode="off",
            id=True,
            id_ratio=0.5,
            text_length=16,
            view_ratio=1.0,
            ortho_ratio=1.0,
            itc_block_size=0,
            dhn_margin=0.0,
            nitc_ratio=1.0,
            sdm_ratio=0.0,
            tal_ratio=0.0,
            tal_margin=0.1,
            tal_tau=0.02,
            ritc=True,
            ritc_eps=0.01,
            ritc_ratio=1.0,
            use_bridge=False,
            bridge_cv_ratio=0.0,
            bridge_tg_ratio=0.0,
            disable_moe=True,
            margin_mode=margin_mode,
            margin_strength=margin_strength,
            margin_max=margin_max,
            margin_attr_table=None,
            margin_shuffle_seed=shuffle_seed,
        ),
        model=SimpleNamespace(embed_dim=16, use_gather=False),
    )
    model = CLIP(cfg, DummyVisual(16), DummyText(16, 16), num_classes=6, eps=0.01).to(device)
    if attr_table is not None and model.pair_margin_builder is not None:
        model.pair_margin_builder.attr_table = attr_table
    return model


def _sample_toy_batch():
    torch.manual_seed(7)
    captions = [
        "a young male wearing a white t-shirt and black pants with white shoes",
        "a young female wearing a red jacket and blue jeans with black shoes",
        "an adult male wearing a black t-shirt and beige shorts with white sneakers",
        "a female wearing a white t-shirt and black pants carrying a backpack",
        "a male wearing a green hoodie and black pants wearing a red cap",
        "a female wearing a yellow top and blue skirt carrying a handbag",
    ]
    file_paths = [
        "G2APS/img_0.jpg",
        "G2APS/img_1.jpg",
        "AG-ReID.v2/img_2.jpg",
        "G2APS/img_3.jpg",
        "AG-ReID.v2/img_4.jpg",
        "Market/img_5.jpg",
    ]
    img_probs = {}
    for fp, cap in zip(file_paths, captions):
        slots = encode_attributes_to_indices(parse_caption_attributes(cap))
        p_dict = {}
        for slot in SLOT_NAMES:
            k = len(SLOT_VOCAB[slot])
            vec = np.full(k, 0.05 / max(1, k - 1), dtype=np.float32)
            if slots[slot] >= 0:
                vec[slots[slot]] = 0.95
            else:
                vec[:] = 1.0 / k
            p_dict[slot] = vec
        img_probs[fp] = p_dict
    table = AttributeLookupTable(image_prob_by_path=img_probs)

    batch = {
        "image": torch.randn(6, 3, 4, 4),
        "caption": captions,
        "cam_id": torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long),
        "id": torch.tensor([0, 1, 2, 0, 3, 4], dtype=torch.long),
        "domain_id": torch.tensor([1, 1, 0, 1, 0, 2], dtype=torch.long),
        "source_id": torch.tensor([1, 1, 0, 1, 0, 2], dtype=torch.long),
        "file_path": file_paths,
        "caption_id": torch.arange(6, dtype=torch.long),
        "caption_local_id": torch.zeros(6, dtype=torch.long),
        "text_word_len": torch.tensor([len(c.split()) for c in captions], dtype=torch.long),
    }
    return batch, table


def _write_synthetic_anno(path: Path, person_ids, split_tag="train"):
    entries = []
    for idx, pid in enumerate(person_ids):
        entries.append(
            {
                "id": int(pid),
                "file_path": f"G2APS/synth_{pid}_{idx}.jpg",
                "captions": [
                    f"synthetic caption for person {pid} wearing a blue jacket and black pants"
                ],
                "cam_id": idx % 2,
                "split": split_tag,
            }
        )
    path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return path


class Test1SplitIDGuardsAndMaterialize(unittest.TestCase):
    def test_tracked_split_ids_json_is_valid_and_disjoint(self):
        info = load_split_ids(DEFAULT_SPLIT_IDS_PATH)
        self.assertEqual(len(info["fit_ids"]), 3818)
        self.assertEqual(len(info["dev_tune_ids"]), 303)
        self.assertEqual(len(info["dev_decide_ids"]), 701)
        self.assertFalse(info["fit_ids"] & info["dev_tune_ids"])
        self.assertFalse(info["fit_ids"] & info["dev_decide_ids"])
        self.assertFalse(info["dev_tune_ids"] & info["dev_decide_ids"])

    def test_missing_or_incomplete_split_ids_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(SplitIDGuardError):
                load_split_ids(tmp_path / "does_not_exist.json")

            bad = tmp_path / "bad_split_ids.json"
            bad.write_text(
                json.dumps(
                    {
                        "seed": 1,
                        "official_train_sha256": "short",
                        "expected_split_sha256": {"fit": "a" * 64},
                        "splits": {"fit": [1], "dev_tune": [2], "dev_decide": [3]},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(SplitIDGuardError):
                load_split_ids(bad)

    def test_id_based_interception_rejects_resaved_subset_and_full_train(self):
        info = load_split_ids(DEFAULT_SPLIT_IDS_PATH)
        fit_sample = sorted(info["fit_ids"])[:4]
        tune_sample = sorted(info["dev_tune_ids"])[:4]
        decide_sample = sorted(info["dev_decide_ids"])[:4]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fit_file = _write_synthetic_anno(tmp_path / "fit_sub.json", fit_sample, "fit")
            tune_file = _write_synthetic_anno(tmp_path / "tune_sub.json", tune_sample, "dev-tune")
            # Re-saved dev-decide with different formatting & SHA256
            resaved_decide = tmp_path / "renamed_eval.json"
            resaved_decide.write_text(
                json.dumps(
                    [
                        {
                            "id": pid,
                            "file_path": f"G2APS/d_{pid}.jpg",
                            "captions": ["synthetic text"],
                            "cam_id": 0,
                        }
                        for pid in decide_sample
                    ],
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
            self.assertNotEqual(sha256_file(resaved_decide), DEV_DECIDE_ANNO_SHA256)

            # Tiny 2-person subset of dev-decide
            tiny_decide_subset = _write_synthetic_anno(
                tmp_path / "subset_2_ids.json", decide_sample[:2], "eval"
            )

            # Full-train-like file containing fit + dev_tune + dev_decide IDs
            full_train_like = _write_synthetic_anno(
                tmp_path / "official_train_like.json",
                fit_sample + tune_sample + decide_sample,
                "train",
            )

            # Training with pure fit & pure dev-tune passes
            check_annotation_file(fit_file, role="train", eval_only=False, split_ids_info=info)
            check_annotation_file(tune_file, role="dev_tune", eval_only=False, split_ids_info=info)

            # 1) Official train_reid-like file used directly for training MUST be rejected
            with self.assertRaises(SplitIDGuardError):
                check_annotation_file(
                    full_train_like, role="train", eval_only=False, split_ids_info=info
                )
            # Only permitted with final_full_train=True
            check_annotation_file(
                full_train_like,
                role="train",
                eval_only=False,
                final_full_train=True,
                split_ids_info=info,
            )
            # final_full_train=True rejects dev_tune / dev_decide
            with self.assertRaises(DevDecideGuardError):
                check_annotation_file(
                    tune_file,
                    role="dev_tune",
                    eval_only=False,
                    final_full_train=True,
                    split_ids_info=info,
                )

            # 2) Training annotation containing even 1 dev-tune ID MUST be rejected
            train_with_tune = _write_synthetic_anno(
                tmp_path / "train_leak_tune.json", fit_sample + tune_sample[:1], "train"
            )
            with self.assertRaises(SplitIDGuardError):
                check_annotation_file(
                    train_with_tune, role="train", eval_only=False, split_ids_info=info
                )

            # 3) dev-tune containing any fit or dev-decide ID MUST be rejected
            tune_with_fit = _write_synthetic_anno(
                tmp_path / "tune_leak_fit.json", tune_sample + fit_sample[:1], "dev-tune"
            )
            with self.assertRaises(SplitIDGuardError):
                check_annotation_file(
                    tune_with_fit, role="dev_tune", eval_only=False, split_ids_info=info
                )
            tune_with_decide = _write_synthetic_anno(
                tmp_path / "tune_leak_decide.json", tune_sample + decide_sample[:1], "dev-tune"
            )
            with self.assertRaises(DevDecideGuardError):
                check_annotation_file(
                    tune_with_decide, role="dev_tune", eval_only=False, split_ids_info=info
                )

            # 4) Re-saved dev-decide and 2-ID subset MUST be rejected in eval without locked_config
            for sneaky_file in (resaved_decide, tiny_decide_subset):
                for role in ("eval", "dev_tune", "dev_decide"):
                    with self.assertRaises(DevDecideGuardError):
                        check_annotation_file(
                            sneaky_file,
                            role=role,
                            eval_only=True,
                            allow_dev_decide=False,
                            split_ids_info=info,
                        )
                # Permitted ONLY when allow_dev_decide=True (after locked_config verification)
                check_annotation_file(
                    sneaky_file,
                    role="eval",
                    eval_only=True,
                    allow_dev_decide=True,
                    split_ids_info=info,
                )

    def test_materialize_splits_synthetic_roundtrip_and_sha_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_train = [
                {"id": 10, "file_path": "G2APS/a.jpg", "captions": ["synthetic person a"], "cam_id": 0, "split": "train"},
                {"id": 20, "file_path": "G2APS/b.jpg", "captions": ["synthetic person b"], "cam_id": 1, "split": "train"},
                {"id": 30, "file_path": "G2APS/c.jpg", "captions": ["synthetic person c"], "cam_id": 0, "split": "train"},
                {"id": 99, "file_path": "G2APS/excluded.jpg", "captions": ["excluded person"], "cam_id": 1, "split": "train"},
            ]
            train_path = tmp_path / "train_reid.json"
            train_path.write_text(json.dumps(raw_train, indent=2), encoding="utf-8")

            # Compute expected SHAs under exact CRLF serialization
            expected = {}
            for key, tag, row in (
                ("fit", "fit", raw_train[0]),
                ("dev_tune", "dev-tune", raw_train[1]),
                ("dev_decide", "dev-decide", raw_train[2]),
            ):
                p = tmp_path / f"ref_{key}.json"
                item = dict(row)
                item["split"] = tag
                with p.open("w", encoding="utf-8", newline="\r\n") as fh:
                    fh.write(json.dumps([item], ensure_ascii=False, indent=2) + "\n")
                expected[key] = sha256_file(p)

            spec_path = tmp_path / "split_ids.json"
            spec = {
                "seed": 123,
                "official_train_sha256": sha256_file(train_path),
                "expected_split_sha256": expected,
                "splits": {"fit": [10], "dev_tune": [20], "dev_decide": [30]},
            }
            spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

            out_dir = tmp_path / "materialized"
            res = materialize_splits(train_path, spec_path, out_dir)
            self.assertEqual(res["splits"]["fit"]["sha256"], expected["fit"])
            self.assertEqual(res["splits"]["dev_tune"]["sha256"], expected["dev_tune"])
            self.assertEqual(res["splits"]["dev_decide"]["sha256"], expected["dev_decide"])

            # Tampered expected output SHA256 must fail
            bad_spec = copy.deepcopy(spec)
            bad_spec["expected_split_sha256"]["dev_decide"] = "0" * 64
            bad_spec_path = tmp_path / "bad_spec.json"
            bad_spec_path.write_text(json.dumps(bad_spec), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                materialize_splits(train_path, bad_spec_path, tmp_path / "out_bad")

    def test_official_dataset_materialize_and_test_guard(self):
        if TAG_PEDES_DIR is None or not (TAG_PEDES_DIR / "train_reid.json").is_file():
            self.skipTest("TAG_PEDES_DIR environment variable not set or missing train_reid.json")
        official_test = TAG_PEDES_DIR / "test_reid.json"
        if not official_test.is_file():
            self.skipTest(f"Missing official test_reid.json in {TAG_PEDES_DIR}")

        # Verify official test guard
        with self.assertRaises(OfficialTestSetGuardError):
            check_annotation_file(official_test, role="eval", eval_only=True, allow_test_sanity=False)
        with self.assertRaises(OfficialTestSetGuardError):
            check_annotation_file(official_test, role="train", eval_only=True, allow_test_sanity=True)
        sha, is_off = check_annotation_file(
            official_test, role="eval", eval_only=True, allow_test_sanity=True
        )
        self.assertTrue(is_off)
        self.assertEqual(sha, OFFICIAL_TEST_ANNO_SHA256)

        # Verify official train_reid.json is rejected directly during normal training
        with self.assertRaises(SplitIDGuardError):
            check_annotation_file(TAG_PEDES_DIR / "train_reid.json", role="train", eval_only=False)

        # Materialize all 3 splits into temp dir and verify exact SHA256s
        with tempfile.TemporaryDirectory() as tmp:
            res = materialize_splits(
                TAG_PEDES_DIR / "train_reid.json", DEFAULT_SPLIT_IDS_PATH, Path(tmp)
            )
            self.assertEqual(
                res["splits"]["fit"]["sha256"],
                "c0e127b0a81a52e542577a3f70d2e851e6a812a75111d397febf80a3ddc126af",
            )
            self.assertEqual(
                res["splits"]["dev_tune"]["sha256"],
                "5d0557e7142e4d0b7ebac7f41eca0a458216a8d92b03f493b8e687e0a8a99b01",
            )
            self.assertEqual(
                res["splits"]["dev_decide"]["sha256"],
                "a219f8f42b821519ccfa31e495eeabfcb16337938337e69d06f3fe1f28d0e619",
            )

    def test_final_full_train_passes_cli_validation_and_normal_train_missing_dev_tune_fails(self):
        from misc.data import build_pedes_data
        from misc.utils import parse_config

        cfg_path = ROOT / "config" / "config_diag_autodl.yaml"
        raw_cfg = parse_config(str(cfg_path))
        self.assertIsNone(raw_cfg.dev_tune_anno_file)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "runs"

            # 1) --final_full_train with config_diag_autodl.yaml passes CLI validation cleanly
            proc_full = subprocess.run(
                [
                    sys.executable, str(ROOT / "main.py"),
                    "--config", str(cfg_path),
                    "--exp_name", "dry_final_full_train",
                    "--output_dir", str(out_dir),
                    "--final_full_train",
                    "--dry_run",
                ],
                cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
            )
            self.assertEqual(
                proc_full.returncode, 0,
                f"Expected --final_full_train --dry_run to succeed; STDERR:\n{proc_full.stderr}",
            )

            # 2) Normal training with config_diag_autodl.yaml (missing dev_tune_anno_file) MUST fail
            proc_missing = subprocess.run(
                [
                    sys.executable, str(ROOT / "main.py"),
                    "--config", str(cfg_path),
                    "--exp_name", "dry_missing_dev_tune",
                    "--output_dir", str(out_dir),
                    "--dry_run",
                ],
                cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
            )
            self.assertNotEqual(proc_missing.returncode, 0)
            self.assertIn("dev_tune_anno_file", proc_missing.stderr + proc_missing.stdout)

            # 3) Direct build_pedes_data call without dev_tune during normal training MUST fail
            raw_cfg.anno_dir = str(tmp)
            raw_cfg.image_dir = str(tmp)
            raw_cfg.train_anno_file = str(Path(tmp) / "dummy_train.json")
            raw_cfg.dev_tune_anno_file = None
            raw_cfg.dev_decide_anno_file = None
            raw_cfg.eval_anno_file = None
            with self.assertRaises(SplitIDGuardError):
                build_pedes_data(raw_cfg, eval_only=False, final_full_train=False)


class Test2LockedConfigCheckpointBinding(unittest.TestCase):
    def test_checkpoint_binding_seed_mismatch_unlisted_and_missing_config(self):
        head = current_git_commit(ROOT)
        fit_sha = "1" * 64
        tune_sha = "2" * 64
        decide_sha = "3" * 64

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Create a valid checkpoint with saved config
            ckpt_cfg = {
                "misc": {"seed": 0},
                "schedule": {"epoch": 10},
                "experiment": {
                    "margin_mode": "A6",
                    "margin_strength": 0.02,
                    "margin_max": 0.04,
                },
            }
            ckpt_good = tmp_path / "ckpt_a6_s0.pth"
            torch.save(
                {"model": {}, "config": ckpt_cfg, "epoch": 10, "train_git_commit": head},
                ckpt_good,
            )
            ckpt_good_sha = sha256_file(ckpt_good)

            # Create a checkpoint WITHOUT saved config
            ckpt_no_cfg = tmp_path / "ckpt_no_cfg.pth"
            torch.save({"model": {}, "epoch": 10}, ckpt_no_cfg)
            with self.assertRaises(LockedConfigValidationError):
                extract_checkpoint_locked_metadata(ckpt_no_cfg)

            meta = extract_checkpoint_locked_metadata(ckpt_good)
            self.assertEqual(meta["control"], "A6")
            self.assertEqual(meta["seed"], 0)
            self.assertEqual(meta["checkpoint_sha256"], ckpt_good_sha)

            locked_payload = {
                "git_commit": head,
                "split_sha256": {
                    "fit": fit_sha,
                    "dev_tune": tune_sha,
                    "dev_decide": decide_sha,
                },
                "controls": {
                    "A0": {"margin_strength": 0.0, "margin_max": 0.0},
                    "A6": {"margin_strength": 0.02, "margin_max": 0.04},
                },
                "checkpoints": [
                    {
                        "control": "A6",
                        "seed": 0,
                        "checkpoint_sha256": ckpt_good_sha,
                        "train_git_commit": head,
                        "train_epochs": 10,
                    }
                ],
            }
            locked_path = tmp_path / "locked.json"
            locked_path.write_text(json.dumps(locked_payload), encoding="utf-8")

            # Valid case passes
            res = validate_locked_config(
                locked_path,
                dev_decide_sha256=decide_sha,
                checkpoint_sha256=meta["checkpoint_sha256"],
                margin_mode=meta["control"],
                seed=meta["seed"],
                margin_strength=meta["margin_strength"],
                margin_max=meta["margin_max"],
                train_epochs=meta["train_epochs"],
                train_git_commit=meta["train_git_commit"],
                repo_root=ROOT,
                fit_sha256=fit_sha,
                dev_tune_sha256=tune_sha,
            )
            self.assertEqual(res["matched_checkpoint"]["checkpoint_sha256"], ckpt_good_sha)

            # 1) Unlisted checkpoint MUST be rejected
            with self.assertRaises(LockedConfigValidationError):
                validate_locked_config(
                    locked_path,
                    dev_decide_sha256=decide_sha,
                    checkpoint_sha256="f" * 64,
                    margin_mode="A6",
                    seed=0,
                    margin_strength=0.02,
                    margin_max=0.04,
                    train_epochs=10,
                    train_git_commit=head,
                    repo_root=ROOT,
                )

            # 2) Seed mismatch MUST be rejected
            with self.assertRaises(LockedConfigValidationError):
                validate_locked_config(
                    locked_path,
                    dev_decide_sha256=decide_sha,
                    checkpoint_sha256=ckpt_good_sha,
                    margin_mode="A6",
                    seed=1,
                    margin_strength=0.02,
                    margin_max=0.04,
                    train_epochs=10,
                    train_git_commit=head,
                    repo_root=ROOT,
                )

            # 3) Control mismatch MUST be rejected
            with self.assertRaises(LockedConfigValidationError):
                validate_locked_config(
                    locked_path,
                    dev_decide_sha256=decide_sha,
                    checkpoint_sha256=ckpt_good_sha,
                    margin_mode="A0",
                    seed=0,
                    margin_strength=0.0,
                    margin_max=0.0,
                    train_epochs=10,
                    train_git_commit=head,
                    repo_root=ROOT,
                )

    def test_missing_train_epochs_and_missing_train_git_commit_are_rejected(self):
        head = current_git_commit(ROOT)
        fit_sha = "1" * 64
        tune_sha = "2" * 64
        decide_sha = "3" * 64

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Case A: checkpoint missing train_epochs (neither epoch nor schedule.epoch)
            ckpt_no_epochs = tmp_path / "ckpt_no_epochs.pth"
            torch.save(
                {
                    "model": {},
                    "config": {
                        "misc": {"seed": 0, "train_git_commit": head},
                        "schedule": {},
                        "experiment": {
                            "margin_mode": "A0",
                            "margin_strength": 0.0,
                            "margin_max": 0.0,
                        },
                    },
                },
                ckpt_no_epochs,
            )
            with self.assertRaises(LockedConfigValidationError) as ctx_ep:
                extract_checkpoint_locked_metadata(ckpt_no_epochs)
            self.assertIn("train_epochs", str(ctx_ep.exception))

            # Case B: checkpoint missing train_git_commit (neither top-level nor config.misc.train_git_commit)
            ckpt_no_commit = tmp_path / "ckpt_no_commit.pth"
            torch.save(
                {
                    "model": {},
                    "epoch": 10,
                    "config": {
                        "misc": {"seed": 0},
                        "schedule": {"epoch": 10},
                        "experiment": {
                            "margin_mode": "A0",
                            "margin_strength": 0.0,
                            "margin_max": 0.0,
                        },
                    },
                },
                ckpt_no_commit,
            )
            with self.assertRaises(LockedConfigValidationError) as ctx_cm:
                extract_checkpoint_locked_metadata(ckpt_no_commit)
            self.assertIn("train_git_commit", str(ctx_cm.exception))

            # Also verify validate_locked_config itself rejects None train_epochs or train_git_commit
            dummy_sha = sha256_file(ckpt_no_epochs)
            locked_path = tmp_path / "locked.json"
            locked_path.write_text(
                json.dumps(
                    {
                        "git_commit": head,
                        "split_sha256": {
                            "fit": fit_sha,
                            "dev_tune": tune_sha,
                            "dev_decide": decide_sha,
                        },
                        "controls": {"A0": {"margin_strength": 0.0, "margin_max": 0.0}},
                        "checkpoints": [
                            {
                                "control": "A0",
                                "seed": 0,
                                "checkpoint_sha256": dummy_sha,
                                "train_git_commit": head,
                                "train_epochs": 10,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(LockedConfigValidationError) as ctx_val_ep:
                validate_locked_config(
                    locked_path,
                    dev_decide_sha256=decide_sha,
                    checkpoint_sha256=dummy_sha,
                    margin_mode="A0",
                    seed=0,
                    margin_strength=0.0,
                    margin_max=0.0,
                    train_epochs=None,
                    train_git_commit=head,
                    repo_root=ROOT,
                )
            self.assertIn("train_epochs", str(ctx_val_ep.exception))

            with self.assertRaises(LockedConfigValidationError) as ctx_val_cm:
                validate_locked_config(
                    locked_path,
                    dev_decide_sha256=decide_sha,
                    checkpoint_sha256=dummy_sha,
                    margin_mode="A0",
                    seed=0,
                    margin_strength=0.0,
                    margin_max=0.0,
                    train_epochs=10,
                    train_git_commit=None,
                    repo_root=ROOT,
                )
            self.assertIn("train_git_commit", str(ctx_val_cm.exception))


class Test3AttributeTableStrictValidation(unittest.TestCase):
    def test_missing_table_mismatched_path_and_missing_one_image_fail(self):
        batch, table = _sample_toy_batch()
        ids = batch["id"]
        src = batch["source_id"]

        # 1) Empty attribute table MUST error for A5-A8 when strength > 0
        empty_table = AttributeLookupTable()
        for mode in ("A5", "A6", "A7", "A8"):
            builder = PairMarginBuilder(mode=mode, strength=0.02, m_max=0.04, attr_table=empty_table)
            with self.assertRaises(AttributeTableValidationError):
                builder.build(
                    ids=ids,
                    source_ids=src,
                    captions=batch["caption"],
                    file_paths=batch["file_path"],
                    caption_local_ids=batch["caption_local_id"].tolist(),
                )

        # 2) Path mismatch MUST error in both validate_coverage and get_batch_image_probs
        wrong_paths = [f"WRONG_PREFIX/{i}.jpg" for i in range(len(batch["file_path"]))]
        with self.assertRaises(AttributeTableValidationError) as ctx_mismatch:
            table.validate_coverage(wrong_paths)
        self.assertIn("6/6", str(ctx_mismatch.exception))
        with self.assertRaises(AttributeTableValidationError):
            table.get_batch_image_probs(wrong_paths, torch.device("cpu"))

        # 3) Missing even 1 image MUST error and report missing count + path
        partial_probs = dict(table.image_prob_by_path)
        removed_fp = batch["file_path"][-1]
        del partial_probs[removed_fp]
        partial_table = AttributeLookupTable(image_prob_by_path=partial_probs)
        with self.assertRaises(AttributeTableValidationError) as ctx_one:
            partial_table.validate_coverage(batch["file_path"])
        self.assertIn("1/6", str(ctx_one.exception))
        self.assertIn(removed_fp, str(ctx_one.exception))
        with self.assertRaises(AttributeTableValidationError):
            partial_table.get_batch_image_probs(batch["file_path"], torch.device("cpu"))

        # 4) Invalid probability values (NaN, >1.0, wrong length) MUST error
        bad_nan = copy.deepcopy(table.image_prob_by_path)
        bad_nan[batch["file_path"][0]]["hat"] = np.array([float("nan"), 0.5], dtype=np.float32)
        with self.assertRaises(AttributeTableValidationError):
            AttributeLookupTable(image_prob_by_path=bad_nan).validate_coverage(batch["file_path"])

        bad_range = copy.deepcopy(table.image_prob_by_path)
        bad_range[batch["file_path"][0]]["hat"] = np.array([1.2, -0.2], dtype=np.float32)
        with self.assertRaises(AttributeTableValidationError):
            AttributeLookupTable(image_prob_by_path=bad_range).validate_coverage(batch["file_path"])

        bad_len = copy.deepcopy(table.image_prob_by_path)
        bad_len[batch["file_path"][0]]["hat"] = np.array([0.5, 0.3, 0.2], dtype=np.float32)
        with self.assertRaises(AttributeTableValidationError):
            AttributeLookupTable(image_prob_by_path=bad_len).validate_coverage(batch["file_path"])

        # 5) Full coverage passes and returns 100% summary
        cov = table.validate_coverage(batch["file_path"])
        self.assertEqual(cov["coverage_rate"], 1.0)
        self.assertEqual(cov["missing_images"], 0)
        self.assertEqual(cov["covered_images"], 6)


class Test4ParityWithBaselineAndZeroStrength(unittest.TestCase):
    def _run_forward_backward(self, model, batch):
        model.zero_grad()
        use_cuda = str(model.config.device).startswith("cuda")
        if use_cuda:
            ctx = torch.autocast(device_type="cuda")
        else:
            ctx = torch.autocast(device_type="cpu", dtype=torch.bfloat16)
        with ctx:
            ret = model(batch, alpha=0.5, training=True)
            loss = sum(v for k, v in ret.items() if "loss" in k)
        loss.backward()
        grads = {
            name: p.grad.detach().cpu().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        return float(loss.detach().item()), {
            k: float(v.detach().item() if torch.is_tensor(v) else v)
            for k, v in ret.items()
            if "loss" in k
        }, grads

    def test_a0_matches_original_baseline_exactly(self):
        batch, table = _sample_toy_batch()
        torch.manual_seed(2026)
        base_model = _make_toy_clip(margin_mode="A0", margin_strength=0.0)
        delattr(base_model.config.experiment, "margin_mode")
        delattr(base_model.config.experiment, "margin_strength")
        base_model.pair_margin_builder = None

        a0_model = _make_toy_clip(margin_mode="A0", margin_strength=0.0, attr_table=table)
        a0_model.load_state_dict(copy.deepcopy(base_model.state_dict()))

        torch.manual_seed(99)
        base_loss, base_parts, base_grads = self._run_forward_backward(base_model, batch)
        torch.manual_seed(99)
        a0_loss, a0_parts, a0_grads = self._run_forward_backward(a0_model, batch)

        self.assertEqual(base_loss, a0_loss)
        self.assertEqual(base_parts, a0_parts)
        for name in base_grads:
            self.assertTrue(torch.equal(base_grads[name], a0_grads[name]), name)

    def test_cpu_bfloat16_autocast_runs_without_gpu(self):
        batch, table = _sample_toy_batch()
        torch.manual_seed(2026)
        a0_cpu = _make_toy_clip(margin_mode="A0", margin_strength=0.0, attr_table=table, device="cpu")
        a6_cpu = _make_toy_clip(margin_mode="A6", margin_strength=0.05, margin_max=0.08, attr_table=table, device="cpu")
        a8_cpu = _make_toy_clip(margin_mode="A8", margin_strength=0.05, margin_max=0.08, attr_table=table, device="cpu")
        a6_cpu.load_state_dict(copy.deepcopy(a0_cpu.state_dict()))
        a8_cpu.load_state_dict(copy.deepcopy(a0_cpu.state_dict()))

        for mdl in (a0_cpu, a6_cpu, a8_cpu):
            torch.manual_seed(17)
            loss, _, grads = self._run_forward_backward(mdl, batch)
            self.assertTrue(np.isfinite(loss))
            self.assertGreater(len(grads), 0)

    def test_all_a1_to_a8_at_zero_strength_equal_a0(self):
        batch, table = _sample_toy_batch()
        torch.manual_seed(2026)
        a0_model = _make_toy_clip(margin_mode="A0", margin_strength=0.0, attr_table=table)
        init_state = copy.deepcopy(a0_model.state_dict())

        torch.manual_seed(123)
        ref_loss, ref_parts, ref_grads = self._run_forward_backward(a0_model, batch)

        for mode in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"):
            m_model = _make_toy_clip(
                margin_mode=mode,
                margin_strength=0.0,
                margin_max=0.08,
                attr_table=table,
                shuffle_seed=42,
            )
            m_model.load_state_dict(copy.deepcopy(init_state))
            torch.manual_seed(123)
            loss, parts, grads = self._run_forward_backward(m_model, batch)
            self.assertEqual(loss, ref_loss, f"{mode} strength=0 loss differs")
            self.assertEqual(parts, ref_parts, f"{mode} strength=0 parts differ")
            for name in ref_grads:
                self.assertTrue(torch.equal(grads[name], ref_grads[name]), f"{mode}:{name}")


class Test5MarginPropertiesA5DirectionA8AndDiagnostics(unittest.TestCase):
    def test_pos_zero_detached_a6_symmetry_and_a7_distribution(self):
        batch, table = _sample_toy_batch()
        ids = batch["id"]
        src = batch["source_id"]
        pos_mask = ids.view(-1, 1).eq(ids.view(1, -1))
        neg_mask = ~pos_mask
        same_src_neg = neg_mask & src.view(-1, 1).eq(src.view(1, -1))
        cross_src_neg = neg_mask & ~src.view(-1, 1).eq(src.view(1, -1))

        margins = {}
        for mode in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"):
            builder = PairMarginBuilder(
                mode=mode, strength=0.05, m_max=0.08, attr_table=table, shuffle_seed=20261228
            )
            m, _ = builder.build(
                ids=ids,
                source_ids=src,
                captions=batch["caption"],
                file_paths=batch["file_path"],
                caption_local_ids=batch["caption_local_id"].tolist(),
                text_word_lens=batch["text_word_len"],
            )
            self.assertIsNotNone(m)
            self.assertFalse(m.requires_grad)
            self.assertTrue(torch.equal(m[pos_mask], torch.zeros_like(m[pos_mask])))
            self.assertLessEqual(float(m.max().item()), 0.08 + 1e-7)
            margins[mode] = m

        self.assertTrue(torch.allclose(margins["A6"], margins["A6"].t(), atol=0.0))
        self.assertTrue(torch.equal(margins["A8"], margins["A6"]))
        self.assertTrue(torch.allclose(margins["A7"], margins["A7"].t(), atol=0.0))
        self.assertTrue(
            torch.equal(torch.sort(margins["A7"].flatten())[0], torch.sort(margins["A6"].flatten())[0])
        )
        self.assertTrue(
            torch.equal(
                torch.sort(margins["A7"][same_src_neg])[0],
                torch.sort(margins["A6"][same_src_neg])[0],
            )
        )
        self.assertTrue(
            torch.equal(
                torch.sort(margins["A7"][cross_src_neg])[0],
                torch.sort(margins["A6"][cross_src_neg])[0],
            )
        )

    def test_a5_direction_uses_image_side_in_both_i2t_and_t2i(self):
        mutex = {
            slot: torch.tensor(mat, dtype=torch.bool)
            for slot, mat in build_mutex_matrices().items()
        }
        w_idx = SLOT_VOCAB["upper_color"].index("white")
        k_idx = SLOT_VOCAB["upper_color"].index("black")
        num_c = len(SLOT_VOCAB["upper_color"])

        text_slots = {slot: torch.full((2,), -1, dtype=torch.long) for slot in SLOT_NAMES}
        text_slots["upper_color"] = torch.tensor([w_idx, k_idx], dtype=torch.long)
        image_probs = {
            slot: torch.zeros((2, len(SLOT_VOCAB[slot])), dtype=torch.float32)
            for slot in SLOT_NAMES
        }
        p = torch.zeros((2, num_c), dtype=torch.float32)
        p[0, w_idx], p[0, k_idx] = 0.9, 0.1
        p[1, k_idx], p[1, w_idx] = 0.3, 0.5
        image_probs["upper_color"] = p

        m_i2t = compute_a5_a6_score(text_slots, image_probs, mutex, two_sided=False) * 0.1
        self.assertAlmostEqual(float(m_i2t[0, 1].item()), 0.08, places=6)
        self.assertAlmostEqual(float(m_i2t[1, 0].item()), 0.0, places=6)

        model = _make_toy_clip(device="cpu")
        img_f = F.normalize(torch.tensor([[1.0, 0.2], [0.2, 1.0]]), dim=-1)
        txt_f = F.normalize(torch.tensor([[0.9, 0.3], [0.1, 0.95]]), dim=-1)
        scale = torch.tensor(10.0)
        targets = torch.eye(2)

        cos_i2t = img_f @ txt_f.t()
        cos_t2i = txt_f @ img_f.t()
        expected_i2t = scale * (cos_i2t + m_i2t)
        expected_t2i = scale * (cos_t2i + m_i2t.t())
        self.assertAlmostEqual(float((expected_t2i[1, 0] - scale * cos_t2i[1, 0]).item()), 0.8, places=6)
        self.assertAlmostEqual(float((expected_t2i[0, 1] - scale * cos_t2i[0, 1]).item()), 0.0, places=6)

        loss_ref = 0.5 * (
            -torch.sum(F.log_softmax(expected_i2t, dim=1) * targets, dim=1).mean()
            - torch.sum(F.log_softmax(expected_t2i, dim=1) * targets, dim=1).mean()
        )
        loss_actual = model.calc_contrastive_pair_margin(
            img_f, txt_f, img_f.detach(), txt_f.detach(),
            img_f, txt_f, img_f.detach(), txt_f.detach(),
            targets, alpha=0.0, logit_scale=scale, pair_margin=m_i2t,
        )
        self.assertTrue(torch.allclose(loss_actual, loss_ref, atol=1e-6))

    def test_a8_numerical_example_and_same_forward_balancing(self):
        logits = torch.tensor(
            [[5.4, 4.5, 5.0, 2.0], [3.0, 2.0, 1.0, 4.0]], dtype=torch.float32
        )
        margin_logits = torch.tensor(
            [[0.0, 0.75, 0.10, 0.50], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32
        )
        neg_mask = torch.tensor(
            [[False, True, True, True], [False, False, False, False]], dtype=torch.bool
        )
        c = compute_a8_row_balance_shift(logits, margin_logits, neg_mask)
        self.assertFalse(c.requires_grad)
        self.assertAlmostEqual(float(c[0, 0].item()), 0.40014, places=5)
        self.assertEqual(float(c[1, 0].item()), 0.0)
        p_a6 = F.softmax(logits + margin_logits, dim=1)
        p_a8 = F.softmax(logits + neg_mask.float() * c, dim=1)
        self.assertAlmostEqual(float(p_a8[0, 0].item()), 0.37643, places=5)
        self.assertAlmostEqual(float(p_a8[0, 0].item()), float(p_a6[0, 0].item()), places=6)

        torch.manual_seed(2026)
        b = 6
        ids = torch.tensor([0, 1, 2, 0, 3, 4], dtype=torch.long)
        neg_m = ~ids.view(-1, 1).eq(ids.view(1, -1))
        pos_m = ~neg_m
        img_g = F.normalize(torch.randn(b, 16), dim=-1).requires_grad_(True)
        txt_g = F.normalize(torch.randn(b, 16), dim=-1).requires_grad_(True)
        img_t = F.normalize(torch.randn(b, 32), dim=-1).requires_grad_(True)
        txt_t = F.normalize(torch.randn(b, 32), dim=-1).requires_grad_(True)
        scale = torch.tensor(14.2857, requires_grad=True)
        raw = torch.rand(b, b) * 0.06
        a6_m = (0.5 * (raw + raw.t()) * neg_m.float()).detach()

        c_vals = []
        for im, tx in ((img_g, txt_g), (img_t, txt_t)):
            for cos_mat, m_mat, nm, pm in (
                (im @ tx.t(), a6_m, neg_m, pos_m),
                (tx @ im.t(), a6_m.t(), neg_m.t(), pos_m.t()),
            ):
                logits_a6 = scale * (cos_mat + m_mat)
                logits_a8, c_shift = apply_a8_balanced_logits(cos_mat, m_mat, nm, scale)
                self.assertFalse(c_shift.requires_grad)
                c_vals.append(c_shift)
                self.assertTrue(torch.allclose(logits_a8[pm], (scale * cos_mat)[pm], atol=1e-6))
                self.assertTrue(
                    torch.allclose(
                        (torch.exp(logits_a6) * nm.float()).sum(dim=1),
                        (torch.exp(logits_a8) * nm.float()).sum(dim=1),
                        rtol=1e-5, atol=1e-5,
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        F.softmax(logits_a6, dim=1)[pm],
                        F.softmax(logits_a8, dim=1)[pm],
                        rtol=1e-5, atol=1e-5,
                    )
                )
        self.assertFalse(torch.allclose(c_vals[0], c_vals[2]))

    def test_detailed_margin_diagnostics(self):
        ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        neg_mask = ~ids.view(-1, 1).eq(ids.view(1, -1))
        m4 = torch.tensor(
            [[0.0, 0.04, 0.02, 0.01], [0.04, 0.0, 0.02, 0.01], [0.02, 0.02, 0.0, 0.04], [0.01, 0.01, 0.04, 0.0]]
        )
        m5 = torch.tensor(
            [[0.0, 0.01, 0.04, 0.02], [0.04, 0.0, 0.02, 0.01], [0.02, 0.02, 0.0, 0.04], [0.01, 0.01, 0.04, 0.0]]
        )
        m6 = torch.tensor(
            [[0.0, 0.01, 0.02, 0.04], [0.01, 0.0, 0.02, 0.01], [0.02, 0.02, 0.0, 0.04], [0.04, 0.01, 0.04, 0.0]]
        )
        cos = torch.tensor(
            [[1.0, 0.1, 0.2, 0.9], [0.9, 1.0, 0.1, 0.2], [0.1, 0.2, 1.0, 0.9], [0.2, 0.1, 0.9, 1.0]]
        )
        stats = compute_detailed_margin_diagnostics(
            margin_i2t=m6, neg_mask=neg_mask, m_max=0.04,
            cos_i2t=cos, cos_t2i=cos.t(), a4_margin=m4, a5_margin_i2t=m5, a6_margin=m6, topk=1,
        )
        self.assertAlmostEqual(stats["margin_nonzero_ratio"], 1.0, places=6)
        self.assertAlmostEqual(stats["margin_at_cap_ratio"], 4.0 / 12.0, places=6)
        self.assertGreater(stats["top_neg_disagree_a4_a5"], 0.0)
        self.assertGreater(stats["top_neg_disagree_a4_a6"], 0.0)
        self.assertGreater(stats["top_neg_disagree_a5_a6"], 0.0)
        self.assertAlmostEqual(stats["margin_top10_sim_share_i2t"], 0.13 / 0.28, places=5)


class Test6HandCraftedA6AndTextAttributeParser(unittest.TestCase):
    def test_handcrafted_a6_micro_examples(self):
        mutex = {
            slot: torch.tensor(mat, dtype=torch.bool)
            for slot, mat in build_mutex_matrices().items()
        }
        w_idx = SLOT_VOCAB["upper_color"].index("white")
        k_idx = SLOT_VOCAB["upper_color"].index("black")
        n_idx = SLOT_VOCAB["upper_color"].index("navy")
        num_c = len(SLOT_VOCAB["upper_color"])

        text_slots = {slot: torch.full((5,), -1, dtype=torch.long) for slot in SLOT_NAMES}
        text_slots["upper_color"] = torch.tensor([w_idx, k_idx, k_idx, -1, n_idx], dtype=torch.long)
        image_probs = {
            slot: torch.zeros((5, len(SLOT_VOCAB[slot])), dtype=torch.float32)
            for slot in SLOT_NAMES
        }
        p = torch.zeros((5, num_c), dtype=torch.float32)
        p[0, w_idx], p[0, k_idx], p[0, n_idx] = 0.9, 0.1, 0.0
        p[1, k_idx], p[1, w_idx] = 0.8, 0.2
        p[2, k_idx], p[2, w_idx] = 0.3, 0.5
        p[3, w_idx], p[3, k_idx] = 0.5, 0.5
        p[4, n_idx], p[4, k_idx], p[4, w_idx] = 0.9, 0.1, 0.0
        image_probs["upper_color"] = p

        s_a6 = compute_a5_a6_score(text_slots, image_probs, mutex, two_sided=True)
        self.assertAlmostEqual(float(s_a6[0, 1].item()), 0.48, places=6)
        self.assertEqual(float(s_a6[0, 2].item()), 0.0)
        self.assertEqual(float(s_a6[0, 3].item()), 0.0)
        self.assertEqual(float(s_a6[1, 4].item()), 0.0)
        self.assertAlmostEqual(float(s_a6[0, 4].item()), 0.81, places=6)

    def test_parser_color_binding_and_non_mutex_pairs(self):
        a = parse_caption_attributes(
            "A person wears a white hooded jacket with black stripes, dark blue trousers, and gray shoes."
        )
        self.assertEqual(a["upper_color"], "white")
        self.assertEqual(a["upper_type"], "long_sleeve")
        self.assertEqual(a["lower_color"], "navy")
        self.assertEqual(a["lower_type"], "long_pants")
        self.assertEqual(a["shoe_color"], "grey")
        self.assertFalse(are_values_mutually_exclusive("upper_color", "navy", "black"))
        self.assertFalse(are_values_mutually_exclusive("upper_color", "beige", "white"))

    def test_parser_rule1_hat_and_bag_negations(self):
        r1 = parse_caption_attributes(
            "A walker in a blue jacket and dark jeans is not wearing any visible hat or bag."
        )
        self.assertEqual(r1["hat"], "no_hat")
        self.assertEqual(r1["bag"], "no_bag")

        r2 = parse_caption_attributes(
            "A shopper in a red coat has no visible accessories such as hats or bags."
        )
        self.assertEqual(r2["hat"], "no_hat")
        self.assertEqual(r2["bag"], "no_bag")

        r3 = parse_caption_attributes(
            "A commuter in a grey shirt is not wearing any accessories or a hat."
        )
        self.assertEqual(r3["hat"], "no_hat")
        self.assertIsNone(r3["bag"])

        r4 = parse_caption_attributes(
            "It is unclear whether the commuter is wearing a hat or carrying a bag."
        )
        self.assertIsNone(r4["hat"])
        self.assertIsNone(r4["bag"])

    def test_parser_rule2_negation_scoping_does_not_leak(self):
        r = parse_caption_attributes(
            "An adult with no visible hair and is carrying a red bag near a curb."
        )
        self.assertIsNone(r["bag"])
        self.assertIsNone(r["hat"])

        r_hb = parse_caption_attributes(
            "An adult with no visible hair and is carrying a red handbag near a curb."
        )
        self.assertEqual(r_hb["bag"], "hand_shoulder_bag")
        self.assertIsNone(r_hb["hat"])

        r2 = parse_caption_attributes(
            "A cyclist with no visible hat is wearing a green backpack."
        )
        self.assertEqual(r2["hat"], "no_hat")
        self.assertEqual(r2["bag"], "backpack")

    def test_parser_rule3_multiword_carrying_bag_and_both_bags(self):
        r = parse_caption_attributes(
            "A traveler wears a dark backpack and is carrying a black bag in the left hand."
        )
        self.assertEqual(r["bag"], "both_bags")

        r2 = parse_caption_attributes(
            "A student has a blue backpack and is holding a small white shopping bag."
        )
        self.assertEqual(r2["bag"], "both_bags")

        # Anaphoric "the bag" referring back to the backpack must stay backpack
        r3 = parse_caption_attributes(
            "A hiker wears a black backpack; the bag has grey straps."
        )
        self.assertEqual(r3["bag"], "backpack")

        # Uncertain alternative ("messenger bag or small backpack") must NOT be both_bags
        r4 = parse_caption_attributes(
            "A pedestrian carries a messenger bag or a small backpack on one shoulder."
        )
        self.assertNotEqual(r4["bag"], "both_bags")

    def test_parser_rule4_outer_unclear_inner_explicit_leaves_upper_color_empty(self):
        r1 = parse_caption_attributes(
            "A passerby wears dark clothing with a white shirt underneath and black trousers."
        )
        self.assertIsNone(r1["upper_color"])
        self.assertEqual(r1["lower_color"], "black")

        r2 = parse_caption_attributes(
            "A commuter wears a dark jacket with a yellow shirt underneath and blue jeans."
        )
        self.assertIsNone(r2["upper_color"])
        self.assertEqual(r2["lower_color"], "blue")

    def test_parser_rule5_vest_over_upper_leaves_upper_type_empty(self):
        r1 = parse_caption_attributes(
            "A worker wears a yellow vest over a white long-sleeved shirt and dark pants."
        )
        self.assertIsNone(r1["upper_type"])

        r2 = parse_caption_attributes(
            "A pedestrian wears a grey t-shirt with a black vest over it and blue shorts."
        )
        self.assertIsNone(r2["upper_type"])

        # True sleeveless tank top remains sleeveless
        r3 = parse_caption_attributes("A runner wears a blue tank top and black shorts.")
        self.assertEqual(r3["upper_type"], "sleeveless")

    def test_parser_rule6_refusal_captions_all_empty(self):
        for refusal in (
            "I am sorry, I cannot describe this image because the subject is too blurry.",
            "Due to low resolution, I cannot provide a detailed description as requested.",
            "Unable to describe the person in the image; please share another photo.",
        ):
            parsed = parse_caption_attributes(refusal)
            self.assertTrue(
                all(v is None for v in parsed.values()),
                f"Expected all None for refusal caption, got {parsed}",
            )

    def test_parser_rule7_uncertain_gender_empty(self):
        for text in (
            "A possibly male walker wears a blue jacket and dark jeans.",
            "A possibly female commuter carries a black backpack.",
            "The subject might be male and wears a green hoodie.",
            "Gender is unclear for this person wearing a white t-shirt.",
        ):
            parsed = parse_caption_attributes(text)
            self.assertIsNone(parsed["gender"], f"Expected None gender for: {text}")

    def test_parser_unspecified_bag_type_and_capri_pants_leave_empty(self):
        # 1) Generic bag/bags and positional bag mentions without an explicit type -> None
        for text in (
            "A commuter in a grey coat carries a dark bag near a crosswalk.",
            "A shopper in a white jacket holds two small bags while walking.",
            "A traveler wears a blue shirt with a black bag over the shoulder.",
            "A student in a green hoodie carries a brown bag on the back.",
            "A walker carries a dark bag, with no visible backpack.",
        ):
            parsed = parse_caption_attributes(text)
            self.assertIsNone(parsed["bag"], f"Expected None bag for: {text}")

        # 2) Explicit bag types keep hand_shoulder_bag; backpack + handheld bag keeps both_bags
        for text in (
            "A walker wears a grey jacket and carries a brown shoulder bag.",
            "A shopper wears a blue coat and carries a black normal bag.",
            "A commuter wears a white shirt and carries a red handbag.",
        ):
            parsed = parse_caption_attributes(text)
            self.assertEqual(parsed["bag"], "hand_shoulder_bag", f"Unexpected bag for: {text}")

        both = parse_caption_attributes(
            "A traveler wears a black backpack and carries a small bag in the right hand."
        )
        self.assertEqual(both["bag"], "both_bags")

        # 3) Capri pants and "shorts or capri pants" -> lower_type is None (lower_color preserved)
        capri_only = parse_caption_attributes(
            "A runner wears a white top, black capri pants, and grey sneakers."
        )
        self.assertIsNone(capri_only["lower_type"])
        self.assertEqual(capri_only["lower_color"], "black")

        capri_or_shorts = parse_caption_attributes(
            "A walker wears a blue shirt and dark shorts or capri pants."
        )
        self.assertIsNone(capri_or_shorts["lower_type"])

    def test_no_bag_and_no_hat_excluded_from_mutual_exclusion(self):
        # 1) Vocabulary and ordering are strictly unchanged; parser still outputs no_bag / no_hat
        self.assertEqual(
            SLOT_VOCAB["bag"], ("backpack", "hand_shoulder_bag", "both_bags", "no_bag")
        )
        self.assertEqual(SLOT_VOCAB["hat"], ("has_hat", "no_hat"))
        parsed_neg = parse_caption_attributes(
            "A walker wears a grey coat and is not wearing any visible hat or bag."
        )
        self.assertEqual(parsed_neg["bag"], "no_bag")
        self.assertEqual(parsed_neg["hat"], "no_hat")

        # 2) no_bag has zero mutex against backpack / hand_shoulder_bag / both_bags;
        #    backpack vs hand_shoulder_bag remains mutually exclusive
        for other in ("backpack", "hand_shoulder_bag", "both_bags"):
            self.assertFalse(are_values_mutually_exclusive("bag", "no_bag", other))
            self.assertFalse(are_values_mutually_exclusive("bag", other, "no_bag"))
        self.assertTrue(are_values_mutually_exclusive("bag", "backpack", "hand_shoulder_bag"))
        self.assertTrue(are_values_mutually_exclusive("bag", "hand_shoulder_bag", "backpack"))
        self.assertFalse(are_values_mutually_exclusive("bag", "both_bags", "backpack"))
        self.assertFalse(are_values_mutually_exclusive("bag", "both_bags", "hand_shoulder_bag"))

        # 3) no_hat vs has_hat is non-exclusive; hat mutex matrix is all zeros
        self.assertFalse(are_values_mutually_exclusive("hat", "no_hat", "has_hat"))
        self.assertFalse(are_values_mutually_exclusive("hat", "has_hat", "no_hat"))
        mats = build_mutex_matrices()
        self.assertEqual(mats["hat"], [[0, 0], [0, 0]])

        # 4) Verify A4, A5, A6, A7, A8 all produce 0.0 margin when pairs only differ on no_bag / no_hat
        captions_neg_only = [
            "A walker is not wearing any visible hat or bag.",
            "A walker wears a red cap and carries a backpack.",
            "A walker wears a blue hat and carries a handbag.",
            "A walker wears a helmet, carries a backpack, and holds a black bag.",
        ]
        fps = [f"G2APS/nb_{i}.jpg" for i in range(4)]
        img_probs = {}
        for fp, cap in zip(fps, captions_neg_only):
            slots = encode_attributes_to_indices(parse_caption_attributes(cap))
            p_dict = {}
            for slot in SLOT_NAMES:
                k = len(SLOT_VOCAB[slot])
                vec = np.full(k, 0.02 / max(1, k - 1), dtype=np.float32)
                if slots[slot] >= 0:
                    vec[slots[slot]] = 0.98
                else:
                    vec[:] = 1.0 / k
                p_dict[slot] = vec
            img_probs[fp] = p_dict
        table = AttributeLookupTable(image_prob_by_path=img_probs)

        ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        src = torch.tensor([0, 0, 0, 0], dtype=torch.long)
        # First check pair (0 vs 1,2,3) has 0 margin for A4, A5, A6, A8 (while pair 1 vs 2 backpack vs handbag > 0)
        for mode in ("A4", "A5", "A6", "A8"):
            builder = PairMarginBuilder(mode=mode, strength=0.05, m_max=0.10, attr_table=table)
            m, _ = builder.build(ids=ids, source_ids=src, captions=captions_neg_only, file_paths=fps)
            # Row 0 (no_bag, no_hat) and Col 0 must be strictly 0 against all samples
            self.assertEqual(float(m[0, :].abs().max().item()), 0.0, f"{mode} row 0 non-zero")
            self.assertEqual(float(m[:, 0].abs().max().item()), 0.0, f"{mode} col 0 non-zero")
            # Pair (1=backpack, 2=hand_shoulder_bag) remains strictly positive
            self.assertGreater(float(m[1, 2].item()), 0.0, f"{mode} backpack vs handbag should be > 0")
            self.assertGreater(float(m[2, 1].item()), 0.0, f"{mode} handbag vs backpack should be > 0")

        # Pure no_bag / no_hat batch (no backpack-vs-handbag pair) must yield all-zero across A4..A8
        caps_hat_nb = [
            "A walker is not wearing any visible hat or bag.",
            "A walker wears a red cap and carries a backpack.",
            "A walker wears a yellow hat and carries a backpack.",
        ]
        fps_hn = fps[:3]
        img_probs_hn = {fp: img_probs[fp] for fp in fps_hn}
        # Update entry 2 prob for backpack + hat
        slots2 = encode_attributes_to_indices(parse_caption_attributes(caps_hat_nb[2]))
        p2 = {}
        for slot in SLOT_NAMES:
            k = len(SLOT_VOCAB[slot])
            vec = np.full(k, 0.02 / max(1, k - 1), dtype=np.float32)
            if slots2[slot] >= 0:
                vec[slots2[slot]] = 0.98
            else:
                vec[:] = 1.0 / k
            p2[slot] = vec
        img_probs_hn[fps_hn[2]] = p2
        table_hn = AttributeLookupTable(image_prob_by_path=img_probs_hn)
        ids3 = torch.tensor([0, 1, 2], dtype=torch.long)
        src3 = torch.tensor([0, 0, 0], dtype=torch.long)
        for mode in ("A4", "A5", "A6", "A7", "A8"):
            builder = PairMarginBuilder(mode=mode, strength=0.05, m_max=0.10, attr_table=table_hn)
            m, _ = builder.build(ids=ids3, source_ids=src3, captions=caps_hat_nb, file_paths=fps_hn)
            self.assertEqual(float(m.abs().max().item()), 0.0, f"{mode} should be identically 0")

        # 5) Other slots (upper_color, lower_color, upper_type, lower_type, shoe_color, gender)
        #    and bag's non-no_bag submatrix match pre-change expectations bit-for-bit
        self.assertEqual(
            mats["bag"],
            [
                [0, 1, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
        )
        self.assertEqual(mats["upper_type"], [[0, 1, 1], [1, 0, 0], [1, 0, 0]])
        self.assertEqual(mats["lower_type"], [[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        self.assertEqual(mats["gender"], [[0, 1], [1, 0]])
        for color_slot in ("upper_color", "lower_color", "shoe_color"):
            vocab = SLOT_VOCAB[color_slot]
            # Verify color mutex matrix is bit-for-bit symmetric with 0 diagonal and exact counts
            mat = mats[color_slot]
            self.assertEqual(len(mat), 13)
            self.assertEqual(sum(sum(row) for row in mat), 13 * 12 - 2 * 19)
            self.assertEqual(mat[vocab.index("white")][vocab.index("black")], 1)
            self.assertEqual(mat[vocab.index("navy")][vocab.index("black")], 0)

        # Bitwise verification of A4..A8 outputs on non-bag/non-hat slots against pre-change mutex
        caps_other = [
            "A man wears a white long-sleeve shirt, black pants, and white shoes.",
            "A woman wears a black short-sleeve shirt, blue shorts, and red shoes.",
            "A man wears a navy jacket, grey pants, and black shoes.",
        ]
        fps_other = [f"G2APS/other_{i}.jpg" for i in range(3)]
        probs_other = {}
        for fp, cap in zip(fps_other, caps_other):
            slots = encode_attributes_to_indices(parse_caption_attributes(cap))
            p_dict = {}
            for slot in SLOT_NAMES:
                k = len(SLOT_VOCAB[slot])
                vec = np.full(k, 0.10 / max(1, k - 1), dtype=np.float32)
                if slots[slot] >= 0:
                    vec[slots[slot]] = 0.90
                else:
                    vec[:] = 1.0 / k
                p_dict[slot] = vec
            probs_other[fp] = p_dict
        table_other = AttributeLookupTable(image_prob_by_path=probs_other)
        ids_o = torch.tensor([10, 11, 12], dtype=torch.long)
        src_o = torch.tensor([0, 0, 0], dtype=torch.long)
        pre_bag_mutex = torch.tensor(
            [
                [0, 1, 0, 1],
                [1, 0, 0, 1],
                [0, 0, 0, 1],
                [1, 1, 1, 0],
            ],
            dtype=torch.bool,
        )
        pre_hat_mutex = torch.tensor([[0, 1], [1, 0]], dtype=torch.bool)
        strength_o, m_max_o = 0.02, 0.08
        for mode in ("A4", "A5", "A6", "A7", "A8"):
            builder_new = PairMarginBuilder(
                mode=mode, strength=strength_o, m_max=m_max_o, attr_table=table_other, shuffle_seed=17
            )
            builder_pre = PairMarginBuilder(
                mode=mode, strength=strength_o, m_max=m_max_o, attr_table=table_other, shuffle_seed=17
            )
            builder_pre._mutex_cpu["bag"] = pre_bag_mutex.clone()
            builder_pre._mutex_cpu["hat"] = pre_hat_mutex.clone()
            got_new, _ = builder_new.build(
                ids=ids_o, source_ids=src_o, captions=caps_other, file_paths=fps_other
            )
            got_pre, _ = builder_pre.build(
                ids=ids_o, source_ids=src_o, captions=caps_other, file_paths=fps_other
            )
            self.assertGreater(float(got_new.max().item()), 0.0, f"{mode} expected positive margin on other slots")
            self.assertTrue(
                torch.equal(got_new, got_pre),
                f"{mode} non-bag/non-hat margin not bitwise equal to pre-change: "
                f"max_diff={(got_new - got_pre).abs().max().item()}",
            )

    def test_refuses_to_overwrite_existing_or_failed_run_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_01"
            prepare_experiment_directory(run_dir, protect_checkpoint=True)
            (run_dir / "train.log").write_text("failed log", encoding="utf-8")
            with self.assertRaises(ExperimentDirectoryConflict):
                prepare_experiment_directory(run_dir, protect_checkpoint=True)


class Test7EndToEndMiniRuns(unittest.TestCase):
    def setUp(self):
        if CLIP_VIT_B16_PATH is None or not CLIP_VIT_B16_PATH.is_file():
            self.skipTest(
                "CLIP_VIT_B16_PATH environment variable not set or ViT-B-16.pt missing"
            )

    def _base_env(self, port):
        env = os.environ.copy()
        env["RANK"] = "0"
        env["LOCAL_RANK"] = "0"
        env["WORLD_SIZE"] = "1"
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(port)
        return env

    def _create_synthetic_mini_dataset(self, root: Path):
        """Create tiny synthetic RGB images, annotations, split_ids.json, and attribute table."""
        img_root = root / "images"
        img_root.mkdir(parents=True, exist_ok=True)

        def _make_entries(spec_list, split_tag):
            rows = []
            for pid, src, fname, cam_id, rgb, cap in spec_list:
                rel = f"{src}/{fname}"
                full = img_root / rel
                full.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 32), color=rgb).save(full, format="JPEG")
                rows.append(
                    {
                        "id": pid,
                        "file_path": rel,
                        "captions": [cap],
                        "cam_id": cam_id,
                        "split": split_tag,
                    }
                )
            return rows

        fit_rows = _make_entries(
            [
                (101, "G2APS", "f0.jpg", 0, (240, 240, 240), "A male wearing a white t-shirt and black pants."),
                (102, "G2APS", "f1.jpg", 1, (200, 30, 30), "A female wearing a red jacket and blue jeans."),
                (103, "AG-ReID.v2", "f2.jpg", 0, (20, 20, 20), "A male wearing a black shirt and beige shorts."),
                (101, "G2APS", "f3.jpg", 1, (235, 235, 235), "A male wearing a white t-shirt carrying a backpack."),
                (104, "AG-ReID.v2", "f4.jpg", 0, (30, 180, 30), "A male wearing a green hoodie and dark pants."),
                (105, "Market", "f5.jpg", 1, (230, 210, 30), "A female wearing a yellow top and blue skirt."),
            ],
            "fit",
        )
        tune_rows = _make_entries(
            [
                (201, "G2APS", "t0.jpg", 0, (40, 80, 200), "A male wearing a blue coat and black pants."),
                (201, "G2APS", "t1.jpg", 1, (45, 85, 205), "A male wearing a blue jacket and dark trousers."),
                (202, "Market", "t2.jpg", 1, (200, 100, 150), "A female wearing a pink blouse and white skirt."),
                (202, "PRAI-1581", "t3.jpg", 0, (195, 95, 145), "A female wearing a pink top and white skirt."),
            ],
            "dev-tune",
        )
        decide_rows = _make_entries(
            [
                (301, "G2APS", "d0.jpg", 0, (120, 70, 30), "A male wearing a brown jacket and grey pants."),
                (301, "G2APS", "d1.jpg", 1, (125, 75, 35), "A male wearing a brown coat and grey trousers."),
                (302, "uavhuman", "d2.jpg", 0, (130, 30, 180), "A female wearing a purple sweater and black pants."),
                (302, "Market", "d3.jpg", 1, (135, 35, 185), "A female wearing a purple top and dark jeans."),
            ],
            "dev-decide",
        )

        mini_fit = root / "mini_fit.json"
        mini_tune = root / "mini_tune.json"
        mini_decide = root / "mini_decide.json"
        mini_fit.write_text(json.dumps(fit_rows, indent=2), encoding="utf-8")
        mini_tune.write_text(json.dumps(tune_rows, indent=2), encoding="utf-8")
        mini_decide.write_text(json.dumps(decide_rows, indent=2), encoding="utf-8")

        split_ids_path = root / "mini_split_ids.json"
        split_ids_path.write_text(
            json.dumps(
                {
                    "seed": 0,
                    "official_train_sha256": "a" * 64,
                    "expected_split_sha256": {
                        "fit": sha256_file(mini_fit),
                        "dev_tune": sha256_file(mini_tune),
                        "dev_decide": sha256_file(mini_decide),
                    },
                    "splits": {
                        "fit": sorted({r["id"] for r in fit_rows}),
                        "dev_tune": sorted({r["id"] for r in tune_rows}),
                        "dev_decide": sorted({r["id"] for r in decide_rows}),
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Build valid attribute table covering all fit images
        img_probs = {}
        text_slots = {}
        for item in fit_rows:
            fp = item["file_path"]
            cap0_slots = encode_attributes_to_indices(parse_caption_attributes(item["captions"][0]))
            p_dict = {}
            for slot in SLOT_NAMES:
                k = len(SLOT_VOCAB[slot])
                vec = [0.05 / max(1, k - 1)] * k
                if cap0_slots[slot] >= 0:
                    vec[cap0_slots[slot]] = 0.95
                else:
                    vec = [1.0 / k] * k
                p_dict[slot] = vec
            img_probs[fp] = p_dict
            text_slots[f"{fp}::0"] = cap0_slots
        attr_path = root / "mini_attr_table.json"
        attr_path.write_text(
            json.dumps({"text_slots": text_slots, "image_probs": img_probs}),
            encoding="utf-8",
        )
        return img_root, mini_fit, mini_tune, mini_decide, split_ids_path, attr_path, fit_rows, decide_rows

    def test_mini_e2e_a0_guards_locked_checkpoint_binding_and_4840_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_root, mini_fit, mini_tune, mini_decide, split_ids_path, _, fit_rows, decide_rows = (
                self._create_synthetic_mini_dataset(tmp_path)
            )
            out_root = tmp_path / "runs"
            common = [
                sys.executable, str(ROOT / "main.py"),
                "--config", str(ROOT / "config" / "config_diag_local.yaml"),
                "--anno_dir", str(tmp_path),
                "--image_dir", str(img_root),
                "--clip_checkpoint", str(CLIP_VIT_B16_PATH),
                "--split_ids_file", str(split_ids_path),
                "--output_dir", str(out_root),
            ]

            # 1) Training with dev-decide fails
            proc_bad = subprocess.run(
                common + [
                    "--exp_name", "bad_train_decide",
                    "--train_anno_file", str(mini_fit),
                    "--dev_tune_anno_file", str(mini_tune),
                    "--dev_decide_anno_file", str(mini_decide),
                    "--batch_size", "4", "--epoch", "1", "--disable_moe", "--save_last",
                ],
                cwd=str(ROOT), env=self._base_env(29640),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
            )
            self.assertNotEqual(proc_bad.returncode, 0)

            # 2) Training with mixed train file containing dev-decide IDs fails
            mixed_train = tmp_path / "mixed_train.json"
            mixed_train.write_text(json.dumps(fit_rows + decide_rows[:1]), encoding="utf-8")
            proc_mix = subprocess.run(
                common + [
                    "--exp_name", "bad_train_mixed_ids",
                    "--train_anno_file", str(mixed_train),
                    "--dev_tune_anno_file", str(mini_tune),
                    "--batch_size", "4", "--epoch", "1", "--disable_moe", "--save_last",
                ],
                cwd=str(ROOT), env=self._base_env(29641),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
            )
            self.assertNotEqual(proc_mix.returncode, 0)

            # 3) Clean A0 training (dev-tune only) succeeds & logs custom split_ids_file
            proc_a0 = subprocess.run(
                common + [
                    "--exp_name", "mini_e2e_a0",
                    "--train_anno_file", str(mini_fit),
                    "--dev_tune_anno_file", str(mini_tune),
                    "--backbone", "ViT-B/16",
                    "--batch_size", "4", "--test_batch_size", "4", "--epoch", "1",
                    "--grad_checkpoint", "--disable_moe", "--save_last", "--no_save_best",
                    "--itc_block_size", "0", "--seed", "0",
                ],
                cwd=str(ROOT), env=self._base_env(29642),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
            )
            self.assertEqual(proc_a0.returncode, 0, f"STDERR:\n{proc_a0.stderr}")
            rd = list(out_root.glob("*_mini_e2e_a0"))[0]
            log_text = (rd / "train.log").read_text(encoding="utf-8")
            self.assertIn("SPLIT_IDS_FILE:", log_text)
            self.assertIn("custom=True", log_text)
            self.assertNotIn("FINAL EVAL [dev_decide]", log_text)
            metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
            self.assertNotIn("dev_decide", metrics["eval_last_epoch"])
            self.assertTrue(metrics["split_ids_is_custom"])

            ckpt_last = rd / "checkpoint_last.pth"
            ckpt_sha = sha256_file(ckpt_last)
            head = current_git_commit(ROOT)

            # 4) Re-saved dev-decide passed as --eval_anno_file without --locked_config MUST fail
            resaved_decide = tmp_path / "sneaky_decide.json"
            resaved_decide.write_text(json.dumps(decide_rows[:2], separators=(",", ":")), encoding="utf-8")
            proc_sneak = subprocess.run(
                common + [
                    "--exp_name", "bad_eval_sneaky_decide",
                    "--eval_only", "--resume", str(ckpt_last),
                    "--train_anno_file", str(mini_fit),
                    "--eval_anno_file", str(resaved_decide),
                    "--disable_moe", "--seed", "0",
                ],
                cwd=str(ROOT), env=self._base_env(29643),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
            )
            self.assertNotEqual(proc_sneak.returncode, 0)

            # 5) locked_config with WRONG seed MUST fail
            bad_seed_lock = tmp_path / "locked_wrong_seed.json"
            bad_seed_lock.write_text(
                json.dumps(
                    {
                        "git_commit": head,
                        "split_sha256": {
                            "fit": sha256_file(mini_fit),
                            "dev_tune": sha256_file(mini_tune),
                            "dev_decide": sha256_file(mini_decide),
                        },
                        "controls": {"A0": {"margin_strength": 0.0, "margin_max": 0.0}},
                        "checkpoints": [
                            {
                                "control": "A0",
                                "seed": 99,
                                "checkpoint_sha256": ckpt_sha,
                                "train_git_commit": head,
                                "train_epochs": 1,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            proc_bad_seed = subprocess.run(
                common + [
                    "--exp_name", "bad_eval_wrong_seed",
                    "--eval_only", "--resume", str(ckpt_last),
                    "--train_anno_file", str(mini_fit),
                    "--dev_tune_anno_file", str(mini_tune),
                    "--dev_decide_anno_file", str(mini_decide),
                    "--locked_config", str(bad_seed_lock),
                    "--disable_moe", "--seed", "0",
                ],
                cwd=str(ROOT), env=self._base_env(29644),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
            )
            self.assertNotEqual(proc_bad_seed.returncode, 0)

            # 6) Valid checkpoint-bound locked_config succeeds
            good_lock = tmp_path / "locked_good.json"
            good_lock.write_text(
                json.dumps(
                    {
                        "git_commit": head,
                        "split_sha256": {
                            "fit": sha256_file(mini_fit),
                            "dev_tune": sha256_file(mini_tune),
                            "dev_decide": sha256_file(mini_decide),
                        },
                        "controls": {"A0": {"margin_strength": 0.0, "margin_max": 0.0}},
                        "checkpoints": [
                            {
                                "control": "A0",
                                "seed": 0,
                                "checkpoint_sha256": ckpt_sha,
                                "train_git_commit": head,
                                "train_epochs": 1,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            proc_good = subprocess.run(
                common + [
                    "--exp_name", "eval_decide_locked_ok",
                    "--eval_only", "--resume", str(ckpt_last),
                    "--train_anno_file", str(mini_fit),
                    "--dev_tune_anno_file", str(mini_tune),
                    "--dev_decide_anno_file", str(mini_decide),
                    "--locked_config", str(good_lock),
                    "--disable_moe", "--seed", "0",
                ],
                cwd=str(ROOT), env=self._base_env(29645),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
            )
            self.assertEqual(proc_good.returncode, 0, f"STDERR:\n{proc_good.stderr}")
            ed = list(out_root.glob("*_eval_decide_locked_ok"))[0]
            self.assertTrue((ed / "per_query_dev_decide.csv").is_file())
            em = json.loads((ed / "metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(em["locked_config_verified"])
            self.assertEqual(em["locked_checkpoint_meta"]["checkpoint_sha256"], ckpt_sha)

            # 7) 4,840-class legacy checkpoint loads cleanly with 6-sample fit split
            ckpt_payload = torch.load(ckpt_last, map_location="cpu", weights_only=False)
            embed_dim = ckpt_payload["model"]["classifier.weight"].shape[1]
            ckpt_payload["model"]["classifier.weight"] = torch.zeros(4840, embed_dim)
            ckpt_payload["model"]["classifier.bias"] = torch.zeros(4840)
            ckpt_4840 = tmp_path / "legacy_4840.pth"
            torch.save(ckpt_payload, ckpt_4840)
            proc_4840 = subprocess.run(
                common + [
                    "--exp_name", "eval_legacy_4840",
                    "--eval_only", "--resume", str(ckpt_4840),
                    "--train_anno_file", str(mini_fit),
                    "--eval_anno_file", str(mini_tune),
                    "--eval_router_mode", "argmax",
                    "--eval_seed", "0",
                    "--disable_moe", "--seed", "0",
                ],
                cwd=str(ROOT), env=self._base_env(29646),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
            )
            self.assertEqual(proc_4840.returncode, 0, f"STDERR:\n{proc_4840.stderr}")

    def test_mini_e2e_a6_and_a8_and_attr_table_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_root, mini_fit, mini_tune, _, split_ids_path, attr_path, fit_rows, _ = (
                self._create_synthetic_mini_dataset(tmp_path)
            )
            out_root = tmp_path / "runs"
            common = [
                sys.executable, str(ROOT / "main.py"),
                "--config", str(ROOT / "config" / "config_diag_local.yaml"),
                "--anno_dir", str(tmp_path),
                "--image_dir", str(img_root),
                "--clip_checkpoint", str(CLIP_VIT_B16_PATH),
                "--split_ids_file", str(split_ids_path),
                "--output_dir", str(out_root),
                "--train_anno_file", str(mini_fit),
                "--dev_tune_anno_file", str(mini_tune),
                "--backbone", "ViT-B/16",
                "--batch_size", "4", "--test_batch_size", "4", "--epoch", "1",
                "--grad_checkpoint", "--disable_moe", "--save_last", "--no_save_best",
                "--itc_block_size", "0", "--seed", "0",
            ]

            # A6 without --margin_attr_table MUST fail before training starts
            proc_no_attr = subprocess.run(
                common + ["--exp_name", "bad_a6_no_attr", "--margin_mode", "A6", "--margin_strength", "0.05"],
                cwd=str(ROOT), env=self._base_env(29647),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
            )
            self.assertNotEqual(proc_no_attr.returncode, 0)

            # A6 with 1 missing image in attr table MUST fail before training starts
            raw_attr = json.loads(attr_path.read_text(encoding="utf-8"))
            del raw_attr["image_probs"][fit_rows[-1]["file_path"]]
            incomplete_attr = tmp_path / "incomplete_attr.json"
            incomplete_attr.write_text(json.dumps(raw_attr), encoding="utf-8")
            proc_inc_attr = subprocess.run(
                common + [
                    "--exp_name", "bad_a6_missing_one",
                    "--margin_mode", "A6", "--margin_strength", "0.05",
                    "--margin_attr_table", str(incomplete_attr),
                ],
                cwd=str(ROOT), env=self._base_env(29648),
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
            )
            self.assertNotEqual(proc_inc_attr.returncode, 0)
            self.assertIn(fit_rows[-1]["file_path"], proc_inc_attr.stderr + proc_inc_attr.stdout)

            # A6 & A8 with complete attr table succeed and record attr_table_sha256 & coverage=1.0
            expected_attr_sha = sha256_file(attr_path)
            for mode, port in (("A6", 29649), ("A8", 29650)):
                proc = subprocess.run(
                    common + [
                        "--exp_name", f"mini_e2e_{mode}",
                        "--margin_mode", mode,
                        "--margin_strength", "0.05",
                        "--margin_max", "0.08",
                        "--margin_attr_table", str(attr_path),
                    ],
                    cwd=str(ROOT), env=self._base_env(port),
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
                )
                self.assertEqual(proc.returncode, 0, f"{mode} STDERR:\n{proc.stderr}")
                rd = list(out_root.glob(f"*_mini_e2e_{mode}"))[0]
                m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(m["margin"]["mode"], mode)
                self.assertEqual(m["margin"]["attr_table_sha256"], expected_attr_sha)
                self.assertEqual(m["margin"]["attr_table_coverage"], 1.0)
                self.assertIn("ATTRIBUTE TABLE VERIFIED:", (rd / "train.log").read_text(encoding="utf-8"))
                ep0 = m["margin"]["stats_by_epoch"][0]
                self.assertIn("at_cap_ratio_mean", ep0)
                if mode == "A6":
                    self.assertIn("margin_top10_sim_share", ep0)
                    self.assertIn("top_neg_disagree_any", ep0)
                if mode == "A8":
                    self.assertIn("a8_c_mean_global", ep0)
                    self.assertIn("a8_c_mean_tse", ep0)


if __name__ == "__main__":
    unittest.main()
