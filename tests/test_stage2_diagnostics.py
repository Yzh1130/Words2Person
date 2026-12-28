"""Unit and synthetic integration tests for Stage-2 attribute probe and top-1 error analysis.

Portability:
  - Contains NO hardcoded local paths or dataset captions.
  - All test captions are hand-crafted synthetic sentences.
  - Optional real CLIP checkpoint parity test activates when ``CLIP_VIT_B16_PATH`` is set
    and skips explicitly with a clear reason otherwise.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from misc.pair_margin import AttributeLookupTable
from misc.split_guard import (
    OFFICIAL_TEST_ANNO_SHA256,
    DevDecideGuardError,
    OfficialTestSetGuardError,
    SplitIDGuardError,
    sha256_file,
)
from misc.text_attributes import SLOT_NAMES, SLOT_VOCAB
from scripts import analyze_top1_errors as err_mod
from scripts import build_attribute_probe as probe_mod


def _env_path(var_name: str) -> Path | None:
    raw = os.environ.get(var_name, "").strip()
    return Path(raw).expanduser().resolve() if raw else None


CLIP_VIT_B16_PATH = _env_path("CLIP_VIT_B16_PATH")


def _write_synthetic_split_ids(path: Path, fit_ids, tune_ids, decide_ids) -> Path:
    payload = {
        "seed": 20261228,
        "official_train_sha256": "a" * 64,
        "expected_split_sha256": {
            "fit": "1" * 64,
            "dev_tune": "2" * 64,
            "dev_decide": "3" * 64,
        },
        "splits": {
            "fit": [int(x) for x in fit_ids],
            "dev_tune": [int(x) for x in tune_ids],
            "dev_decide": [int(x) for x in decide_ids],
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _make_synthetic_probe_records_and_features(seed: int = 0):
    """Build synthetic fit & dev-tune records (multiple sources, persons, views) and separable features."""
    rng = np.random.default_rng(seed)
    sources = ["G2APS", "AG-ReID.v2", "Market"]
    templates = [
        ("A male commuter wears a white t-shirt, black pants, white shoes, and carries a backpack.", 0),
        ("A female walker wears a black jacket, blue jeans, black shoes, and carries a handbag.", 1),
        ("A male runner wears a red t-shirt, grey shorts, white shoes, and carries a backpack.", 2),
        ("A female shopper wears a white blouse, black skirt, black shoes, and carries a shoulder bag.", 3),
    ]

    fit_records = []
    fit_feats = []
    for p_idx in range(25):
        pid = 100 + p_idx
        src = sources[p_idx % len(sources)]
        t_idx = p_idx % len(templates)
        cap, proto = templates[t_idx]
        for img_i in range(2):
            fp = f"{src}/fit_p{pid}_i{img_i}.jpg"
            labels, enc = probe_mod.aggregate_image_labels([cap, cap])
            fit_records.append(
                {
                    "id": pid,
                    "cam_id": img_i % 2,
                    "file_path": fp,
                    "source": src,
                    "captions": [cap, cap],
                    "labels": labels,
                    "caption_encoded": enc,
                }
            )
            vec = rng.normal(0.0, 0.25, size=(16,)).astype(np.float64)
            vec[proto * 4 : (proto + 1) * 4] += 2.0
            fit_feats.append(vec)

    dev_records = []
    dev_feats = []
    for p_idx in range(12):
        pid = 200 + p_idx
        src = sources[p_idx % len(sources)]
        t_idx = p_idx % len(templates)
        cap, proto = templates[t_idx]
        for img_i in range(2):
            fp = f"{src}/dev_p{pid}_i{img_i}.jpg"
            labels, enc = probe_mod.aggregate_image_labels([cap, cap])
            dev_records.append(
                {
                    "id": pid,
                    "cam_id": img_i % 2,
                    "file_path": fp,
                    "source": src,
                    "captions": [cap, cap],
                    "labels": labels,
                    "caption_encoded": enc,
                }
            )
            vec = rng.normal(0.0, 0.25, size=(16,)).astype(np.float64)
            vec[proto * 4 : (proto + 1) * 4] += 2.0
            dev_feats.append(vec)

    return (
        fit_records,
        dev_records,
        np.vstack(fit_feats),
        np.vstack(dev_feats),
    )


class TestStage2LabelRules(unittest.TestCase):
    def test_agreement_conflict_missing_no_bag_and_hat_exclusion(self):
        # 1) Agreement across captions -> single value kept
        labels_agree, _ = probe_mod.aggregate_image_labels(
            [
                "A man wears a white t-shirt, black pants, and carries a backpack.",
                "A male commuter in a white shirt and dark trousers has a backpack.",
            ]
        )
        self.assertEqual(labels_agree["upper_color"], "white")
        self.assertEqual(labels_agree["lower_color"], "black")
        self.assertEqual(labels_agree["lower_type"], "long_pants")
        self.assertEqual(labels_agree["bag"], "backpack")
        self.assertEqual(labels_agree["gender"], "male")
        self.assertNotIn("hat", labels_agree)

        # 2) Conflict across captions -> slot becomes None (excluded)
        labels_conflict, _ = probe_mod.aggregate_image_labels(
            [
                "A walker wears a white jacket and blue jeans.",
                "A walker wears a black jacket and grey jeans.",
            ]
        )
        self.assertIsNone(labels_conflict["upper_color"])
        self.assertIsNone(labels_conflict["lower_color"])
        self.assertEqual(labels_conflict["upper_type"], "long_sleeve")
        self.assertEqual(labels_conflict["lower_type"], "long_pants")

        # 3) Missing -> None
        labels_missing, _ = probe_mod.aggregate_image_labels(
            ["A person walks across a paved courtyard."]
        )
        for slot in probe_mod.PROBE_SLOTS:
            self.assertIsNone(labels_missing[slot])

        # 4) no_bag is treated as missing per caption:
        #    - only no_bag -> None
        #    - [backpack, no_bag] -> backpack (no_bag ignored as missing, not conflict)
        labels_nobag_only, _ = probe_mod.aggregate_image_labels(
            [
                "A commuter in a grey coat is not wearing any visible hat or bag.",
                "A walker in a grey coat carries no visible bag.",
            ]
        )
        self.assertIsNone(labels_nobag_only["bag"])
        self.assertNotIn("hat", labels_nobag_only)

        labels_nobag_plus_bp, _ = probe_mod.aggregate_image_labels(
            [
                "A traveler wears a grey coat and carries a black backpack.",
                "A traveler in a grey coat has no visible bag.",
            ]
        )
        self.assertEqual(labels_nobag_plus_bp["bag"], "backpack")


class TestStage2OutOfFoldAndReadabilityMetrics(unittest.TestCase):
    def test_oof_never_predicts_person_with_probe_trained_on_same_person(self):
        fit_records, dev_records, X_fit, X_dev = _make_synthetic_probe_records_and_features(seed=7)
        person_to_fold, _ = probe_mod.assign_person_grouped_stratified_folds(
            fit_records, n_folds=5, seed=7
        )
        fold_ids = np.array([person_to_fold[r["id"]] for r in fit_records], dtype=np.int64)
        person_ids = np.array([r["id"] for r in fit_records], dtype=np.int64)

        # Verify each person appears in exactly one fold
        for pid in set(person_ids.tolist()):
            folds_of_pid = set(fold_ids[person_ids == pid].tolist())
            self.assertEqual(len(folds_of_pid), 1)

        # Intercept fit_multinomial_logreg_lbfgs to verify train vs pred person sets are disjoint
        orig_fit = probe_mod.fit_multinomial_logreg_lbfgs
        seen_train_sizes = []

        def _spy_fit(X, y, *, num_classes, l2, maxiter=500):
            seen_train_sizes.append(int(X.shape[0]))
            return orig_fit(X, y, num_classes=num_classes, l2=l2, maxiter=maxiter)

        vocab = SLOT_VOCAB["gender"]
        y_fit = np.array([vocab.index(r["labels"]["gender"]) for r in fit_records], dtype=np.int64)

        with mock.patch.object(probe_mod, "fit_multinomial_logreg_lbfgs", side_effect=_spy_fit):
            oof_probs, dev_probs, best_l2, l2_scores, fold_audit = (
                probe_mod.train_oof_and_full_slot_probe(
                    X_fit,
                    y_fit,
                    fold_ids,
                    person_ids,
                    X_dev,
                    num_classes=len(vocab),
                    l2_grid=probe_mod.L2_GRID,
                    val_fold=0,
                    n_folds=5,
                )
            )

        self.assertIn(best_l2, probe_mod.L2_GRID)
        self.assertEqual(len(l2_scores), len(probe_mod.L2_GRID))
        self.assertEqual(len(fold_audit), 5)
        self.assertEqual(oof_probs.shape, (len(fit_records), len(vocab)))
        self.assertEqual(dev_probs.shape, (len(dev_records), len(vocab)))
        # 5 calls for L2 grid + 5 calls for OOF folds + 1 call for full fit = 11 calls
        self.assertEqual(len(seen_train_sizes), 11)
        self.assertEqual(sum(a["pred_images"] for a in fold_audit), len(fit_records))
        for a in fold_audit:
            self.assertEqual(a["person_overlap"], 0)
            self.assertGreater(a["train_persons"], 0)
            self.assertGreater(a["pred_persons"], 0)

    def test_handcrafted_balanced_accuracy_chance_class_filter_and_verdict_boundaries(self):
        # Construct synthetic dev_records with aerial (cam_id=0) class counts:
        #   bag: backpack=10, hand_shoulder_bag=10, both_bags=9 (excluded because < 10)
        dev_records = []
        for i in range(10):
            dev_records.append({"id": i, "cam_id": 0, "labels": {s: None for s in probe_mod.PROBE_SLOTS}})
            dev_records[-1]["labels"]["bag"] = "backpack"
        for i in range(10, 20):
            dev_records.append({"id": i, "cam_id": 0, "labels": {s: None for s in probe_mod.PROBE_SLOTS}})
            dev_records[-1]["labels"]["bag"] = "hand_shoulder_bag"
        for i in range(20, 29):
            dev_records.append({"id": i, "cam_id": 0, "labels": {s: None for s in probe_mod.PROBE_SLOTS}})
            dev_records[-1]["labels"]["bag"] = "both_bags"

        eval_classes = probe_mod.select_aerial_eval_classes(dev_records, min_count=10)
        self.assertEqual(eval_classes["bag"], ["backpack", "hand_shoulder_bag"])

        # Hand-calculated balanced accuracy with argmax over ALL classes (NOT restricted to eval_classes):
        #   vocab["bag"] = ("backpack"=0, "hand_shoulder_bag"=1, "both_bags"=2, "no_bag"=3)
        #   - 10 backpack images: 7 predicted backpack (0), 3 predicted both_bags (2, non-eval class!)
        #     Note: if argmax were wrongly restricted to {0, 1}, those 3 would flip to backpack!
        #     Here prob = [0.40, 0.05, 0.55, 0.0] so global argmax is 2 (incorrect), recall = 7/10 = 0.70.
        #   - 10 hand_shoulder_bag images: 6 predicted 1, 4 predicted 0 -> recall = 6/10 = 0.60.
        #   - balanced_accuracy = (0.70 + 0.60) / 2 = 0.65
        #   - chance_level = 1 / 2 = 0.50
        #   - diff = 0.65 - 0.50 = 0.15 (exact threshold boundary -> meets_15pp = True)
        y_true = np.array([0] * 10 + [1] * 10 + [2] * 9, dtype=np.int64)
        pids = np.arange(29, dtype=np.int64)
        probs = np.zeros((29, 4), dtype=np.float64)
        for i in range(7):
            probs[i] = [0.90, 0.05, 0.05, 0.0]
        for i in range(7, 10):
            probs[i] = [0.40, 0.05, 0.55, 0.0]  # global argmax = 2 (not 0!)
        for i in range(10, 16):
            probs[i] = [0.10, 0.85, 0.05, 0.0]
        for i in range(16, 20):
            probs[i] = [0.80, 0.15, 0.05, 0.0]
        for i in range(20, 29):
            probs[i] = [0.10, 0.10, 0.80, 0.0]

        res = probe_mod.evaluate_slot_readability(
            y_true,
            probs,
            pids,
            slot="bag",
            eval_class_names=eval_classes["bag"],
            n_bootstrap=200,
            seed=0,
        )
        self.assertEqual(res["n_labeled"], 29)
        self.assertEqual(res["n_eval_classes"], 2)
        self.assertEqual(res["eval_class_counts"], {"backpack": 10, "hand_shoulder_bag": 10})
        self.assertAlmostEqual(res["balanced_accuracy"], 0.65, places=6)
        self.assertAlmostEqual(res["chance_level"], 0.50, places=6)
        self.assertAlmostEqual(res["diff"], 0.15, places=6)
        self.assertTrue(res["meets_15pp"])

        # Just below 0.15 (0.649 -> diff 0.149 -> False)
        probs_below = probs.copy()
        probs_below[0] = [0.10, 0.85, 0.05, 0.0]  # recall_0 = 0.60 -> bal_acc = 0.60, diff = 0.10
        res_below = probe_mod.evaluate_slot_readability(
            y_true,
            probs_below,
            pids,
            slot="bag",
            eval_class_names=eval_classes["bag"],
            n_bootstrap=50,
            seed=0,
        )
        self.assertAlmostEqual(res_below["balanced_accuracy"], 0.60, places=6)
        self.assertFalse(res_below["meets_15pp"])

        # Verdict boundary checks: >=3 pass, ==2 borderline, <2 fail
        def _fake_aerial(n_pass: int):
            return {
                slot: {"meets_15pp": idx < n_pass}
                for idx, slot in enumerate(probe_mod.PROBE_SLOTS)
            }

        self.assertEqual(probe_mod.determine_readability_verdict(_fake_aerial(0)), ("fail", 0))
        self.assertEqual(probe_mod.determine_readability_verdict(_fake_aerial(1)), ("fail", 1))
        self.assertEqual(probe_mod.determine_readability_verdict(_fake_aerial(2)), ("borderline", 2))
        self.assertEqual(probe_mod.determine_readability_verdict(_fake_aerial(3)), ("pass", 3))
        self.assertEqual(probe_mod.determine_readability_verdict(_fake_aerial(7)), ("pass", 7))


class TestStage2Top1ErrorAnalysis(unittest.TestCase):
    def test_handcrafted_error_categories_exact_tau_and_same_person_averaging(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            split_ids = _write_synthetic_split_ids(
                tmp_path / "split_ids.json",
                fit_ids=[1, 2, 3],
                tune_ids=[10, 11, 12, 13, 14, 15, 20, 21],
                decide_ids=[90, 91],
            )

            # Build dev-tune annotations for handcrafted error & control cases
            # Query images (id 10..15) and target images (id 20..21)
            anno = [
                # Case 1 (text_conflict only): white vs black, d_i=0.1, d_j=0.1
                {
                    "id": 10, "cam_id": 0, "file_path": "G2APS/q10.jpg",
                    "captions": ["A walker wears a white jacket."],
                },
                {
                    "id": 20, "cam_id": 0, "file_path": "G2APS/t20_black.jpg",
                    "captions": ["A walker wears a black jacket."],
                },
                # Case 2 (one_sided only): white vs black, d_i=0.5 >= 0.3, d_j=0.1 < 0.3
                {
                    "id": 11, "cam_id": 0, "file_path": "G2APS/q11.jpg",
                    "captions": ["A walker wears a white jacket."],
                },
                {
                    "id": 21, "cam_id": 0, "file_path": "G2APS/t21_black_weak.jpg",
                    "captions": ["A walker wears a black jacket."],
                },
                # Case 3 (two_sided at EXACT tau=0.3: 0.7 - 0.4 == 0.3 on both sides!)
                {
                    "id": 12, "cam_id": 0, "file_path": "G2APS/q12.jpg",
                    "captions": ["A walker wears a white jacket."],
                },
                {
                    "id": 20, "cam_id": 1, "file_path": "G2APS/t20_black_exact03.jpg",
                    "captions": ["A walker wears a black jacket."],
                },
                # Case 4 (conflict skip): target image has conflicting upper_color captions -> skipped!
                {
                    "id": 13, "cam_id": 1, "file_path": "G2APS/q13.jpg",
                    "captions": ["A walker wears a red jacket."],
                },
                {
                    "id": 21, "cam_id": 1, "file_path": "G2APS/t21_conflict.jpg",
                    "captions": ["A walker wears a blue jacket.", "A walker wears a green jacket."],
                },
                # Case 5 (non-mutex colors): navy vs black -> NOT mutually exclusive -> skipped!
                {
                    "id": 14, "cam_id": 1, "file_path": "G2APS/q14.jpg",
                    "captions": ["A walker wears a dark blue jacket."],
                },
                # Additional images for same-person control averaging test:
                # Person 10 has 1 other image (q10_other -> false positive two_sided = 1 -> q10 mean = 1.0)
                {
                    "id": 10, "cam_id": 1, "file_path": "G2APS/q10_other.jpg",
                    "captions": ["A walker wears a black jacket."],
                },
                # Person 12 has 3 other images: 1 false positive + 2 clean -> q12 mean = 1/3
                # So average across the 2 queries with other same-person images MUST be (1.0 + 1/3)/2 = 2/3
                # (whereas flat pair averaging would wrongly give (1+1)/(1+3) = 0.5).
                {
                    "id": 12, "cam_id": 1, "file_path": "G2APS/q12_other_fp.jpg",
                    "captions": ["A walker wears a black jacket."],
                },
                {
                    "id": 12, "cam_id": 1, "file_path": "G2APS/q12_other_ok1.jpg",
                    "captions": ["A walker wears a white jacket."],
                },
                {
                    "id": 12, "cam_id": 0, "file_path": "G2APS/q12_other_ok2.jpg",
                    "captions": ["A walker wears a white jacket."],
                },
            ]
            dev_anno_path = tmp_path / "dev_tune.json"
            dev_anno_path.write_text(json.dumps(anno, indent=2), encoding="utf-8")

            # Construct exact attribute probability table
            def _uniform_slots():
                out = {}
                for slot in SLOT_NAMES:
                    k = len(SLOT_VOCAB[slot])
                    out[slot] = [0.5, 0.5] if slot == "hat" else [0.0] * k
                return out

            def _upper_probs(**kw):
                d = _uniform_slots()
                vec = [0.0] * len(SLOT_VOCAB["upper_color"])
                for cname, pval in kw.items():
                    vec[SLOT_VOCAB["upper_color"].index(cname)] = pval
                d["upper_color"] = vec
                return d

            image_probs = {
                "G2APS/q10.jpg": _upper_probs(white=0.55, black=0.45),           # d_i = 0.10
                "G2APS/t20_black.jpg": _upper_probs(black=0.55, white=0.45),     # d_j = 0.10
                "G2APS/q11.jpg": _upper_probs(white=0.75, black=0.25),           # d_i = 0.50
                "G2APS/t21_black_weak.jpg": _upper_probs(black=0.55, white=0.45),  # d_j = 0.10
                "G2APS/q12.jpg": _upper_probs(white=0.70, black=0.40),           # d_i = 0.30 EXACT!
                "G2APS/t20_black_exact03.jpg": _upper_probs(black=0.70, white=0.40),  # d_j = 0.30 EXACT!
                "G2APS/q13.jpg": _upper_probs(red=0.95, blue=0.05),
                "G2APS/t21_conflict.jpg": _upper_probs(blue=0.95, red=0.05),
                "G2APS/q14.jpg": _upper_probs(navy=0.95, black=0.05),
                "G2APS/q10_other.jpg": _upper_probs(black=0.90, white=0.10),     # with q10? wait: q10 has d_i=0.10!
                "G2APS/q12_other_fp.jpg": _upper_probs(black=0.90, white=0.10),  # with q12: d_i=0.30, d_j=0.80 -> two_sided!
                "G2APS/q12_other_ok1.jpg": _upper_probs(white=0.90, black=0.10),
                "G2APS/q12_other_ok2.jpg": _upper_probs(white=0.90, black=0.10),
            }
            # Make q10_other trigger two_sided on q10_fp_query (wait: let's keep q10 d_i=0.10 for Case 1,
            # and give person 11 one other image q11_other with black=0.90, white=0.10 so q11 gets mean 1.0!)
            anno.append(
                {
                    "id": 11, "cam_id": 1, "file_path": "G2APS/q11_other_fp.jpg",
                    "captions": ["A walker wears a black jacket."],
                }
            )
            dev_anno_path.write_text(json.dumps(anno, indent=2), encoding="utf-8")
            image_probs["G2APS/q11_other_fp.jpg"] = _upper_probs(black=0.90, white=0.10)  # q11 d_i=0.50, d_j=0.80 -> two_sided=1
            # Remove q10_other from anno so ONLY person 11 (1 other image -> 1/1) and person 12 (3 other images -> 1/3)
            # have other same-person images!
            anno = [row for row in anno if row["file_path"] != "G2APS/q10_other.jpg"]
            del image_probs["G2APS/q10_other.jpg"]
            dev_anno_path.write_text(json.dumps(anno, indent=2), encoding="utf-8")

            attr_table_path = tmp_path / "attr_table_dev_tune.json"
            attr_table_path.write_text(
                json.dumps({"text_slots": {}, "image_probs": image_probs}, indent=2, sort_keys=True),
                encoding="utf-8",
            )

            # Build per_query CSV (5 top-1 errors: Cases 1..5)
            csv_path = tmp_path / "per_query_dev_tune.csv"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(list(err_mod.REQUIRED_CSV_COLUMNS))
                # q0: Case 1 (text_conflict only)
                writer.writerow([0, 10, "G2APS", 0, "G2APS/q10.jpg", "A walker wears a white jacket.", 20, "G2APS", 0, "G2APS/t20_black.jpg", 0])
                # q1: Case 2 (one_sided only)
                writer.writerow([1, 11, "G2APS", 0, "G2APS/q11.jpg", "A walker wears a white jacket.", 21, "G2APS", 0, "G2APS/t21_black_weak.jpg", 0])
                # q2: Case 3 (two_sided at EXACT tau=0.3)
                writer.writerow([2, 12, "G2APS", 0, "G2APS/q12.jpg", "A walker wears a white jacket.", 20, "G2APS", 1, "G2APS/t20_black_exact03.jpg", 0])
                # q3: Case 4 (conflict skip -> not text_conflict)
                writer.writerow([3, 13, "G2APS", 1, "G2APS/q13.jpg", "A walker wears a red jacket.", 21, "G2APS", 1, "G2APS/t21_conflict.jpg", 0])
                # q4: Case 5 (non-mutex navy vs black -> not text_conflict)
                writer.writerow([4, 14, "G2APS", 1, "G2APS/q14.jpg", "A walker wears a dark blue jacket.", 20, "G2APS", 0, "G2APS/t20_black.jpg", 0])

            out_dir = tmp_path / "err_out"
            res = err_mod.run_error_analysis(
                per_query_csvs=[csv_path],
                dev_tune_anno=dev_anno_path,
                attr_table_path=attr_table_path,
                out_dir=out_dir,
                seed=42,
                split_ids_path=split_ids,
                n_bootstrap=100,
            )
            ov = res["report"]["multi_seed_mean"]["overall"]
            self.assertEqual(ov["n_errors_mean"], 5.0)
            # 3 of 5 have text_conflict (Cases 1, 2, 3); Cases 4 & 5 skipped
            self.assertAlmostEqual(ov["text_conflict"], 3.0 / 5.0, places=6)
            # 2 of 5 have one_sided at tau=0.3 (Cases 2, 3)
            self.assertAlmostEqual(ov["one_sided"], 2.0 / 5.0, places=6)
            # 1 of 5 has two_sided at tau=0.3 (Case 3, exact 0.3 boundary!)
            self.assertAlmostEqual(ov["two_sided"], 1.0 / 5.0, places=6)
            # At tau=0.4, Case 3 (0.3) no longer qualifies -> two_sided = 0.0
            self.assertAlmostEqual(ov["tau_curve"]["0.4"]["two_sided"], 0.0, places=6)
            # Verdict: 0.20 is in [0.15, 0.25) -> borderline
            self.assertEqual(res["report"]["verdict"], "borderline")

            # Same-person control averaging check:
            #   q1 (id=11, 1 other image -> 1.0) and q2 (id=12, 3 other images -> 1/3)
            #   Query-then-dataset mean = (1.0 + 1/3) / 2 = 2/3 (0.666667), NOT 0.5!
            sp = res["report"]["multi_seed_mean"]["controls"]["same_person_fpr"]
            self.assertEqual(sp["n_queries_mean"], 2.0)
            self.assertAlmostEqual(sp["two_sided"], 2.0 / 3.0, places=6)

            # Verdict boundary tests
            self.assertEqual(err_mod.determine_error_share_verdict(0.25), "pass")
            self.assertEqual(err_mod.determine_error_share_verdict(0.249999), "borderline")
            self.assertEqual(err_mod.determine_error_share_verdict(0.15), "borderline")
            self.assertEqual(err_mod.determine_error_share_verdict(0.149999), "fail")


class TestStage2GuardsDeterminismAndCoverage(unittest.TestCase):
    def test_both_scripts_reject_dev_decide_and_official_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            split_ids = _write_synthetic_split_ids(
                tmp_path / "split_ids.json",
                fit_ids=[1, 2],
                tune_ids=[10, 11],
                decide_ids=[90, 91],
            )
            fit_p = tmp_path / "fit.json"
            tune_p = tmp_path / "tune.json"
            decide_p = tmp_path / "decide.json"
            fit_p.write_text(json.dumps([{"id": 1, "cam_id": 0, "file_path": "G2APS/a.jpg", "captions": ["a man"]}]), encoding="utf-8")
            tune_p.write_text(json.dumps([{"id": 10, "cam_id": 0, "file_path": "G2APS/b.jpg", "captions": ["a man"]}]), encoding="utf-8")
            decide_p.write_text(json.dumps([{"id": 90, "cam_id": 0, "file_path": "G2APS/c.jpg", "captions": ["a man"]}]), encoding="utf-8")

            dummy_ckpt = tmp_path / "clip.pt"
            dummy_ckpt.write_bytes(b"placeholder")
            dummy_csv = tmp_path / "pq.csv"
            dummy_csv.write_text("query_idx\n", encoding="utf-8-sig")
            dummy_table = tmp_path / "tbl.json"
            dummy_table.write_text("{}", encoding="utf-8")

            # 1) build_attribute_probe rejects dev-decide as dev_tune_anno or fit_anno
            with self.assertRaises(DevDecideGuardError):
                probe_mod.main(
                    [
                        "--fit_anno", str(fit_p),
                        "--dev_tune_anno", str(decide_p),
                        "--image_dir", str(tmp_path),
                        "--clip_checkpoint", str(dummy_ckpt),
                        "--out_dir", str(tmp_path / "o1"),
                        "--split_ids", str(split_ids),
                    ]
                )
            with self.assertRaises(DevDecideGuardError):
                probe_mod.main(
                    [
                        "--fit_anno", str(decide_p),
                        "--dev_tune_anno", str(tune_p),
                        "--image_dir", str(tmp_path),
                        "--clip_checkpoint", str(dummy_ckpt),
                        "--out_dir", str(tmp_path / "o2"),
                        "--split_ids", str(split_ids),
                    ]
                )

            # 2) analyze_top1_errors rejects dev-decide as dev_tune_anno
            with self.assertRaises(DevDecideGuardError):
                err_mod.run_error_analysis(
                    per_query_csvs=[dummy_csv],
                    dev_tune_anno=decide_p,
                    attr_table_path=dummy_table,
                    out_dir=tmp_path / "o3",
                    split_ids_path=split_ids,
                )

            # 3) Official test SHA256 is rejected by BOTH scripts (tested via mocked sha256_file)
            with mock.patch("misc.split_guard.sha256_file", return_value=OFFICIAL_TEST_ANNO_SHA256):
                with self.assertRaises(OfficialTestSetGuardError):
                    probe_mod.main(
                        [
                            "--fit_anno", str(fit_p),
                            "--dev_tune_anno", str(tune_p),
                            "--image_dir", str(tmp_path),
                            "--clip_checkpoint", str(dummy_ckpt),
                            "--out_dir", str(tmp_path / "o4"),
                            "--split_ids", str(split_ids),
                        ]
                    )
                with self.assertRaises(OfficialTestSetGuardError):
                    err_mod.run_error_analysis(
                        per_query_csvs=[dummy_csv],
                        dev_tune_anno=tune_p,
                        attr_table_path=dummy_table,
                        out_dir=tmp_path / "o5",
                        split_ids_path=split_ids,
                    )

    def test_determinism_sha256_and_validate_coverage_for_both_scripts(self):
        fit_records, dev_records, X_fit, X_dev = _make_synthetic_probe_records_and_features(seed=11)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out1 = tmp_path / "probe_run1"
            out2 = tmp_path / "probe_run2"

            for out_dir in (out1, out2):
                probe_mod.run_probe_pipeline(
                    fit_records=fit_records,
                    dev_records=dev_records,
                    X_fit=X_fit,
                    X_dev=X_dev,
                    out_dir=out_dir,
                    seed=123,
                    smoke=True,
                    limit_images=None,
                    command=["build_attribute_probe.py"],
                    input_sha256={"fit_anno": "1" * 64, "dev_tune_anno": "2" * 64},
                    clip_parity={"min_cosine": 1.0, "mean_cosine": 1.0, "passed": True},
                    n_bootstrap=100,
                    min_eval_class_count=2,
                )

            # Identical SHA256 across all output files for identical seed
            for fname in (
                "attr_table_fit.json",
                "attr_table_dev_tune.json",
                "readability.json",
                "readability.csv",
                "run_info.json",
            ):
                self.assertEqual(
                    sha256_file(out1 / fname),
                    sha256_file(out2 / fname),
                    f"Non-deterministic output file: {fname}",
                )

            # Attribute tables pass AttributeLookupTable.from_file and validate_coverage;
            # unseen classes and no_bag are 0.0; hat is [0.5, 0.5]
            tbl_fit = AttributeLookupTable.from_file(out1 / "attr_table_fit.json")
            cov_fit = tbl_fit.validate_coverage([r["file_path"] for r in fit_records])
            self.assertEqual(cov_fit["coverage_rate"], 1.0)
            self.assertEqual(cov_fit["covered_images"], len(fit_records))

            tbl_dev = AttributeLookupTable.from_file(out1 / "attr_table_dev_tune.json")
            cov_dev = tbl_dev.validate_coverage([r["file_path"] for r in dev_records])
            self.assertEqual(cov_dev["coverage_rate"], 1.0)
            self.assertEqual(cov_dev["covered_images"], len(dev_records))

            no_bag_idx = SLOT_VOCAB["bag"].index("no_bag")
            unseen_color_idx = SLOT_VOCAB["upper_color"].index("purple")
            for tbl in (tbl_fit, tbl_dev):
                for probs in tbl.image_prob_by_path.values():
                    self.assertEqual(float(probs["bag"][no_bag_idx]), 0.0)
                    self.assertEqual(float(probs["upper_color"][unseen_color_idx]), 0.0)
                    self.assertTrue(np.allclose(probs["hat"], [0.5, 0.5], atol=1e-6))

            # Determinism test for analyze_top1_errors.py as well
            split_ids = _write_synthetic_split_ids(
                tmp_path / "split_ids.json",
                fit_ids=[r["id"] for r in fit_records],
                tune_ids=[r["id"] for r in dev_records],
                decide_ids=[999],
            )
            dev_anno_p = tmp_path / "dev_tune.json"
            dev_anno_p.write_text(
                json.dumps(
                    [
                        {
                            "id": r["id"],
                            "cam_id": r["cam_id"],
                            "file_path": r["file_path"],
                            "captions": r["captions"],
                        }
                        for r in dev_records
                    ],
                    indent=2,
                ),
                encoding="utf-8",
            )
            csv_p = tmp_path / "per_query_dev_tune.csv"
            with csv_p.open("w", encoding="utf-8-sig", newline="") as handle:
                w = csv.writer(handle)
                w.writerow(list(err_mod.REQUIRED_CSV_COLUMNS))
                for idx, r in enumerate(dev_records):
                    wrong = dev_records[(idx + 2) % len(dev_records)]
                    is_corr = 1 if wrong["id"] == r["id"] else 0
                    w.writerow(
                        [
                            idx,
                            r["id"],
                            r["source"],
                            r["cam_id"],
                            r["file_path"],
                            r["captions"][0],
                            wrong["id"],
                            wrong["source"],
                            wrong["cam_id"],
                            wrong["file_path"],
                            is_corr,
                        ]
                    )

            e1 = tmp_path / "err_run1"
            e2 = tmp_path / "err_run2"
            for out_dir in (e1, e2):
                err_mod.run_error_analysis(
                    per_query_csvs=[csv_p],
                    dev_tune_anno=dev_anno_p,
                    attr_table_path=out1 / "attr_table_dev_tune.json",
                    out_dir=out_dir,
                    seed=123,
                    split_ids_path=split_ids,
                    command=["analyze_top1_errors.py"],
                    n_bootstrap=100,
                )

            for fname in ("error_share.json", "error_share.csv", "error_samples.csv", "run_info.json"):
                self.assertEqual(
                    sha256_file(e1 / fname),
                    sha256_file(e2 / fname),
                    f"Non-deterministic error analysis output: {fname}",
                )


class TestStage2ClipMinimalViTParity(unittest.TestCase):
    def test_minimal_vit_b16_matches_torch_jit_encode_image(self):
        if CLIP_VIT_B16_PATH is None or not CLIP_VIT_B16_PATH.is_file():
            self.skipTest(
                "CLIP_VIT_B16_PATH not set or missing; set CLIP_VIT_B16_PATH to verify CLIP ViT-B/16 parity"
            )
        vit, parity = probe_mod.load_minimal_vit_and_verify_parity(
            CLIP_VIT_B16_PATH, seed=0, min_cosine=0.9999
        )
        self.assertTrue(parity["passed"])
        self.assertGreaterEqual(parity["min_cosine"], 0.9999)

        # Verify 2816-d output consists of 4 unit-L2-normalized segments (512 + 768 + 768 + 768)
        g = torch.Generator(device="cpu").manual_seed(1)
        x = torch.randn(2, 3, 224, 224, generator=g, dtype=torch.float32)
        cls_proj, feat_2816 = vit.forward_cls_and_2816(x)
        self.assertEqual(tuple(cls_proj.shape), (2, 512))
        self.assertEqual(tuple(feat_2816.shape), (2, 2816))
        for start, end in ((0, 512), (512, 1280), (1280, 2048), (2048, 2816)):
            norms = torch.linalg.vector_norm(feat_2816[:, start:end], dim=-1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
