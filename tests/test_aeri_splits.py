"""Automated verification suite for AERI-PEDES annotation conversion, splitting,
materialization, split guards, end-to-end mini runs, and real-dataset checks.

Portability:
  - Contains NO hardcoded local paths or dataset captions/filenames.
  - Optional external inputs are supplied via environment variables:
      AERI_PEDES_DIR     : path to official AERI-PEDES directory (train_caption.json, test_caption.json)
      CLIP_VIT_B16_PATH  : path to OpenAI CLIP ViT-B-16.pt checkpoint
  - Tests requiring unavailable external assets explicitly skip with a clear reason.
  - All synthetic test captions are hand-written sentences.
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

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from misc.aeri_annotations import (
    AERI_DATASET_NAME,
    AERI_SPLIT_FILE_SPECS,
    build_all_aeri_split_records,
    convert_dev_rows_to_reid,
    convert_official_test_to_reid,
    convert_train_rows_to_reid,
    normalize_aeri_path,
    sha256_file,
    validate_raw_aeri_annotations,
    write_reid_json,
)
from misc.caption_dataset import ps_train_dataset
from misc.split_guard import (
    DEFAULT_SPLIT_IDS_PATH,
    DevDecideGuardError,
    OfficialTestSetGuardError,
    SplitIDGuardError,
    check_annotation_file,
    load_split_ids,
)
from scripts.build_aeri_splits import compute_aeri_splits
from scripts.materialize_aeri_splits import materialize_aeri_splits

AERI_SPLIT_IDS_PATH = ROOT / "splits" / "aeri_split_ids.json"


def _env_path(var_name: str) -> Path | None:
    raw = os.environ.get(var_name, "").strip()
    return Path(raw).expanduser().resolve() if raw else None


AERI_PEDES_DIR = _env_path("AERI_PEDES_DIR")
CLIP_VIT_B16_PATH = _env_path("CLIP_VIT_B16_PATH")


def _make_synthetic_aeri_raw():
    """Create a small self-contained synthetic AERI-PEDES raw dataset for unit tests."""
    train_rows = [
        # Person 0: from_AG-VPReID, 2 aerial imgs, 2 captions (cap1 appears on both imgs)
        {
            "pid": 0,
            "split": "train",
            "image_id": 1001,
            "aerial_img": r"AERI-PEDES\from_AG-VPReID\air\train\1\tracklet_1\p0_air_1.jpg",
            "ground_img": r"AERI-PEDES\from_AG-VPReID\ground\train\1\tracklet_2\p0_gnd_1.jpg",
            "caption": "A person in a white shirt and dark trousers walks across a paved path.",
        },
        {
            "pid": 0,
            "split": "train",
            "image_id": 1002,
            "aerial_img": "AERI-PEDES/from_AG-VPReID/air/train/1/tracklet_1/p0_air_2.jpg",
            "ground_img": "AERI-PEDES/from_AG-VPReID/ground/train/1/tracklet_2/p0_gnd_1.jpg",
            "caption": "A person in a white shirt and dark trousers walks across a paved path.",
        },
        {
            "pid": 0,
            "split": "train",
            "image_id": 1003,
            "aerial_img": "AERI-PEDES/from_AG-VPReID/air/train/1/tracklet_1/p0_air_1.jpg",
            "ground_img": "AERI-PEDES/from_AG-VPReID/ground/train/1/tracklet_2/p0_gnd_2.jpg",
            "caption": "The walker wears a light top and carries a small black pack.",
        },
        # Person 5: AG-ReID.v2, 3 aerial imgs; img2 only carries repeated caption -> empty in dev
        {
            "pid": 5,
            "split": "train",
            "image_id": 2001,
            "aerial_img": "AERI-PEDES/AG-ReID.v2/train_all/P0005T01001A0/P0005T01001A0C0F001.jpg",
            "ground_img": "AERI-PEDES/AG-ReID.v2/train_all/P0005T01001A0/P0005T01001A0C2F001.jpg",
            "caption": "A commuter wearing a blue coat and grey pants.",
        },
        {
            "pid": 5,
            "split": "train",
            "image_id": 2002,
            "aerial_img": "AERI-PEDES/AG-ReID.v2/train_all/P0005T01001A0/P0005T01001A0C0F002.jpg",
            "ground_img": "AERI-PEDES/AG-ReID.v2/train_all/P0005T01001A0/P0005T01001A0C2F001.jpg",
            "caption": "A commuter wearing a blue coat and grey pants.",
        },
        {
            "pid": 5,
            "split": "train",
            "image_id": 2003,
            "aerial_img": "AERI-PEDES/AG-ReID.v2/train_all/P0005T01001A0/P0005T01001A0C0F003.jpg",
            "ground_img": "AERI-PEDES/AG-ReID.v2/train_all/P0005T01001A0/P0005T01001A0C2F002.jpg",
            "caption": "A pedestrian in a blue outer layer with white sneakers.",
        },
        # Person 8: G2APS-ReID, shares exact caption text with Person 5 to test per-pid dedup
        {
            "pid": 8,
            "split": "train",
            "image_id": 3001,
            "aerial_img": "AERI-PEDES/G2APS-ReID/bounding_box_train/8/0008_c0v1_0001.jpg",
            "ground_img": "AERI-PEDES/G2APS-ReID/bounding_box_train/8/0008_c3v1_0001.jpg",
            "caption": "A commuter wearing a blue coat and grey pants.",
        },
        {
            "pid": 8,
            "split": "train",
            "image_id": 3002,
            "aerial_img": "AERI-PEDES/G2APS-ReID/bounding_box_train/8/0008_c0v1_0002.jpg",
            "ground_img": "AERI-PEDES/G2APS-ReID/bounding_box_train/8/0008_c3v1_0002.jpg",
            "caption": "A person wearing a red jacket and black shorts.",
        },
    ]

    test_rows = [
        {
            "pid": 3523,
            "split": "test",
            "captions": [
                "A test pedestrian wears a yellow top and dark trousers.",
                "A test pedestrian wears a yellow top and dark trousers.",
                "The person walks forward with a shoulder bag.",
            ],
            "file_paths": [
                "AG-ReID.v2/gallery/P0099T02001A1/P0099T02001A1C0F001.jpg",
                "AG-ReID.v2/gallery/P0099T02001A1/P0099T02001A1C0F002.jpg",
            ],
            "ground_file_paths": [
                "AG-ReID.v2/gallery/P0099T02001A1/P0099T02001A1C2F001.jpg",
            ],
        },
        {
            "pid": 3524,
            "split": "test",
            "captions": [
                "A shopper wears a green hoodie and beige pants.",
            ],
            "file_paths": [
                "G2APS-ReID/bounding_box_test_c0/20/0020_c0v1_0001.jpg",
            ],
            "ground_file_paths": [
                "G2APS-ReID/bounding_box_test_c3/20/0020_c3v1_0001.jpg",
            ],
        },
    ]
    return train_rows, test_rows


class Test1AeriAnnotationConversion(unittest.TestCase):
    def test_path_normalization(self):
        self.assertEqual(
            normalize_aeri_path(r"AERI-PEDES\AG-ReID.v2\train_all\a.jpg"),
            "AG-ReID.v2/train_all/a.jpg",
        )
        self.assertEqual(
            normalize_aeri_path("G2APS-ReID/bounding_box_train/1/0001_c0v1_0001.jpg"),
            "G2APS-ReID/bounding_box_train/1/0001_c0v1_0001.jpg",
        )
        with self.assertRaises(ValueError):
            normalize_aeri_path("AERI-PEDES/../secret.jpg")

    def test_train_dev_test_conversion_rules_and_field_order(self):
        train_rows, test_rows = _make_synthetic_aeri_raw()

        # 1. train_full & fit: order preserved, no dedup, raw pid unchanged, exact field order
        full_recs = convert_train_rows_to_reid(train_rows, split_tag="train")
        self.assertEqual(len(full_recs), len(train_rows))
        expected_train_keys = [
            "id",
            "file_path",
            "captions",
            "cam_id",
            "split",
            "dataset",
            "image_id",
            "ground_file_path",
        ]
        for raw, rec in zip(train_rows, full_recs):
            self.assertEqual(list(rec.keys()), expected_train_keys)
            self.assertEqual(rec["id"], raw["pid"])
            self.assertEqual(rec["captions"], [raw["caption"]])
            self.assertEqual(rec["cam_id"], 0)
            self.assertEqual(rec["split"], "train")
            self.assertEqual(rec["dataset"], AERI_DATASET_NAME)
            self.assertEqual(rec["image_id"], raw["image_id"])
            self.assertFalse(rec["file_path"].startswith("AERI-PEDES/"))
            self.assertNotIn("\\", rec["file_path"])
            self.assertFalse(rec["ground_file_path"].startswith("AERI-PEDES/"))
            self.assertNotIn("\\", rec["ground_file_path"])

        fit_recs = convert_train_rows_to_reid(train_rows, split_tag="fit", allowed_pids={0, 8})
        self.assertEqual([r["id"] for r in fit_recs], [0, 0, 0, 8, 8])
        self.assertTrue(all(r["split"] == "fit" for r in fit_recs))

        # 2. dev-tune: aerial only, first-appearance order, per-pid caption dedup, empty captions kept
        dev_recs = convert_dev_rows_to_reid(train_rows, split_tag="dev-tune", allowed_pids={5, 8})
        expected_eval_keys = ["id", "file_path", "captions", "cam_id", "split", "dataset"]
        self.assertEqual(len(dev_recs), 5)  # 3 distinct aerials for pid=5 + 2 for pid=8
        for rec in dev_recs:
            self.assertEqual(list(rec.keys()), expected_eval_keys)
            self.assertEqual(rec["cam_id"], 0)
            self.assertEqual(rec["split"], "dev-tune")
            self.assertEqual(rec["dataset"], AERI_DATASET_NAME)

        # pid=5: img1 gets cap1, img2 gets [] (cap1 already seen for pid=5), img3 gets cap2
        self.assertEqual(dev_recs[0]["id"], 5)
        self.assertTrue(dev_recs[0]["file_path"].endswith("F001.jpg"))
        self.assertEqual(dev_recs[0]["captions"], ["A commuter wearing a blue coat and grey pants."])
        self.assertEqual(dev_recs[1]["id"], 5)
        self.assertTrue(dev_recs[1]["file_path"].endswith("F002.jpg"))
        self.assertEqual(dev_recs[1]["captions"], [])
        self.assertEqual(dev_recs[2]["id"], 5)
        self.assertTrue(dev_recs[2]["file_path"].endswith("F003.jpg"))
        self.assertEqual(
            dev_recs[2]["captions"],
            ["A pedestrian in a blue outer layer with white sneakers."],
        )
        # pid=8 keeps the same caption string as pid=5 because dedup is per-person
        self.assertEqual(dev_recs[3]["id"], 8)
        self.assertEqual(dev_recs[3]["captions"], ["A commuter wearing a blue coat and grey pants."])
        self.assertEqual(dev_recs[4]["id"], 8)
        self.assertEqual(dev_recs[4]["captions"], ["A person wearing a red jacket and black shorts."])

        # 3. official_test: official aerial order, ALL captions on first aerial img without dedup
        test_recs = convert_official_test_to_reid(test_rows)
        self.assertEqual(len(test_recs), 3)
        for rec in test_recs:
            self.assertEqual(list(rec.keys()), expected_eval_keys)
            self.assertEqual(rec["cam_id"], 0)
            self.assertEqual(rec["split"], "test")
            self.assertEqual(rec["dataset"], AERI_DATASET_NAME)
        self.assertEqual(test_recs[0]["id"], 3523)
        self.assertEqual(len(test_recs[0]["captions"]), 3)  # duplicate kept!
        self.assertEqual(test_recs[0]["captions"], test_rows[0]["captions"])
        self.assertEqual(test_recs[1]["id"], 3523)
        self.assertEqual(test_recs[1]["captions"], [])
        self.assertEqual(test_recs[2]["id"], 3524)
        self.assertEqual(test_recs[2]["captions"], test_rows[1]["captions"])

    def test_crlf_serialization(self):
        train_rows, _ = _make_synthetic_aeri_raw()
        recs = convert_train_rows_to_reid(train_rows[:1], split_tag="fit")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sample.json"
            digest = write_reid_json(out, recs)
            raw = out.read_bytes()
            self.assertIn(b"\r\n", raw)
            self.assertEqual(raw.replace(b"\r\n", b"").count(b"\n"), 0)
            self.assertEqual(digest, sha256_file(out))


class Test2AeriSplitRulesAndDeterminism(unittest.TestCase):
    def _build_synthetic_split_inputs(self):
        train_rows = []
        fsha_map = {}
        pmd5_map = {}
        img_id = 1

        def _add_train_pid(pid, src, pt_tag, alt_tag, n_aerial=2, fsha_override=None, pmd5_override=None):
            nonlocal img_id
            for k in range(n_aerial):
                if src == "from_AG-VPReID":
                    a_rel = f"from_AG-VPReID/air/train/{pid}/tracklet_1/p{pid}_a{k}.jpg"
                    g_rel = f"from_AG-VPReID/ground/train/{pid}/tracklet_2/p{pid}_g{k}.jpg"
                elif src == "AG-ReID.v2":
                    folder = f"{pt_tag}{alt_tag}"
                    a_rel = f"AG-ReID.v2/train_all/{folder}/{folder}C0F{pid:04d}{k:02d}.jpg"
                    g_rel = f"AG-ReID.v2/train_all/{folder}/{folder}C2F{pid:04d}{k:02d}.jpg"
                else:
                    a_rel = f"G2APS-ReID/bounding_box_train/{pid}/{pid:04d}_c0v1_{k:04d}.jpg"
                    g_rel = f"G2APS-ReID/bounding_box_train/{pid}/{pid:04d}_c3v1_{k:04d}.jpg"
                train_rows.append(
                    {
                        "pid": pid,
                        "split": "train",
                        "image_id": img_id,
                        "aerial_img": f"AERI-PEDES/{a_rel}",
                        "ground_img": f"AERI-PEDES/{g_rel}",
                        "caption": f"Synthetic person {pid} frame {k} wearing dark attire.",
                    }
                )
                img_id += 1
                fsha_map[a_rel] = fsha_override if (fsha_override and k == 0) else f"fsha_{a_rel}"
                pmd5_map[a_rel] = pmd5_override if (pmd5_override and k == 0) else f"pmd5_{a_rel}"
                fsha_map[g_rel] = f"fsha_{g_rel}"
                pmd5_map[g_rel] = f"pmd5_{g_rel}"

        # 1) from_AG-VPReID (pids 0..3) -> must ALL be fixed in fit
        for pid in range(0, 4):
            _add_train_pid(pid, "from_AG-VPReID", None, None, n_aerial=2)

        # 2) AG-ReID.v2:
        #    - pid 10 & 11 share P0001T00010 (A0 vs A1) -> atomic group
        _add_train_pid(10, "AG-ReID.v2", "P0001T00010", "A0", n_aerial=2)
        _add_train_pid(11, "AG-ReID.v2", "P0001T00010", "A1", n_aerial=2)
        #    - pid 12 & 13 share exact file SHA256 -> atomic group
        _add_train_pid(12, "AG-ReID.v2", "P0002T00010", "A0", n_aerial=2, fsha_override="DUP_FSHA_12_13")
        _add_train_pid(13, "AG-ReID.v2", "P0003T00010", "A0", n_aerial=2, fsha_override="DUP_FSHA_12_13")
        #    - pid 14 & 15 share exact pixel MD5 -> atomic group
        _add_train_pid(14, "AG-ReID.v2", "P0004T00010", "A1", n_aerial=2, pmd5_override="DUP_PMD5_14_15")
        _add_train_pid(15, "AG-ReID.v2", "P0005T00010", "A1", n_aerial=2, pmd5_override="DUP_PMD5_14_15")
        #    - pid 16 & 17 linked via near_pairs -> atomic group
        _add_train_pid(16, "AG-ReID.v2", "P0006T00010", "A2", n_aerial=2)
        _add_train_pid(17, "AG-ReID.v2", "P0007T00010", "A2", n_aerial=2)
        #    - pid 18 shares P#T# with test pid 1001, and pid 19 shares P#T# with pid 18 -> whole group fixed in fit
        _add_train_pid(18, "AG-ReID.v2", "P0999T09990", "A0", n_aerial=2)
        _add_train_pid(19, "AG-ReID.v2", "P0999T09990", "A1", n_aerial=2)
        #    - pid 20 has only 1 distinct aerial image -> fixed in fit
        _add_train_pid(20, "AG-ReID.v2", "P0020T00010", "A0", n_aerial=1)
        #    - pids 21..30 normal singletons
        for pid in range(21, 31):
            _add_train_pid(pid, "AG-ReID.v2", f"P{pid:04d}T00010", f"A{pid % 3}", n_aerial=2)

        # 3) G2APS-ReID:
        #    - pid 40 & 41 linked via near_pairs -> atomic group
        _add_train_pid(40, "G2APS-ReID", None, None, n_aerial=2)
        _add_train_pid(41, "G2APS-ReID", None, None, n_aerial=2)
        #    - pids 42..55 normal singletons
        for pid in range(42, 56):
            _add_train_pid(pid, "G2APS-ReID", None, None, n_aerial=2)

        test_rows = [
            {
                "pid": 1001,
                "split": "test",
                "captions": ["A test person wearing a white coat."],
                "file_paths": ["AG-ReID.v2/gallery/P0999T09990A2/P0999T09990A2C0F0001.jpg"],
                "ground_file_paths": ["AG-ReID.v2/gallery/P0999T09990A2/P0999T09990A2C2F0001.jpg"],
            },
            {
                "pid": 1002,
                "split": "test",
                "captions": ["A test person wearing a green shirt."],
                "file_paths": ["G2APS-ReID/bounding_box_test_c0/2/0002_c0v1_0001.jpg"],
                "ground_file_paths": ["G2APS-ReID/bounding_box_test_c3/2/0002_c3v1_0001.jpg"],
            },
        ]
        near_pairs = {
            (16, 17): {"near": 2, "strict": 1, "pix": 0},
            (40, 41): {"near": 1, "strict": 0, "pix": 0},
        }
        return train_rows, test_rows, fsha_map, pmd5_map, near_pairs

    def test_grouping_fixed_fit_and_same_seed_determinism(self):
        train_rows, test_rows, fsha_map, pmd5_map, near_pairs = self._build_synthetic_split_inputs()
        kwargs = dict(
            fsha_map=fsha_map,
            pmd5_map=pmd5_map,
            near_pairs=near_pairs,
            seed=20261228,
            target_dev_tune_by_source={"AG-ReID.v2": 4, "G2APS-ReID": 3},
            target_dev_decide_by_source={"AG-ReID.v2": 6, "G2APS-ReID": 5},
            max_stratum_error=1,
            expected_affected_test_pids=1,
        )
        plan1 = compute_aeri_splits(train_rows, test_rows, **kwargs)
        plan2 = compute_aeri_splits(train_rows, test_rows, **kwargs)
        self.assertEqual(plan1["splits"], plan2["splits"])

        fit_set = set(plan1["splits"]["fit"])
        tune_set = set(plan1["splits"]["dev_tune"])
        decide_set = set(plan1["splits"]["dev_decide"])

        # All from_AG-VPReID pids only in fit
        for pid in range(0, 4):
            self.assertIn(pid, fit_set)
            self.assertNotIn(pid, tune_set)
            self.assertNotIn(pid, decide_set)

        # Test-linked AG-ReID.v2 pid (18) AND its merged sibling (19) only in fit
        self.assertIn(18, fit_set)
        self.assertIn(19, fit_set)
        self.assertEqual(plan1["fixed_fit_summary"]["affected_test_pids"], [1001])

        # <2 aerial images pid (20) only in fit
        self.assertIn(20, fit_set)

        # Every merged pair stays in the exact same split
        def _split_of(pid):
            if pid in fit_set:
                return "fit"
            if pid in tune_set:
                return "dev-tune"
            return "dev-decide"

        for a, b in ((10, 11), (12, 13), (14, 15), (16, 17), (18, 19), (40, 41)):
            self.assertEqual(plan1["id_to_group"][a], plan1["id_to_group"][b])
            self.assertEqual(_split_of(a), _split_of(b))

        # Wrong expected_affected_test_pids triggers failure
        bad_kwargs = dict(kwargs, expected_affected_test_pids=17)
        with self.assertRaises(RuntimeError):
            compute_aeri_splits(train_rows, test_rows, **bad_kwargs)


class Test3AeriMaterialize(unittest.TestCase):
    def test_materialize_roundtrip_and_tamper_failures(self):
        train_rows, test_rows = _make_synthetic_aeri_raw()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_path = tmp_path / "train_caption.json"
            test_path = tmp_path / "test_caption.json"
            train_path.write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
            test_path.write_text(json.dumps(test_rows, indent=2), encoding="utf-8")

            records = build_all_aeri_split_records(
                train_rows,
                test_rows,
                fit_ids=[0],
                dev_tune_ids=[5],
                dev_decide_ids=[8],
            )
            ref_dir = tmp_path / "ref"
            expected_shas = {}
            for key, _, fname in AERI_SPLIT_FILE_SPECS:
                expected_shas[key] = write_reid_json(ref_dir / fname, records[key])

            spec = {
                "dataset": AERI_DATASET_NAME,
                "seed": 20261228,
                "official_train_sha256": sha256_file(train_path),
                "official_test_sha256": sha256_file(test_path),
                "expected_split_sha256": expected_shas,
                "splits": {"fit": [0], "dev_tune": [5], "dev_decide": [8]},
                "official_test_ids": [3523, 3524],
            }
            spec_path = tmp_path / "aeri_split_ids.json"
            spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

            # 1) Clean materialization passes and matches all 5 SHA256s
            out_ok = tmp_path / "mat_ok"
            res = materialize_aeri_splits(train_path, test_path, spec_path, out_ok)
            for key, _, _ in AERI_SPLIT_FILE_SPECS:
                self.assertEqual(res["splits"][key]["sha256"], expected_shas[key])

            # 2) Modified train_caption.json fails
            bad_train = tmp_path / "bad_train.json"
            mod_train = copy.deepcopy(train_rows)
            mod_train[0]["caption"] = "Modified synthetic caption."
            bad_train.write_text(json.dumps(mod_train, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                materialize_aeri_splits(bad_train, test_path, spec_path, tmp_path / "mat_bad1")

            # 3) Modified test_caption.json fails
            bad_test = tmp_path / "bad_test.json"
            mod_test = copy.deepcopy(test_rows)
            mod_test[0]["captions"].append("Extra test caption.")
            bad_test.write_text(json.dumps(mod_test, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                materialize_aeri_splits(train_path, bad_test, spec_path, tmp_path / "mat_bad2")

            # 4) Mismatched expected output SHA256 fails
            for tamper_key in ("fit", "dev_tune", "dev_decide", "train_full", "official_test"):
                bad_spec = copy.deepcopy(spec)
                bad_spec["expected_split_sha256"][tamper_key] = "0" * 64
                bad_spec_path = tmp_path / f"bad_spec_{tamper_key}.json"
                bad_spec_path.write_text(json.dumps(bad_spec, indent=2), encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    materialize_aeri_splits(
                        train_path, test_path, bad_spec_path, tmp_path / f"mat_bad_{tamper_key}"
                    )


class Test4AeriSplitGuards(unittest.TestCase):
    def _make_mini_aeri_env(self, tmp_path: Path):
        def _write(fname, pids, split_tag, dataset=AERI_DATASET_NAME):
            rows = []
            for pid in pids:
                row = {
                    "id": pid,
                    "file_path": f"G2APS-ReID/bounding_box_train/{pid}/{pid:04d}_c0v1_0001.jpg",
                    "captions": [f"Synthetic caption for person {pid}."],
                    "cam_id": 0,
                    "split": split_tag,
                }
                if dataset is not None:
                    row["dataset"] = dataset
                rows.append(row)
            p = tmp_path / fname
            sha = write_reid_json(p, rows)
            return p, sha, rows

        fit_p, fit_sha, fit_rows = _write("aeri_fit_reid.json", [0, 1, 2], "fit")
        tune_p, tune_sha, tune_rows = _write("aeri_dev_tune_reid.json", [10, 11], "dev-tune")
        decide_p, decide_sha, decide_rows = _write("aeri_dev_decide_reid.json", [20, 21], "dev-decide")
        full_p, full_sha, full_rows = _write("aeri_train_full_reid.json", [0, 1, 2, 10, 11, 20, 21], "train")
        test_p, test_sha, test_rows = _write("aeri_official_test_reid.json", [3523, 3524, 3525], "test")

        spec = {
            "dataset": AERI_DATASET_NAME,
            "seed": 20261228,
            "official_train_sha256": "1" * 64,
            "official_test_sha256": "2" * 64,
            "expected_split_sha256": {
                "fit": fit_sha,
                "dev_tune": tune_sha,
                "dev_decide": decide_sha,
                "train_full": full_sha,
                "official_test": test_sha,
            },
            "splits": {
                "fit": [0, 1, 2],
                "dev_tune": [10, 11],
                "dev_decide": [20, 21],
            },
            "official_test_ids": [3523, 3524, 3525],
        }
        spec_p = tmp_path / "aeri_split_ids.json"
        spec_p.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        return {
            "spec": spec,
            "spec_path": spec_p,
            "fit": (fit_p, fit_sha, fit_rows),
            "dev_tune": (tune_p, tune_sha, tune_rows),
            "dev_decide": (decide_p, decide_sha, decide_rows),
            "train_full": (full_p, full_sha, full_rows),
            "official_test": (test_p, test_sha, test_rows),
        }

    def test_load_split_ids_tag_aeri_validation_and_invalid_dataset(self):
        # 1) TAG default split_ids.json has no 'dataset' key; original return keys unchanged
        tag_info = load_split_ids(DEFAULT_SPLIT_IDS_PATH)
        self.assertNotIn("dataset", tag_info)
        self.assertEqual(
            set(tag_info.keys()),
            {
                "path",
                "sha256",
                "is_custom",
                "seed",
                "official_train_sha256",
                "expected_split_sha256",
                "fit_ids",
                "dev_tune_ids",
                "dev_decide_ids",
            },
        )

        # 2) Tracked splits/aeri_split_ids.json loads and has 4 disjoint ID sets
        aeri_info = load_split_ids(AERI_SPLIT_IDS_PATH)
        self.assertEqual(aeri_info["dataset"], AERI_DATASET_NAME)
        self.assertEqual(len(aeri_info["fit_ids"]), 2922)
        self.assertEqual(len(aeri_info["dev_tune_ids"]), 200)
        self.assertEqual(len(aeri_info["dev_decide_ids"]), 400)
        self.assertEqual(len(aeri_info["official_test_ids"]), 1000)

        # 3) Missing required fields, overlaps, and unsupported dataset values fail
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env = self._make_mini_aeri_env(tmp_path)
            base_spec = env["spec"]

            # Unsupported dataset values
            for bad_ds in ("UNKNOWN", "CUHK-PEDES", "", None, 42):
                p = tmp_path / f"bad_ds_{bad_ds}.json"
                s = copy.deepcopy(base_spec)
                s["dataset"] = bad_ds
                p.write_text(json.dumps(s), encoding="utf-8")
                with self.assertRaises(SplitIDGuardError):
                    load_split_ids(p)

            # Missing top-level AERI fields
            for req_field in (
                "seed",
                "official_train_sha256",
                "official_test_sha256",
                "expected_split_sha256",
                "splits",
                "official_test_ids",
            ):
                p = tmp_path / f"missing_{req_field}.json"
                s = copy.deepcopy(base_spec)
                del s[req_field]
                p.write_text(json.dumps(s), encoding="utf-8")
                with self.assertRaises(SplitIDGuardError):
                    load_split_ids(p)

            # Missing any expected_split_sha256 key
            for key in ("fit", "dev_tune", "dev_decide", "train_full", "official_test"):
                p = tmp_path / f"missing_sha_{key}.json"
                s = copy.deepcopy(base_spec)
                del s["expected_split_sha256"][key]
                p.write_text(json.dumps(s), encoding="utf-8")
                with self.assertRaises(SplitIDGuardError):
                    load_split_ids(p)

            # Overlap across any pair of the 4 groups
            overlap_cases = [
                ("fit_tune", lambda s: s["splits"]["dev_tune"].append(0)),
                ("fit_decide", lambda s: s["splits"]["dev_decide"].append(0)),
                ("tune_decide", lambda s: s["splits"]["dev_decide"].append(10)),
                ("fit_test", lambda s: s["official_test_ids"].append(0)),
                ("tune_test", lambda s: s["official_test_ids"].append(10)),
                ("decide_test", lambda s: s["official_test_ids"].append(20)),
            ]
            for name, mutate in overlap_cases:
                p = tmp_path / f"overlap_{name}.json"
                s = copy.deepcopy(base_spec)
                mutate(s)
                p.write_text(json.dumps(s), encoding="utf-8")
                with self.assertRaises(SplitIDGuardError):
                    load_split_ids(p)

    def test_aeri_check_annotation_file_all_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env = self._make_mini_aeri_env(tmp_path)
            aeri_info = load_split_ids(env["spec_path"])
            fit_p, fit_sha, fit_rows = env["fit"]
            tune_p, tune_sha, tune_rows = env["dev_tune"]
            decide_p, decide_sha, decide_rows = env["dev_decide"]
            full_p, full_sha, full_rows = env["train_full"]
            test_p, test_sha, test_rows = env["official_test"]

            # 1) Clean fit / dev_tune / final_full_train(train_full) / dev_decide(allowed) pass
            self.assertEqual(
                check_annotation_file(fit_p, role="train", eval_only=False, split_ids_info=aeri_info),
                (fit_sha, False),
            )
            self.assertEqual(
                check_annotation_file(tune_p, role="dev_tune", eval_only=False, split_ids_info=aeri_info),
                (tune_sha, False),
            )
            self.assertEqual(
                check_annotation_file(
                    full_p, role="train", eval_only=False, final_full_train=True, split_ids_info=aeri_info
                ),
                (full_sha, False),
            )
            self.assertEqual(
                check_annotation_file(
                    decide_p, role="eval", eval_only=True, allow_dev_decide=True, split_ids_info=aeri_info
                ),
                (decide_sha, False),
            )

            # 2) Every row must have dataset == "AERI-PEDES" (raw official JSON and TAG files rejected)
            raw_train_p = tmp_path / "raw_train_caption.json"
            raw_train_rows, raw_test_rows = _make_synthetic_aeri_raw()
            raw_train_p.write_text(json.dumps(raw_train_rows), encoding="utf-8")
            raw_test_p = tmp_path / "raw_test_caption.json"
            raw_test_p.write_text(json.dumps(raw_test_rows), encoding="utf-8")
            for raw_p in (raw_train_p, raw_test_p):
                with self.assertRaises(SplitIDGuardError) as ctx:
                    check_annotation_file(raw_p, role="train", eval_only=False, split_ids_info=aeri_info)
                self.assertIn("AERI-PEDES", str(ctx.exception))
                self.assertNotIn("TAG-PEDES", str(ctx.exception))

            one_bad_ds = copy.deepcopy(fit_rows)
            one_bad_ds[-1]["dataset"] = "TAG-PEDES"
            one_bad_ds_p = tmp_path / "one_bad_ds.json"
            one_bad_ds_p.write_text(json.dumps(one_bad_ds), encoding="utf-8")
            with self.assertRaises(SplitIDGuardError) as ctx:
                check_annotation_file(one_bad_ds_p, role="train", eval_only=False, split_ids_info=aeri_info)
            self.assertIn("AERI-PEDES", str(ctx.exception))

            # TAG annotation file passed with AERI split_ids -> rejected
            tag_like_p = tmp_path / "tag_like.json"
            tag_like_rows = [
                {"id": 0, "file_path": "G2APS/a.jpg", "captions": ["Synthetic text."], "cam_id": 0, "split": "fit"}
            ]
            tag_like_p.write_text(json.dumps(tag_like_rows), encoding="utf-8")
            with self.assertRaises(SplitIDGuardError):
                check_annotation_file(tag_like_p, role="train", eval_only=False, split_ids_info=aeri_info)

            # 3) AERI file passed with default TAG split_ids -> rejected with --split_ids_file hint
            for aeri_f in (fit_p, tune_p, test_p):
                with self.assertRaises(SplitIDGuardError) as ctx:
                    check_annotation_file(aeri_f, role="train", eval_only=False)
                self.assertIn("--split_ids_file splits/aeri_split_ids.json", str(ctx.exception))

            # 4) Official test rules: never train (including --final_full_train), eval requires BOTH flags + exact SHA
            for ff in (False, True):
                with self.assertRaises(OfficialTestSetGuardError) as ctx:
                    check_annotation_file(
                        test_p, role="train", eval_only=False, final_full_train=ff, split_ids_info=aeri_info
                    )
                self.assertIn("AERI-PEDES", str(ctx.exception))
                self.assertNotIn("TAG-PEDES", str(ctx.exception))

            # Mixing even 1 official test ID into fit or train_full -> rejected even under --final_full_train
            mixed_train_test = tmp_path / "mixed_train_test.json"
            mixed_train_test.write_text(json.dumps(fit_rows + test_rows[:1]), encoding="utf-8")
            for ff in (False, True):
                with self.assertRaises(OfficialTestSetGuardError) as ctx:
                    check_annotation_file(
                        mixed_train_test, role="train", eval_only=False, final_full_train=ff, split_ids_info=aeri_info
                    )
                self.assertIn("AERI-PEDES", str(ctx.exception))
                self.assertNotIn("TAG-PEDES", str(ctx.exception))

            # Mixing 1 official test ID into dev_tune for eval -> rejected even with allow_test_sanity
            mixed_eval_test = tmp_path / "mixed_eval_test.json"
            mixed_eval_test.write_text(json.dumps(tune_rows + test_rows[:1]), encoding="utf-8")
            with self.assertRaises(OfficialTestSetGuardError) as ctx:
                check_annotation_file(
                    mixed_eval_test,
                    role="eval",
                    eval_only=True,
                    allow_test_sanity=True,
                    split_ids_info=aeri_info,
                )
            self.assertIn("AERI-PEDES", str(ctx.exception))
            self.assertNotIn("TAG-PEDES", str(ctx.exception))

            # Custom official test subset -> rejected even with eval_only + allow_test_sanity
            test_subset_p = tmp_path / "test_subset.json"
            write_reid_json(test_subset_p, test_rows[:2])
            with self.assertRaises(OfficialTestSetGuardError) as ctx:
                check_annotation_file(
                    test_subset_p,
                    role="eval",
                    eval_only=True,
                    allow_test_sanity=True,
                    split_ids_info=aeri_info,
                )
            self.assertIn("AERI-PEDES", str(ctx.exception))
            self.assertNotIn("TAG-PEDES", str(ctx.exception))

            # Exact official test without allow_test_sanity or without eval_only -> rejected
            with self.assertRaises(OfficialTestSetGuardError) as ctx:
                check_annotation_file(
                    test_p, role="eval", eval_only=True, allow_test_sanity=False, split_ids_info=aeri_info
                )
            self.assertIn("AERI-PEDES", str(ctx.exception))
            self.assertNotIn("TAG-PEDES", str(ctx.exception))
            with self.assertRaises(OfficialTestSetGuardError):
                check_annotation_file(
                    test_p, role="eval", eval_only=False, allow_test_sanity=True, split_ids_info=aeri_info
                )

            # Exact official test WITH eval_only + allow_test_sanity -> allowed!
            got_sha, is_off = check_annotation_file(
                test_p, role="eval", eval_only=True, allow_test_sanity=True, split_ids_info=aeri_info
            )
            self.assertEqual(got_sha, test_sha)
            self.assertTrue(is_off)

            # 5) Shifted IDs (-1) / unknown IDs outside the 4 sets -> SplitIDGuardError
            shifted_fit = copy.deepcopy(fit_rows)
            for r in shifted_fit:
                r["id"] -= 1  # 0 -> -1
            shifted_fit_p = tmp_path / "shifted_fit.json"
            shifted_fit_p.write_text(json.dumps(shifted_fit), encoding="utf-8")
            for ff in (False, True):
                with self.assertRaises(SplitIDGuardError) as ctx:
                    check_annotation_file(
                        shifted_fit_p,
                        role="train",
                        eval_only=False,
                        final_full_train=ff,
                        split_ids_info=aeri_info,
                    )
                self.assertIn("AERI-PEDES", str(ctx.exception))
                self.assertNotIn("TAG-PEDES", str(ctx.exception))

            # Shifted official test (-1 -> 3522..3524) rejected even with allow_test_sanity
            shifted_test = copy.deepcopy(test_rows)
            for r in shifted_test:
                r["id"] -= 1
            shifted_test_p = tmp_path / "shifted_test.json"
            shifted_test_p.write_text(json.dumps(shifted_test), encoding="utf-8")
            with self.assertRaises((OfficialTestSetGuardError, SplitIDGuardError)):
                check_annotation_file(
                    shifted_test_p,
                    role="eval",
                    eval_only=True,
                    allow_test_sanity=True,
                    split_ids_info=aeri_info,
                )

            # 6) fit / dev_tune / dev_decide boundary checks
            with self.assertRaises(DevDecideGuardError) as ctx:
                check_annotation_file(full_p, role="train", eval_only=False, split_ids_info=aeri_info)
            self.assertIn("AERI-PEDES", str(ctx.exception))
            self.assertNotIn("TAG-PEDES", str(ctx.exception))

            with self.assertRaises(DevDecideGuardError):
                check_annotation_file(
                    tune_p, role="dev_tune", eval_only=False, final_full_train=True, split_ids_info=aeri_info
                )
            with self.assertRaises(SplitIDGuardError):
                check_annotation_file(tune_p, role="train", eval_only=False, split_ids_info=aeri_info)
            with self.assertRaises(SplitIDGuardError):
                check_annotation_file(fit_p, role="dev_tune", eval_only=False, split_ids_info=aeri_info)
            with self.assertRaises(DevDecideGuardError):
                check_annotation_file(
                    decide_p, role="eval", eval_only=True, allow_dev_decide=False, split_ids_info=aeri_info
                )


class Test5AeriEndToEndMiniRuns(unittest.TestCase):
    def setUp(self):
        if CLIP_VIT_B16_PATH is None or not CLIP_VIT_B16_PATH.is_file():
            self.skipTest(
                "CLIP_VIT_B16_PATH environment variable not set or ViT-B-16.pt missing"
            )

    def _base_env(self, port: int):
        env = os.environ.copy()
        env["RANK"] = "0"
        env["LOCAL_RANK"] = "0"
        env["WORLD_SIZE"] = "1"
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(port)
        return env

    def _create_mini_aeri_dataset(self, root: Path):
        img_root = root / "aeri_images"
        img_root.mkdir(parents=True, exist_ok=True)

        def _save_img(rel: str, rgb: tuple[int, int, int]):
            p = img_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), color=rgb).save(p, format="JPEG")

        train_rows = []
        img_id = 1
        # 5 fit persons (non-zero raw PIDs 10..14), 2 dev-tune (20..21), 2 dev-decide (30..31)
        specs = [
            (10, "from_AG-VPReID/air/train/10/tracklet_1/p10_a0.jpg", "from_AG-VPReID/ground/train/10/tracklet_2/p10_g0.jpg", (230, 230, 230), "A male wearing a white t-shirt and black pants."),
            (10, "from_AG-VPReID/air/train/10/tracklet_1/p10_a1.jpg", "from_AG-VPReID/ground/train/10/tracklet_2/p10_g1.jpg", (220, 220, 220), "A male in a white top carrying a backpack."),
            (11, "AG-ReID.v2/train_all/P0011T01001A0/P0011T01001A0C0F001.jpg", "AG-ReID.v2/train_all/P0011T01001A0/P0011T01001A0C2F001.jpg", (200, 30, 30), "A female wearing a red jacket and blue jeans."),
            (12, "G2APS-ReID/bounding_box_train/12/0012_c0v1_0001.jpg", "G2APS-ReID/bounding_box_train/12/0012_c3v1_0001.jpg", (30, 180, 30), "A male wearing a green hoodie and grey trousers."),
            (13, "AG-ReID.v2/train_all/P0013T01001A1/P0013T01001A1C0F001.jpg", "AG-ReID.v2/train_all/P0013T01001A1/P0013T01001A1C2F001.jpg", (30, 60, 200), "A male wearing a blue coat and dark pants."),
            (14, "G2APS-ReID/bounding_box_train/14/0014_c0v1_0001.jpg", "G2APS-ReID/bounding_box_train/14/0014_c3v1_0001.jpg", (230, 200, 40), "A female wearing a yellow top and black skirt."),
            # dev-tune (pid 20 has 2 aerial imgs, second repeats cap -> tests empty captions in eval!)
            (20, "AG-ReID.v2/train_all/P0020T01001A0/P0020T01001A0C0F001.jpg", "AG-ReID.v2/train_all/P0020T01001A0/P0020T01001A0C2F001.jpg", (180, 90, 140), "A female wearing a pink blouse and white pants."),
            (20, "AG-ReID.v2/train_all/P0020T01001A0/P0020T01001A0C0F002.jpg", "AG-ReID.v2/train_all/P0020T01001A0/P0020T01001A0C2F001.jpg", (175, 85, 135), "A female wearing a pink blouse and white pants."),
            (21, "G2APS-ReID/bounding_box_train/21/0021_c0v1_0001.jpg", "G2APS-ReID/bounding_box_train/21/0021_c3v1_0001.jpg", (40, 40, 40), "A male wearing a black jacket and beige shorts."),
            (21, "G2APS-ReID/bounding_box_train/21/0021_c0v1_0002.jpg", "G2APS-ReID/bounding_box_train/21/0021_c3v1_0002.jpg", (45, 45, 45), "A male in dark clothing with white shoes."),
            # dev-decide
            (30, "AG-ReID.v2/train_all/P0030T01001A2/P0030T01001A2C0F001.jpg", "AG-ReID.v2/train_all/P0030T01001A2/P0030T01001A2C2F001.jpg", (120, 70, 30), "A male wearing a brown coat and grey pants."),
            (31, "G2APS-ReID/bounding_box_train/31/0031_c0v1_0001.jpg", "G2APS-ReID/bounding_box_train/31/0031_c3v1_0001.jpg", (130, 30, 180), "A female wearing a purple sweater and black pants."),
        ]
        for pid, a_rel, g_rel, rgb, cap in specs:
            _save_img(a_rel, rgb)
            _save_img(g_rel, rgb)
            train_rows.append(
                {
                    "pid": pid,
                    "split": "train",
                    "image_id": img_id,
                    "aerial_img": f"AERI-PEDES/{a_rel}",
                    "ground_img": f"AERI-PEDES/{g_rel}",
                    "caption": cap,
                }
            )
            img_id += 1

        test_imgs = [
            ("AG-ReID.v2/gallery/P0050T01001A0/P0050T01001A0C0F001.jpg", (60, 150, 150)),
            ("AG-ReID.v2/gallery/P0050T01001A0/P0050T01001A0C0F002.jpg", (65, 155, 155)),
            ("G2APS-ReID/bounding_box_test_c0/51/0051_c0v1_0001.jpg", (210, 120, 40)),
        ]
        for rel, rgb in test_imgs:
            _save_img(rel, rgb)

        test_rows = [
            {
                "pid": 50,
                "split": "test",
                "captions": [
                    "A person wearing a teal jacket and black pants.",
                    "The pedestrian walks wearing dark shoes.",
                ],
                "file_paths": [test_imgs[0][0], test_imgs[1][0]],
                "ground_file_paths": [],
            },
            {
                "pid": 51,
                "split": "test",
                "captions": ["A person wearing an orange hoodie and blue jeans."],
                "file_paths": [test_imgs[2][0]],
                "ground_file_paths": [],
            },
        ]

        raw_train_p = root / "train_caption.json"
        raw_test_p = root / "test_caption.json"
        raw_train_p.write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
        raw_test_p.write_text(json.dumps(test_rows, indent=2), encoding="utf-8")

        records = build_all_aeri_split_records(
            train_rows,
            test_rows,
            fit_ids=[10, 11, 12, 13, 14],
            dev_tune_ids=[20, 21],
            dev_decide_ids=[30, 31],
        )
        split_dir = root / "splits_out"
        paths = {}
        shas = {}
        for key, _, fname in AERI_SPLIT_FILE_SPECS:
            p = split_dir / fname
            shas[key] = write_reid_json(p, records[key])
            paths[key] = p

        split_ids_p = root / "mini_aeri_split_ids.json"
        split_ids_p.write_text(
            json.dumps(
                {
                    "dataset": AERI_DATASET_NAME,
                    "seed": 20261228,
                    "official_train_sha256": sha256_file(raw_train_p),
                    "official_test_sha256": sha256_file(raw_test_p),
                    "expected_split_sha256": shas,
                    "splits": {
                        "fit": [10, 11, 12, 13, 14],
                        "dev_tune": [20, 21],
                        "dev_decide": [30, 31],
                    },
                    "official_test_ids": [50, 51],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return img_root, paths, split_ids_p, records

    def test_mini_e2e_aeri_a0_train_and_test_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_root, paths, split_ids_p, records = self._create_mini_aeri_dataset(tmp_path)
            out_root = tmp_path / "runs"
            common = [
                sys.executable,
                str(ROOT / "main.py"),
                "--config",
                str(ROOT / "config" / "config_diag_local.yaml"),
                "--anno_dir",
                str(tmp_path),
                "--image_dir",
                str(img_root),
                "--clip_checkpoint",
                str(CLIP_VIT_B16_PATH),
                "--output_dir",
                str(out_root),
            ]

            # 1) Passing AERI files without --split_ids_file fails with explicit hint
            proc_wrong_guard = subprocess.run(
                common
                + [
                    "--exp_name",
                    "aeri_missing_split_ids",
                    "--train_anno_file",
                    str(paths["fit"]),
                    "--dev_tune_anno_file",
                    str(paths["dev_tune"]),
                    "--batch_size",
                    "4",
                    "--epoch",
                    "1",
                    "--disable_moe",
                ],
                cwd=str(ROOT),
                env=self._base_env(29710),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            self.assertNotEqual(proc_wrong_guard.returncode, 0)
            self.assertIn(
                "--split_ids_file splits/aeri_split_ids.json",
                proc_wrong_guard.stderr + proc_wrong_guard.stdout,
            )

            # 2) Train 1 epoch A0 on mini AERI fit + evaluate dev-tune
            proc_train = subprocess.run(
                common
                + [
                    "--split_ids_file",
                    str(split_ids_p),
                    "--exp_name",
                    "mini_aeri_a0",
                    "--train_anno_file",
                    str(paths["fit"]),
                    "--dev_tune_anno_file",
                    str(paths["dev_tune"]),
                    "--backbone",
                    "ViT-B/16",
                    "--batch_size",
                    "4",
                    "--test_batch_size",
                    "4",
                    "--epoch",
                    "1",
                    "--grad_checkpoint",
                    "--disable_moe",
                    "--save_last",
                    "--no_save_best",
                    "--itc_block_size",
                    "0",
                    "--seed",
                    "0",
                ],
                cwd=str(ROOT),
                env=self._base_env(29711),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
            self.assertEqual(proc_train.returncode, 0, f"STDERR:\n{proc_train.stderr}")
            rd = list(out_root.glob("*_mini_aeri_a0"))[0]
            ckpt_last = rd / "checkpoint_last.pth"
            self.assertTrue(ckpt_last.is_file())
            self.assertTrue((rd / "per_query_dev_tune.csv").is_file())
            ckpt = torch.load(ckpt_last, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["model"]["classifier.weight"].shape[0], 5)

            # 3) --eval_only on official test WITHOUT --allow_test_sanity MUST be blocked
            proc_test_blocked = subprocess.run(
                common
                + [
                    "--split_ids_file",
                    str(split_ids_p),
                    "--exp_name",
                    "mini_aeri_test_blocked",
                    "--eval_only",
                    "--resume",
                    str(ckpt_last),
                    "--train_anno_file",
                    str(paths["fit"]),
                    "--eval_anno_file",
                    str(paths["official_test"]),
                    "--disable_moe",
                    "--seed",
                    "0",
                ],
                cwd=str(ROOT),
                env=self._base_env(29712),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            self.assertNotEqual(proc_test_blocked.returncode, 0)
            combined_blocked = proc_test_blocked.stderr + proc_test_blocked.stdout
            self.assertIn("AERI-PEDES", combined_blocked)

            # 4) --eval_only on a custom test subset WITH --allow_test_sanity MUST be blocked
            subset_p = tmp_path / "mini_test_subset.json"
            write_reid_json(subset_p, records["official_test"][:2])
            proc_subset_blocked = subprocess.run(
                common
                + [
                    "--split_ids_file",
                    str(split_ids_p),
                    "--exp_name",
                    "mini_aeri_subset_blocked",
                    "--eval_only",
                    "--allow_test_sanity",
                    "--resume",
                    str(ckpt_last),
                    "--train_anno_file",
                    str(paths["fit"]),
                    "--eval_anno_file",
                    str(subset_p),
                    "--disable_moe",
                    "--seed",
                    "0",
                ],
                cwd=str(ROOT),
                env=self._base_env(29713),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
            self.assertNotEqual(proc_subset_blocked.returncode, 0)

            # 5) --eval_only on exact official test WITH --allow_test_sanity MUST pass
            proc_test_ok = subprocess.run(
                common
                + [
                    "--split_ids_file",
                    str(split_ids_p),
                    "--exp_name",
                    "mini_aeri_test_ok",
                    "--eval_only",
                    "--allow_test_sanity",
                    "--resume",
                    str(ckpt_last),
                    "--train_anno_file",
                    str(paths["fit"]),
                    "--eval_anno_file",
                    str(paths["official_test"]),
                    "--disable_moe",
                    "--seed",
                    "0",
                ],
                cwd=str(ROOT),
                env=self._base_env(29714),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
            )
            self.assertEqual(proc_test_ok.returncode, 0, f"STDERR:\n{proc_test_ok.stderr}")
            ed = list(out_root.glob("*_mini_aeri_test_ok"))[0]
            eval_log = (ed / "train.log").read_text(encoding="utf-8")
            self.assertIn("OFFICIAL AERI-PEDES TEST SET SANITY CHECK ENABLED", eval_log)


class Test6AeriRealDatasetMaterialize(unittest.TestCase):
    def test_real_aeri_materialize_sha256_counts_and_guards(self):
        if (
            AERI_PEDES_DIR is None
            or not (AERI_PEDES_DIR / "train_caption.json").is_file()
            or not (AERI_PEDES_DIR / "test_caption.json").is_file()
        ):
            self.skipTest(
                "AERI_PEDES_DIR environment variable not set or missing train_caption.json/test_caption.json"
            )

        train_anno = AERI_PEDES_DIR / "train_caption.json"
        test_anno = AERI_PEDES_DIR / "test_caption.json"
        train_sha = sha256_file(train_anno)
        test_sha = sha256_file(test_anno)
        train_rows = json.loads(train_anno.read_text(encoding="utf-8"))
        test_rows = json.loads(test_anno.read_text(encoding="utf-8"))

        # Verify all Section 1 raw data counts, SHA256 prefixes, views, and file existence
        raw_stats = validate_raw_aeri_annotations(
            AERI_PEDES_DIR,
            train_rows,
            test_rows,
            train_sha256=train_sha,
            test_sha256=test_sha,
            verify_files=True,
            verify_official_counts=True,
        )
        self.assertEqual(raw_stats["train_rows"], 76007)
        self.assertEqual(raw_stats["train_num_pids"], 3522)
        self.assertEqual(raw_stats["test_num_pids"], 1000)
        self.assertEqual(raw_stats["test_aerial"], 5525)
        self.assertEqual(raw_stats["test_captions"], 6141)

        # Materialize all 5 files and verify SHA256s against tracked splits/aeri_split_ids.json
        aeri_info = load_split_ids(AERI_SPLIT_IDS_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            res = materialize_aeri_splits(train_anno, test_anno, AERI_SPLIT_IDS_PATH, Path(tmp))
            for key, _, _ in AERI_SPLIT_FILE_SPECS:
                self.assertEqual(
                    res["splits"][key]["sha256"],
                    aeri_info["expected_split_sha256"][key],
                )
            self.assertEqual(res["splits"]["fit"]["num_ids"], 2922)
            self.assertEqual(res["splits"]["dev_tune"]["num_ids"], 200)
            self.assertEqual(res["splits"]["dev_decide"]["num_ids"], 400)
            self.assertEqual(res["splits"]["train_full"]["num_ids"], 3522)
            self.assertEqual(res["splits"]["train_full"]["num_entries"], 76007)
            self.assertEqual(res["splits"]["official_test"]["num_ids"], 1000)
            self.assertEqual(res["splits"]["official_test"]["num_entries"], 5525)
            self.assertEqual(res["splits"]["official_test"]["num_captions"], 6141)

            # Verify ps_train_dataset class IDs on materialized fit split
            fit_file = Path(res["splits"]["fit"]["path"])
            ds = ps_train_dataset(
                tmp,
                str(AERI_PEDES_DIR),
                transform=None,
                split="fit",
                max_words=77,
                text_length=77,
                ann_file=str(fit_file),
            )
            class_ids = sorted({pair[3] for pair in ds.pairs})
            self.assertEqual(len(ds.person2text), 2922)
            self.assertEqual(class_ids, list(range(2922)))

            # Verify guard behavior on real materialized files (no evaluation run)
            check_annotation_file(fit_file, role="train", eval_only=False, split_ids_info=aeri_info)
            check_annotation_file(
                res["splits"]["dev_tune"]["path"],
                role="dev_tune",
                eval_only=False,
                split_ids_info=aeri_info,
            )
            check_annotation_file(
                res["splits"]["train_full"]["path"],
                role="train",
                eval_only=False,
                final_full_train=True,
                split_ids_info=aeri_info,
            )
            with self.assertRaises(OfficialTestSetGuardError):
                check_annotation_file(
                    res["splits"]["official_test"]["path"],
                    role="eval",
                    eval_only=True,
                    allow_test_sanity=False,
                    split_ids_info=aeri_info,
                )
            with self.assertRaises(SplitIDGuardError) as ctx:
                check_annotation_file(fit_file, role="train", eval_only=False)
            self.assertIn("--split_ids_file splits/aeri_split_ids.json", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
