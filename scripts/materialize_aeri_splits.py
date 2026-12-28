#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Materialize all five standardized AERI-PEDES annotation JSONs from raw
train_caption.json, test_caption.json, and tracked splits/aeri_split_ids.json,
verifying input and output SHA256 checksums strictly.

Portable across Linux and Windows with zero dependency on overlap-check caches.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from misc.aeri_annotations import (
    AERI_DATASET_NAME,
    AERI_SPLIT_FILE_SPECS,
    build_all_aeri_split_records,
    sha256_file,
    write_reid_json,
)


def _is_valid_sha256(value) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip().lower()
    return len(s) == 64 and all(ch in "0123456789abcdef" for ch in s)


def _parse_pid_list(raw_list, field_name: str, split_ids_path: Path) -> list[int]:
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(f"{split_ids_path} missing non-empty list {field_name}")
    parsed = []
    for item in raw_list:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{split_ids_path} {field_name} contains non-integer ID: {item!r}")
        parsed.append(int(item))
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{split_ids_path} {field_name} contains duplicate person IDs")
    return parsed


def materialize_aeri_splits(
    train_anno: Path | str,
    test_anno: Path | str,
    split_ids_path: Path | str,
    out_dir: Path | str,
) -> dict:
    """Reconstruct all five AERI-PEDES JSON files and verify input & output SHA256 digests.

    Raises FileNotFoundError / ValueError / RuntimeError on any validation or hash mismatch.
    """
    train_anno = Path(train_anno).expanduser().resolve()
    test_anno = Path(test_anno).expanduser().resolve()
    split_ids_path = Path(split_ids_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()

    if not train_anno.is_file():
        raise FileNotFoundError(f"Official AERI-PEDES train_caption.json not found: {train_anno}")
    if not test_anno.is_file():
        raise FileNotFoundError(f"Official AERI-PEDES test_caption.json not found: {test_anno}")
    if not split_ids_path.is_file():
        raise FileNotFoundError(f"aeri_split_ids.json not found: {split_ids_path}")

    spec = json.loads(split_ids_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError(f"split_ids file must be a JSON object: {split_ids_path}")
    if spec.get("dataset") != AERI_DATASET_NAME:
        raise ValueError(
            f"Expected dataset={AERI_DATASET_NAME!r} in {split_ids_path}, got {spec.get('dataset')!r}"
        )

    expected_train_sha = spec.get("official_train_sha256")
    expected_test_sha = spec.get("official_test_sha256")
    if not _is_valid_sha256(expected_train_sha):
        raise ValueError(f"Invalid or missing official_train_sha256 in {split_ids_path}")
    if not _is_valid_sha256(expected_test_sha):
        raise ValueError(f"Invalid or missing official_test_sha256 in {split_ids_path}")
    expected_train_sha = expected_train_sha.strip().lower()
    expected_test_sha = expected_test_sha.strip().lower()

    actual_train_sha = sha256_file(train_anno)
    if actual_train_sha.lower() != expected_train_sha:
        raise RuntimeError(
            "Input AERI-PEDES train_caption.json SHA256 mismatch!\n"
            f"  Expected: {expected_train_sha}\n"
            f"  Actual  : {actual_train_sha}\n"
            f"  File    : {train_anno}"
        )

    actual_test_sha = sha256_file(test_anno)
    if actual_test_sha.lower() != expected_test_sha:
        raise RuntimeError(
            "Input AERI-PEDES test_caption.json SHA256 mismatch!\n"
            f"  Expected: {expected_test_sha}\n"
            f"  Actual  : {actual_test_sha}\n"
            f"  File    : {test_anno}"
        )

    expected_split_shas = spec.get("expected_split_sha256")
    split_id_lists = spec.get("splits")
    if not isinstance(expected_split_shas, dict) or not isinstance(split_id_lists, dict):
        raise ValueError(
            f"{split_ids_path} missing required 'expected_split_sha256' or 'splits' mappings"
        )

    for key, _, _ in AERI_SPLIT_FILE_SPECS:
        if not _is_valid_sha256(expected_split_shas.get(key)):
            raise ValueError(
                f"{split_ids_path} missing valid 64-char expected_split_sha256['{key}']"
            )

    fit_ids = _parse_pid_list(split_id_lists.get("fit"), "splits['fit']", split_ids_path)
    dev_tune_ids = _parse_pid_list(
        split_id_lists.get("dev_tune"), "splits['dev_tune']", split_ids_path
    )
    dev_decide_ids = _parse_pid_list(
        split_id_lists.get("dev_decide"), "splits['dev_decide']", split_ids_path
    )
    official_test_ids = _parse_pid_list(
        spec.get("official_test_ids"), "official_test_ids", split_ids_path
    )

    id_groups = {
        "fit": set(fit_ids),
        "dev_tune": set(dev_tune_ids),
        "dev_decide": set(dev_decide_ids),
        "official_test": set(official_test_ids),
    }
    group_names = tuple(id_groups.keys())
    for i in range(len(group_names)):
        for j in range(i + 1, len(group_names)):
            ga, gb = group_names[i], group_names[j]
            if id_groups[ga] & id_groups[gb]:
                raise ValueError(
                    f"Overlapping person IDs between {ga} and {gb} in {split_ids_path}"
                )

    train_rows = json.loads(train_anno.read_text(encoding="utf-8"))
    test_rows = json.loads(test_anno.read_text(encoding="utf-8"))

    actual_train_pids = {int(row["pid"]) for row in train_rows}
    expected_train_pids = id_groups["fit"] | id_groups["dev_tune"] | id_groups["dev_decide"]
    if actual_train_pids != expected_train_pids:
        raise RuntimeError(
            f"train_caption.json PIDs ({len(actual_train_pids)}) do not match "
            f"fit|dev_tune|dev_decide ({len(expected_train_pids)}) in {split_ids_path}"
        )

    actual_test_pids = {int(row["pid"]) for row in test_rows}
    if actual_test_pids != id_groups["official_test"]:
        raise RuntimeError(
            f"test_caption.json PIDs ({len(actual_test_pids)}) do not match "
            f"official_test_ids ({len(id_groups['official_test'])}) in {split_ids_path}"
        )

    records_by_key = build_all_aeri_split_records(
        train_rows,
        test_rows,
        fit_ids=fit_ids,
        dev_tune_ids=dev_tune_ids,
        dev_decide_ids=dev_decide_ids,
    )

    expected_id_counts = {
        "fit": len(fit_ids),
        "dev_tune": len(dev_tune_ids),
        "dev_decide": len(dev_decide_ids),
        "train_full": len(expected_train_pids),
        "official_test": len(official_test_ids),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "dataset": AERI_DATASET_NAME,
        "official_train_sha256": actual_train_sha,
        "official_test_sha256": actual_test_sha,
        "splits": {},
    }
    manifest_lines: list[str] = []

    for key, _, filename in AERI_SPLIT_FILE_SPECS:
        out_path = out_dir / filename
        actual_sha = write_reid_json(out_path, records_by_key[key])
        expected_sha = expected_split_shas[key].strip().lower()
        if actual_sha.lower() != expected_sha:
            raise RuntimeError(
                f"Materialized {filename} SHA256 mismatch!\n"
                f"  Expected: {expected_sha}\n"
                f"  Actual  : {actual_sha}\n"
                f"  File    : {out_path}"
            )
        n_ids = len({int(x["id"]) for x in records_by_key[key]})
        if n_ids != expected_id_counts[key]:
            raise RuntimeError(
                f"Materialized {filename} ID count mismatch: "
                f"got {n_ids}, expected {expected_id_counts[key]}"
            )
        n_caps = sum(len(x["captions"]) for x in records_by_key[key])
        result["splits"][key] = {
            "path": str(out_path),
            "sha256": actual_sha,
            "num_ids": n_ids,
            "num_entries": len(records_by_key[key]),
            "num_captions": n_caps,
        }
        manifest_lines.append(f"{actual_sha}  {filename}")

    (out_dir / "aeri_splits.sha256").write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n"
    )
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Materialize standardized AERI-PEDES split JSONs from official annotations and aeri_split_ids.json"
    )
    parser.add_argument(
        "--train_anno",
        type=Path,
        required=True,
        help="Path to official AERI-PEDES train_caption.json",
    )
    parser.add_argument(
        "--test_anno",
        type=Path,
        required=True,
        help="Path to official AERI-PEDES test_caption.json",
    )
    parser.add_argument(
        "--split_ids",
        type=Path,
        default=ROOT / "splits" / "aeri_split_ids.json",
        help="Path to aeri_split_ids.json (default: <repo>/splits/aeri_split_ids.json)",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        required=True,
        help="Output directory for materialized AERI-PEDES JSON files",
    )
    args = parser.parse_args(argv)
    res = materialize_aeri_splits(
        args.train_anno, args.test_anno, args.split_ids, args.out_dir
    )
    print(f"[OK] Verified official train_caption.json SHA256: {res['official_train_sha256']}")
    print(f"[OK] Verified official test_caption.json  SHA256: {res['official_test_sha256']}")
    for key, _, filename in AERI_SPLIT_FILE_SPECS:
        info = res["splits"][key]
        print(
            f"[OK] {filename:28s} | IDs={info['num_ids']:4d} | "
            f"entries={info['num_entries']:5d} | caps={info['num_captions']:5d} | "
            f"sha256={info['sha256']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
