#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Materialize fit / dev-tune / dev-decide split JSONs from official TAG-PEDES train_reid.json
and tracked splits/split_ids.json, verifying input and output SHA256 checksums strictly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SPLIT_FILE_SPECS = (
    ("fit", "fit", "fit_reid.json"),
    ("dev_tune", "dev-tune", "dev_tune_reid.json"),
    ("dev_decide", "dev-decide", "dev_decide_reid.json"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def materialize_splits(
    train_anno: Path,
    split_ids_path: Path,
    out_dir: Path,
) -> dict:
    """Reconstruct split JSON files and verify input & output SHA256 checksums.

    Raises RuntimeError / ValueError / FileNotFoundError on any mismatch.
    """
    train_anno = Path(train_anno).expanduser().resolve()
    split_ids_path = Path(split_ids_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()

    if not train_anno.is_file():
        raise FileNotFoundError(f"Official train_reid.json not found: {train_anno}")
    if not split_ids_path.is_file():
        raise FileNotFoundError(f"split_ids.json not found: {split_ids_path}")

    spec = json.loads(split_ids_path.read_text(encoding="utf-8"))
    expected_train_sha = str(spec.get("official_train_sha256", "")).strip().lower()
    if len(expected_train_sha) != 64:
        raise ValueError(f"Invalid or missing official_train_sha256 in {split_ids_path}")

    actual_train_sha = sha256_file(train_anno)
    if actual_train_sha.lower() != expected_train_sha:
        raise RuntimeError(
            "Input train_reid.json SHA256 mismatch!\n"
            f"  Expected: {expected_train_sha}\n"
            f"  Actual  : {actual_train_sha}\n"
            f"  File    : {train_anno}"
        )

    expected_split_shas = spec.get("expected_split_sha256")
    split_id_lists = spec.get("splits")
    if not isinstance(expected_split_shas, dict) or not isinstance(split_id_lists, dict):
        raise ValueError(f"split_ids.json missing required 'expected_split_sha256' or 'splits' mappings")

    id_to_split = {}
    for key, _, _ in SPLIT_FILE_SPECS:
        if key not in split_id_lists or not isinstance(split_id_lists[key], list) or not split_id_lists[key]:
            raise ValueError(f"split_ids.json missing non-empty splits['{key}']")
        exp_sha = str(expected_split_shas.get(key, "")).strip().lower()
        if len(exp_sha) != 64:
            raise ValueError(f"split_ids.json missing valid 64-char expected_split_sha256['{key}']")
        for raw_pid in split_id_lists[key]:
            pid = int(raw_pid)
            if pid in id_to_split:
                raise ValueError(f"Duplicate person ID {pid} across splits in {split_ids_path}")
            id_to_split[pid] = key

    train_anns = json.loads(train_anno.read_text(encoding="utf-8"))
    buckets = {key: [] for key, _, _ in SPLIT_FILE_SPECS}
    tag_by_key = {key: split_tag for key, split_tag, _ in SPLIT_FILE_SPECS}

    for entry in train_anns:
        pid = int(entry["id"])
        split_key = id_to_split.get(pid)
        if split_key is None:
            continue
        item = dict(entry)
        item["split"] = tag_by_key[split_key]
        buckets[split_key].append(item)

    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "official_train_sha256": actual_train_sha,
        "splits": {},
    }

    # Preserve exact byte-level serialization (indent=2, ensure_ascii=False, CRLF)
    # so SHA256 matches identically on both Windows and Linux.
    manifest_lines = []
    for key, _, filename in SPLIT_FILE_SPECS:
        out_path = out_dir / filename
        serialized = json.dumps(buckets[key], ensure_ascii=False, indent=2) + "\n"
        with out_path.open("w", encoding="utf-8", newline="\r\n") as handle:
            handle.write(serialized)

        actual_sha = sha256_file(out_path)
        expected_sha = str(expected_split_shas[key]).strip().lower()
        if actual_sha.lower() != expected_sha:
            raise RuntimeError(
                f"Materialized {filename} SHA256 mismatch!\n"
                f"  Expected: {expected_sha}\n"
                f"  Actual  : {actual_sha}\n"
                f"  File    : {out_path}"
            )
        n_ids = len({int(x["id"]) for x in buckets[key]})
        if n_ids != len(split_id_lists[key]):
            raise RuntimeError(
                f"Materialized {filename} ID count mismatch: got {n_ids}, expected {len(split_id_lists[key])}"
            )
        result["splits"][key] = {
            "path": str(out_path),
            "sha256": actual_sha,
            "num_ids": n_ids,
            "num_images": len(buckets[key]),
        }
        manifest_lines.append(f"{actual_sha}  {filename}")

    (out_dir / "splits.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Materialize TAG-PEDES diagnostic splits from official train_reid.json and split_ids.json"
    )
    parser.add_argument(
        "--train_anno",
        type=Path,
        required=True,
        help="Path to official TAG-PEDES train_reid.json",
    )
    parser.add_argument(
        "--split_ids",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "splits" / "split_ids.json",
        help="Path to split_ids.json (default: <repo>/splits/split_ids.json)",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        required=True,
        help="Output directory for materialized fit_reid.json, dev_tune_reid.json, dev_decide_reid.json",
    )
    args = parser.parse_args(argv)
    res = materialize_splits(args.train_anno, args.split_ids, args.out_dir)
    print(f"[OK] Verified official train_reid.json SHA256: {res['official_train_sha256']}")
    for key, _, filename in SPLIT_FILE_SPECS:
        info = res["splits"][key]
        print(
            f"[OK] {filename:20s} | IDs={info['num_ids']:4d} | imgs={info['num_images']:5d} | sha256={info['sha256']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
