#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export a source-stratified 200-caption audit CSV from fit_reid.json
for human precision verification (target >= 90%).

Human review columns are intentionally left BLANK.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from misc.text_attributes import SLOT_NAMES, parse_caption_attributes


def main():
    parser = argparse.ArgumentParser(description="Export stratified fit captions for attribute audit")
    parser.add_argument(
        "--fit_anno",
        type=Path,
        required=True,
        help="Path to materialized fit_reid.json",
    )
    parser.add_argument(
        "--out_csv",
        type=Path,
        required=True,
        help="Output path for the human-audit CSV",
    )
    parser.add_argument("--n_samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()

    anns = json.loads(args.fit_anno.read_text(encoding="utf-8"))
    by_source = defaultdict(list)
    for ann in anns:
        src = ann["file_path"].split("/")[0]
        for cap_idx, cap in enumerate(ann["captions"]):
            by_source[src].append(
                {
                    "source": src,
                    "person_id": ann["id"],
                    "cam_id": ann.get("cam_id", 1),
                    "file_path": ann["file_path"],
                    "caption_local_id": cap_idx,
                    "raw_caption": cap,
                }
            )

    total_caps = sum(len(v) for v in by_source.values())
    sources = sorted(by_source.keys())

    # Proportional quota with largest-remainder rounding so sum == n_samples exactly
    raw_quotas = {s: len(by_source[s]) * args.n_samples / total_caps for s in sources}
    quotas = {s: int(raw_quotas[s]) for s in sources}
    remainder = args.n_samples - sum(quotas.values())
    for s in sorted(sources, key=lambda x: -(raw_quotas[x] - quotas[x]))[:remainder]:
        quotas[s] += 1
    assert sum(quotas.values()) == args.n_samples

    rng = random.Random(args.seed)
    selected = []
    for s in sources:
        pool = list(by_source[s])
        rng.shuffle(pool)
        # Prefer unique images (and unique person_ids where possible) for broader diversity
        seen_fp = set()
        picked = []
        for item in pool:
            if item["file_path"] not in seen_fp:
                picked.append(item)
                seen_fp.add(item["file_path"])
                if len(picked) == quotas[s]:
                    break
        if len(picked) < quotas[s]:
            picked_keys = {(x["file_path"], x["caption_local_id"]) for x in picked}
            for item in pool:
                k = (item["file_path"], item["caption_local_id"])
                if k not in picked_keys:
                    picked.append(item)
                    if len(picked) == quotas[s]:
                        break
        selected.extend(picked)

    rng.shuffle(selected)
    assert len(selected) == args.n_samples

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "sample_idx",
        "source",
        "person_id",
        "cam_id",
        "file_path",
        "caption_local_id",
        "raw_caption",
        *SLOT_NAMES,
        "parsed_summary",
        "human_check_overall",
        "human_check_wrong_slots",
        "human_notes",
    ]

    slot_non_null = Counter()
    src_counts = Counter()
    with args.out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for idx, item in enumerate(selected, start=1):
            parsed = parse_caption_attributes(item["raw_caption"])
            for s in SLOT_NAMES:
                if parsed[s] is not None:
                    slot_non_null[s] += 1
            src_counts[item["source"]] += 1
            summary = "; ".join(f"{s}={parsed[s]}" for s in SLOT_NAMES if parsed[s] is not None)
            writer.writerow(
                [
                    idx,
                    item["source"],
                    item["person_id"],
                    item["cam_id"],
                    item["file_path"],
                    item["caption_local_id"],
                    item["raw_caption"],
                    *[parsed[s] if parsed[s] is not None else "" for s in SLOT_NAMES],
                    summary,
                    "",  # human_check_overall (intentionally blank)
                    "",  # human_check_wrong_slots (intentionally blank)
                    "",  # human_notes (intentionally blank)
                ]
            )

    sha = hashlib.sha256(args.out_csv.read_bytes()).hexdigest()
    print(f"[OK] Exported {len(selected)} captions to {args.out_csv}")
    print(f"SHA256: {sha}")
    print(f"Source counts: {dict(sorted(src_counts.items()))}")
    print("Non-empty parsed slot counts (out of 200):")
    for s in SLOT_NAMES:
        print(f"  {s:12s}: {slot_non_null[s]:3d}/200 ({100.0 * slot_non_null[s] / len(selected):.1f}%)")


if __name__ == "__main__":
    main()
