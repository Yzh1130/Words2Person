#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build deterministic group-stratified fit / dev-tune / dev-decide splits
from official TAG-PEDES train_reid.json (never modifying official files).
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

SEED_DEFAULT = 20261228
TARGET_DEV_TUNE_IDS = 300
TARGET_DEV_DECIDE_IDS = 700

EXPECTED_EXCLUDE_IDS = sorted(
    [
        258, 2203, 2353, 2435, 2945, 3264, 3341, 3373, 3378,
        3410, 3417, 3436, 3444, 3447, 3449, 3454, 3495, 3511,
    ]
)

OFFICIAL_TEST_ANNO_SHA256 = (
    "40d549b5669bcc46c98cb5a45ec5e4d79770899b90f5a4b92c8bf310d7b93b3b"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_source_and_group_key(file_path: str):
    """Parse source name and person-group key from TAG-PEDES file_path.

    Rules:
    - uavhuman: same P### (ignoring S##)
    - AG-ReID.v2: same P#T# (ignoring altitude A#)
    - PRAI-1581: same first 8 digits in filename
    - Market: same first 4 digits in filename
    - G2APS: no person ID in filename -> None (relies on duplicate/near-dup only)
    """
    fp = file_path.replace("\\", "/")
    src = fp.split("/")[0]
    base = fp.split("/")[-1]
    if src == "uavhuman":
        m = re.match(r"^(P\d+)S\d+", base)
        if not m:
            raise ValueError(f"Failed to parse uavhuman key from {fp}")
        return src, f"uavhuman:{m.group(1)}"
    if src == "AG-ReID.v2":
        m = re.search(r"(P\d+T\d+)A\d+", base)
        if not m:
            raise ValueError(f"Failed to parse AG-ReID.v2 key from {fp}")
        return src, f"AG-ReID.v2:{m.group(1)}"
    if src == "PRAI-1581":
        m = re.match(r"^(\d{8})_", base)
        if not m:
            raise ValueError(f"Failed to parse PRAI-1581 key from {fp}")
        return src, f"PRAI-1581:{m.group(1)}"
    if src == "Market":
        m = re.match(r"^(\d{4})_c", base)
        if not m:
            raise ValueError(f"Failed to parse Market key from {fp}")
        return src, f"Market:{m.group(1)}"
    if src == "G2APS":
        return src, None
    raise ValueError(f"Unknown source in file_path: {fp}")


def verify_exclude_csv(dedup_run_dir: Path):
    csv_path = dedup_run_dir / "exclude" / "train_TAG__test_TAG.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing dedup exclude CSV: {csv_path}")
    ids = []
    with csv_path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ids.append(int(row["应剔除的训练ID"]))
    ids = sorted(set(ids))
    if ids != EXPECTED_EXCLUDE_IDS:
        raise RuntimeError(
            "Exclude ID mismatch with dedup output!\n"
            f"  Expected ({len(EXPECTED_EXCLUDE_IDS)}): {EXPECTED_EXCLUDE_IDS}\n"
            f"  Found    ({len(ids)}): {ids}"
        )
    return ids, str(csv_path)


def compute_image_hashes(tag_root: Path, rel_paths, workers: int = 16):
    """Compute file SHA256 and RGB pixel MD5 for each unique relative image path."""
    unique_paths = sorted(set(rel_paths))

    def _hash_one(rel):
        p = tag_root / rel
        raw = p.read_bytes()
        fsha = hashlib.sha256(raw).hexdigest()
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            pmd5 = hashlib.md5(
                f"{rgb.width}x{rgb.height}|".encode() + rgb.tobytes()
            ).hexdigest()
        return rel, fsha, pmd5

    fsha_map = {}
    pmd5_map = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rel, fsha, pmd5 in ex.map(_hash_one, unique_paths):
            fsha_map[rel] = fsha
            pmd5_map[rel] = pmd5
    return fsha_map, pmd5_map


def detect_intra_train_near_pairs(dedup_root: Path, dedup_run_dir: Path, dedup_cache_npz: Path):
    """Use the exact check_overlap v1.2 matcher on cached TAG features to find
    intra-train duplicate/adjacent-frame cross-ID pairs.
    """
    sys.path.insert(0, str(dedup_root / "overlap-check-1.2"))
    import check_overlap as co

    cfg = json.loads((dedup_run_dir / "config_used.json").read_text(encoding="utf-8"))
    tag_cfg = [d for d in cfg["datasets"] if d["name"] == "TAG"][0]
    recs, _ = co.load_dataset(tag_cfg, cfg["max_missing_ratio"])
    paths = sorted({r.path for r in recs})
    z = np.load(dedup_cache_npz)
    if len(paths) != len(z["ok"]):
        raise RuntimeError(
            f"Cache length mismatch: paths={len(paths)} vs npz={len(z['ok'])}"
        )
    ix = {p: idx for idx, p in enumerate(paths)}
    sel = np.array([ix[r.path] for r in recs])
    feats = {k: z[k][sel] for k in z.files}
    splits = np.array([r.split for r in recs])
    good = feats["ok"] & (feats["std"] >= cfg["min_gray_std"])
    nodes = sorted({(r.split, r.pid) for r in recs})
    node_ix = {n: idx for idx, n in enumerate(nodes)}
    node_of = np.array([node_ix[(r.split, r.pid)] for r in recs])

    tr_idx = np.nonzero((splits == "train") & good)[0]
    ii, jj, _, ncc, mad = co.match(feats, tr_idx, feats, tr_idx, cfg, workers=8)
    mask = (ii < jj) & (node_of[ii] != node_of[jj])
    ii, jj, ncc, mad = ii[mask], jj[mask], ncc[mask], mad[mask]
    pix = (feats["pix"][ii] == feats["pix"][jj]).all(1)
    strict = pix | ((ncc >= cfg["strict"]["ncc"]) & (mad <= cfg["strict"]["mad"]))

    pairs = {}
    for k in range(len(ii)):
        a = int(recs[ii[k]].pid)
        b = int(recs[jj[k]].pid)
        if a > b:
            a, b = b, a
        rec = pairs.setdefault((a, b), {"near": 0, "strict": 0, "pix": 0})
        rec["near"] += 1
        rec["strict"] += int(strict[k])
        rec["pix"] += int(pix[k])
    return pairs


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True


def allocate_stratum_groups(group_sizes, target_tune, target_decide, rng):
    """Assign groups (list of (group_id, id_count)) to dev-tune, dev-decide, fit.

    Shuffles deterministically with rng, then selects closest prefix for tune
    and decide while keeping entire groups atomic.
    """
    shuffled = list(group_sizes)
    rng.shuffle(shuffled)

    def pick_closest(pool, target):
        if target <= 0 or not pool:
            return [], pool
        # Greedy scan over shuffled order: include group if it reduces |sum - target|
        # or if current sum is still below target and adding is closer than stopping.
        chosen = []
        rest = []
        cur = 0
        for item in pool:
            gid, sz = item
            if abs((cur + sz) - target) < abs(cur - target):
                chosen.append(item)
                cur += sz
            else:
                rest.append(item)
        return chosen, rest

    tune_groups, remaining = pick_closest(shuffled, target_tune)
    decide_groups, fit_groups = pick_closest(remaining, target_decide)
    return tune_groups, decide_groups, fit_groups


def compute_split_stats(entries, group_of_id):
    ids = sorted({x["id"] for x in entries})
    groups = sorted({group_of_id[pid] for pid in ids})
    src_img_cnt = Counter()
    src_id_sets = defaultdict(set)
    id_cams = defaultdict(set)
    cam_img_cnt = Counter()
    total_caps = 0
    for x in entries:
        src = x["file_path"].split("/")[0]
        pid = x["id"]
        src_img_cnt[src] += 1
        src_id_sets[src].add(pid)
        id_cams[pid].add(x["cam_id"])
        cam_img_cnt[int(x["cam_id"])] += 1
        total_caps += len(x["captions"])
    both_view_ids = sum(1 for pid in ids if len(id_cams[pid]) > 1)
    n_ids = len(ids)
    n_imgs = len(entries)
    return {
        "num_ids": n_ids,
        "num_groups": len(groups),
        "num_images": n_imgs,
        "num_captions": total_caps,
        "both_view_ids": both_view_ids,
        "both_view_id_ratio": round(both_view_ids / n_ids, 6) if n_ids else 0.0,
        "cam_image_counts": {str(k): v for k, v in sorted(cam_img_cnt.items())},
        "source_id_counts": {s: len(src_id_sets[s]) for s in sorted(src_id_sets)},
        "source_id_ratios": {
            s: round(len(src_id_sets[s]) / n_ids, 6) for s in sorted(src_id_sets)
        },
        "source_image_counts": {s: src_img_cnt[s] for s in sorted(src_img_cnt)},
        "source_image_ratios": {
            s: round(src_img_cnt[s] / n_imgs, 6) for s in sorted(src_img_cnt)
        },
    }


def check_official_train_test_source_overlap(train_anns, test_anns):
    report = {}
    for target_src in ("uavhuman", "AG-ReID.v2", "PRAI-1581", "Market"):
        tr_map = defaultdict(set)
        te_map = defaultdict(set)
        tr_all_ids = set()
        te_all_ids = set()
        for x in train_anns:
            s, k = parse_source_and_group_key(x["file_path"])
            if s == target_src:
                tr_all_ids.add(x["id"])
                if k:
                    tr_map[k].add(x["id"])
        for x in test_anns:
            s, k = parse_source_and_group_key(x["file_path"])
            if s == target_src:
                te_all_ids.add(x["id"])
                if k:
                    te_map[k].add(x["id"])
        overlap_keys = sorted(set(tr_map) & set(te_map))
        overlap_tr_ids = sorted(set().union(*(tr_map[k] for k in overlap_keys))) if overlap_keys else []
        overlap_te_ids = sorted(set().union(*(te_map[k] for k in overlap_keys))) if overlap_keys else []
        report[target_src] = {
            "total_train_keys": len(tr_map),
            "total_test_keys": len(te_map),
            "total_train_ids": len(tr_all_ids),
            "total_test_ids": len(te_all_ids),
            "overlap_keys": len(overlap_keys),
            "overlap_train_ids": len(overlap_tr_ids),
            "overlap_test_ids": len(overlap_te_ids),
            "sample_overlaps": [
                {
                    "key": k,
                    "train_ids": sorted(tr_map[k]),
                    "test_ids": sorted(te_map[k]),
                }
                for k in overlap_keys[:10]
            ],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description="Build TAG-PEDES group-stratified splits")
    parser.add_argument(
        "--tag_root",
        type=Path,
        required=True,
        help="Path to official TAG-PEDES root directory containing train_reid.json and test_reid.json",
    )
    parser.add_argument(
        "--dedup_root",
        type=Path,
        required=True,
        help="Path to overlap-check root directory",
    )
    parser.add_argument(
        "--dedup_run_dir",
        type=Path,
        required=True,
        help="Path to overlap-check run directory containing exclude/train_TAG__test_TAG.csv",
    )
    parser.add_argument(
        "--dedup_cache_npz",
        type=Path,
        required=True,
        help="Path to cached overlap-check feature npz file",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        required=True,
        help="Output directory for generated split JSON files and manifest",
    )
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify official files and exclude list
    train_path = args.tag_root / "train_reid.json"
    test_path = args.tag_root / "test_reid.json"
    train_sha = sha256_file(train_path)
    test_sha = sha256_file(test_path)
    assert test_sha == OFFICIAL_TEST_ANNO_SHA256, (
        f"Unexpected test_reid.json sha256: {test_sha}"
    )

    exclude_ids, exclude_csv_path = verify_exclude_csv(args.dedup_run_dir)
    exclude_set = set(exclude_ids)
    print(f"[OK] Verified 18 excluded train IDs match {exclude_csv_path}")

    train_anns = json.loads(train_path.read_text(encoding="utf-8"))
    test_anns = json.loads(test_path.read_text(encoding="utf-8"))

    # 2. Verify filename parsing rules and collect 10 real examples per source
    parse_examples = defaultdict(list)
    seen_example_ids = defaultdict(set)
    for x in train_anns:
        src, key = parse_source_and_group_key(x["file_path"])
        # Prefer diverse IDs first, then fill up to 10
        if len(parse_examples[src]) < 10 and x["id"] not in seen_example_ids[src]:
            parse_examples[src].append(
                {"id": x["id"], "file_path": x["file_path"], "parsed_key": key}
            )
            seen_example_ids[src].add(x["id"])
    print("\n=== Filename Parsing Validation (10 examples per source) ===")
    for src in sorted(parse_examples):
        print(f"  [{src}]")
        for ex in parse_examples[src]:
            print(f"    id={ex['id']:4d} | {ex['file_path']} -> {ex['parsed_key']}")

    # 3. Filter excluded IDs
    kept_anns = [x for x in train_anns if x["id"] not in exclude_set]
    kept_ids = sorted({x["id"] for x in kept_anns})
    assert len(kept_ids) == 4840 - 18 == 4822

    # 4. Compute exact file SHA256 & pixel MD5 for all kept images
    print("\nComputing file SHA256 & pixel MD5 for kept train images...")
    fsha_map, pmd5_map = compute_image_hashes(
        args.tag_root, [x["file_path"] for x in kept_anns]
    )

    # Exact duplicate cross-ID pairs from file sha / pixel md5
    by_fsha = defaultdict(set)
    by_pmd5 = defaultdict(set)
    for x in kept_anns:
        by_fsha[fsha_map[x["file_path"]]].add(x["id"])
        by_pmd5[pmd5_map[x["file_path"]]].add(x["id"])
    exact_dup_pairs = set()
    for buckets in (by_fsha, by_pmd5):
        for pids in buckets.values():
            if len(pids) > 1:
                ps = sorted(pids)
                for a in range(len(ps)):
                    for b in range(a + 1, len(ps)):
                        exact_dup_pairs.add((ps[a], ps[b]))

    # Intra-train near/strict pairs using check_overlap matcher & cache
    near_pairs_all = detect_intra_train_near_pairs(
        args.dedup_root, args.dedup_run_dir, args.dedup_cache_npz
    )
    near_pairs_kept = {
        k: v
        for k, v in near_pairs_all.items()
        if k[0] not in exclude_set and k[1] not in exclude_set
    }
    print(
        f"Intra-train cross-ID pairs (kept): exact_dup={len(exact_dup_pairs)}, "
        f"check_overlap_near={len(near_pairs_kept)}"
    )

    # 5. Union-Find grouping
    uf = UnionFind(kept_ids)
    key_to_ids = defaultdict(set)
    id_source = {}
    id_cams = defaultdict(set)
    for x in kept_anns:
        pid = x["id"]
        src, key = parse_source_and_group_key(x["file_path"])
        id_source[pid] = src
        id_cams[pid].add(int(x["cam_id"]))
        if key is not None:
            key_to_ids[key].add(pid)

    rule_merge_counts = Counter()
    for key, pids in sorted(key_to_ids.items()):
        if len(pids) > 1:
            ps = sorted(pids)
            src = key.split(":")[0]
            for p in ps[1:]:
                if uf.union(ps[0], p):
                    rule_merge_counts[src] += 1

    dup_merge_counts = Counter()
    for a, b in sorted(exact_dup_pairs | set(near_pairs_kept.keys())):
        if uf.union(a, b):
            dup_merge_counts[id_source[a]] += 1

    group_to_ids = defaultdict(list)
    for pid in kept_ids:
        group_to_ids[uf.find(pid)].append(pid)
    # Canonical deterministic group_id: "G{min_pid:04d}"
    id_to_group = {}
    group_meta = {}
    for root_pid, pids in sorted(group_to_ids.items()):
        gid = f"G{min(pids):04d}"
        srcs = {id_source[p] for p in pids}
        assert len(srcs) == 1, f"Group {gid} spans multiple sources: {srcs}"
        src = next(iter(srcs))
        cams = set().union(*(id_cams[p] for p in pids))
        both_views = (0 in cams) and (1 in cams)
        group_meta[gid] = {
            "group_id": gid,
            "source": src,
            "has_both_views": both_views,
            "pids": sorted(pids),
            "num_ids": len(pids),
        }
        for p in pids:
            id_to_group[p] = gid

    # 6. Stratified allocation by (source, has_both_views)
    strata = defaultdict(list)
    for gid, meta in sorted(group_meta.items()):
        stratum_key = (meta["source"], meta["has_both_views"])
        strata[stratum_key].append((gid, meta["num_ids"]))

    total_kept_ids = len(kept_ids)
    rng = random.Random(args.seed)
    group_to_split = {}
    stratum_report = {}

    for stratum_key in sorted(strata.keys()):
        g_list = strata[stratum_key]
        stratum_ids = sum(sz for _, sz in g_list)
        t_tune = stratum_ids * TARGET_DEV_TUNE_IDS / total_kept_ids
        t_decide = stratum_ids * TARGET_DEV_DECIDE_IDS / total_kept_ids
        tune_g, decide_g, fit_g = allocate_stratum_groups(
            g_list, t_tune, t_decide, rng
        )
        for gid, _ in tune_g:
            group_to_split[gid] = "dev-tune"
        for gid, _ in decide_g:
            group_to_split[gid] = "dev-decide"
        for gid, _ in fit_g:
            group_to_split[gid] = "fit"
        stratum_report[f"{stratum_key[0]}|both_view={stratum_key[1]}"] = {
            "total_groups": len(g_list),
            "total_ids": stratum_ids,
            "target_tune_ids": round(t_tune, 2),
            "actual_tune_ids": sum(sz for _, sz in tune_g),
            "target_decide_ids": round(t_decide, 2),
            "actual_decide_ids": sum(sz for _, sz in decide_g),
            "actual_fit_ids": sum(sz for _, sz in fit_g),
        }

    # Build JSON lists (preserving original fields & official format; set split tag)
    split_entries = {"fit": [], "dev-tune": [], "dev-decide": []}
    for x in kept_anns:
        sp = group_to_split[id_to_group[x["id"]]]
        item = dict(x)
        item["split"] = sp
        split_entries[sp].append(item)

    # 7. Automated leakage & integrity assertions
    split_ids = {sp: {x["id"] for x in lst} for sp, lst in split_entries.items()}
    split_groups = {
        sp: {id_to_group[x["id"]] for x in lst} for sp, lst in split_entries.items()
    }
    split_fps = {sp: {x["file_path"] for x in lst} for sp, lst in split_entries.items()}
    split_fshas = {
        sp: {fsha_map[x["file_path"]] for x in lst}
        for sp, lst in split_entries.items()
    }
    split_pmd5s = {
        sp: {pmd5_map[x["file_path"]] for x in lst}
        for sp, lst in split_entries.items()
    }

    names = ["fit", "dev-tune", "dev-decide"]
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            sa, sb = names[a_i], names[b_i]
            assert not (split_ids[sa] & split_ids[sb]), f"ID overlap {sa}/{sb}"
            assert not (split_groups[sa] & split_groups[sb]), f"Group overlap {sa}/{sb}"
            assert not (split_fps[sa] & split_fps[sb]), f"Filepath overlap {sa}/{sb}"
            assert not (split_fshas[sa] & split_fshas[sb]), f"File SHA256 overlap {sa}/{sb}"
            assert not (split_pmd5s[sa] & split_pmd5s[sb]), f"Pixel MD5 overlap {sa}/{sb}"

    assert sum(len(split_ids[s]) for s in names) == 4822
    assert sum(len(split_entries[s]) for s in names) == len(kept_anns)
    for sp in ("dev-tune", "dev-decide"):
        cams_present = {int(x["cam_id"]) for x in split_entries[sp]}
        assert cams_present == {0, 1}, f"{sp} missing views: {cams_present}"

    # 8. Write split JSON files & group map & SHA256 manifest
    file_map = {
        "fit": args.out_dir / "fit_reid.json",
        "dev-tune": args.out_dir / "dev_tune_reid.json",
        "dev-decide": args.out_dir / "dev_decide_reid.json",
    }
    split_sha256 = {}
    for sp, path in file_map.items():
        path.write_text(
            json.dumps(split_entries[sp], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        split_sha256[sp] = sha256_file(path)
        assert split_sha256[sp] != OFFICIAL_TEST_ANNO_SHA256

    groups_csv = args.out_dir / "split_groups.csv"
    with groups_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "group_id", "source", "id_has_both_views", "group_has_both_views", "split"])
        for pid in kept_ids:
            gid = id_to_group[pid]
            meta = group_meta[gid]
            w.writerow(
                [
                    pid,
                    gid,
                    meta["source"],
                    len(id_cams[pid]) > 1,
                    meta["has_both_views"],
                    group_to_split[gid],
                ]
            )
    groups_csv_sha = sha256_file(groups_csv)

    sha_manifest = args.out_dir / "splits.sha256"
    manifest_lines = [
        f"{split_sha256['fit']}  fit_reid.json",
        f"{split_sha256['dev-tune']}  dev_tune_reid.json",
        f"{split_sha256['dev-decide']}  dev_decide_reid.json",
        f"{groups_csv_sha}  split_groups.csv",
    ]
    sha_manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    # 9. Official train vs test source overlap report (report-only)
    official_overlap = check_official_train_test_source_overlap(train_anns, test_anns)

    summary = {
        "seed": args.seed,
        "source_train_file": str(train_path),
        "source_train_sha256": train_sha,
        "official_test_file": str(test_path),
        "official_test_sha256": test_sha,
        "excluded_train_ids_count": len(exclude_ids),
        "excluded_train_ids": exclude_ids,
        "excluded_verified_against": exclude_csv_path,
        "union_find": {
            "total_kept_ids": total_kept_ids,
            "total_groups": len(group_meta),
            "rule_merges": dict(rule_merge_counts),
            "intra_train_dup_near_merges": dict(dup_merge_counts),
            "g2aps_note": "G2APS filenames do not contain person IDs; grouping relies solely on duplicate/near-duplicate image detection and therefore represents a lower bound on same-person grouping.",
        },
        "filename_parsing_examples": dict(parse_examples),
        "strata_allocation": stratum_report,
        "splits": {
            sp: {
                "path": str(file_map[sp]),
                "sha256": split_sha256[sp],
                **compute_split_stats(split_entries[sp], id_to_group),
            }
            for sp in names
        },
        "split_groups_csv": {
            "path": str(groups_csv),
            "sha256": groups_csv_sha,
        },
        "integrity_checks": {
            "disjoint_ids": True,
            "disjoint_groups": True,
            "disjoint_file_paths": True,
            "disjoint_file_sha256": True,
            "disjoint_pixel_md5": True,
            "both_views_in_dev_tune": True,
            "both_views_in_dev_decide": True,
        },
        "official_train_vs_test_source_overlap": official_overlap,
    }
    summary_path = args.out_dir / "split_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== Split Summary ===")
    for sp in names:
        st = summary["splits"][sp]
        print(
            f"  {sp:10s}: IDs={st['num_ids']:4d}, groups={st['num_groups']:4d}, "
            f"imgs={st['num_images']:5d}, caps={st['num_captions']:5d}, "
            f"both_view_IDs={st['both_view_ids']:4d} ({st['both_view_id_ratio']*100:.1f}%), "
            f"sha256={st['sha256'][:16]}..."
        )
        print(f"    source_id_ratios: {st['source_id_ratios']}")
        print(f"    cam_image_counts: {st['cam_image_counts']}")
    print("\n=== Official Train vs Test Source Key Overlap (Report Only) ===")
    for src in ("uavhuman", "AG-ReID.v2", "PRAI-1581", "Market"):
        ov = official_overlap[src]
        print(
            f"  {src:10s}: overlap_keys={ov['overlap_keys']}, "
            f"train_ids={ov['overlap_train_ids']}/{ov['total_train_ids']}, "
            f"test_ids={ov['overlap_test_ids']}/{ov['total_test_ids']}"
        )
    print(f"\n[OK] Wrote splits and summary to {args.out_dir}")


if __name__ == "__main__":
    main()
