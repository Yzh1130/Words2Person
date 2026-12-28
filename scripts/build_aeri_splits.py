#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build deterministic group-stratified fit / dev-tune / dev-decide splits
and standardized annotation files for AERI-PEDES (never modifying raw files).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import PIL

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from misc.aeri_annotations import (
    AERI_DATASET_NAME,
    AERI_SPLIT_FILE_SPECS,
    build_all_aeri_split_records,
    get_aeri_source,
    normalize_aeri_path,
    parse_ag_reid_v2_keys,
    sha256_file,
    validate_raw_aeri_annotations,
    write_reid_json,
)
from scripts.build_diag_splits import (
    UnionFind,
    allocate_stratum_groups,
    compute_image_hashes,
)

SEED_DEFAULT = 20261228
EXPECTED_AFFECTED_TEST_PIDS = 17
MAX_STRATUM_ERROR = 1

TARGET_DEV_TUNE_BY_SOURCE = {
    "AG-ReID.v2": 120,
    "G2APS-ReID": 80,
}

TARGET_DEV_DECIDE_BY_SOURCE = {
    "AG-ReID.v2": 240,
    "G2APS-ReID": 160,
}


def detect_intra_train_near_pairs_aeri(
    dedup_root: Path,
    dedup_run_dir: Path,
    dedup_cache_npz: Path,
    *,
    workers: int = 8,
) -> tuple[dict[tuple[int, int], dict[str, int]], dict]:
    """Use overlap-check v1.2 matcher on cached AERI features to find intra-train
    near-duplicate cross-ID pairs.
    """
    dedup_root = Path(dedup_root).expanduser().resolve()
    dedup_run_dir = Path(dedup_run_dir).expanduser().resolve()
    dedup_cache_npz = Path(dedup_cache_npz).expanduser().resolve()

    overlap_dir = dedup_root / "overlap-check-1.2"
    if not overlap_dir.is_dir():
        raise FileNotFoundError(f"Missing overlap-check-1.2 directory: {overlap_dir}")
    if not dedup_cache_npz.is_file():
        raise FileNotFoundError(f"Missing AERI cache npz: {dedup_cache_npz}")

    overlap_str = str(overlap_dir)
    if overlap_str not in sys.path:
        sys.path.insert(0, overlap_str)
    import check_overlap as co

    cfg = json.loads((dedup_run_dir / "config_used.json").read_text(encoding="utf-8"))
    aeri_cfgs = [d for d in cfg["datasets"] if d["name"] == "AERI"]
    if not aeri_cfgs:
        raise RuntimeError(f"Dataset 'AERI' not found in {dedup_run_dir / 'config_used.json'}")
    aeri_cfg = aeri_cfgs[0]

    recs, missing = co.load_dataset(aeri_cfg, cfg["max_missing_ratio"])
    if missing:
        raise RuntimeError(f"overlap-check load_dataset reported {missing} missing AERI images")
    paths = sorted({r.path for r in recs})
    z = np.load(dedup_cache_npz)
    if len(paths) != len(z["ok"]):
        raise RuntimeError(
            f"AERI cache length mismatch: paths={len(paths)} vs npz={len(z['ok'])}"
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
    ii, jj, _, ncc, mad = co.match(feats, tr_idx, feats, tr_idx, cfg, workers=workers)
    mask = (ii < jj) & (node_of[ii] != node_of[jj])
    ii, jj, ncc, mad = ii[mask], jj[mask], ncc[mask], mad[mask]
    pix = (feats["pix"][ii] == feats["pix"][jj]).all(1)
    strict = pix | ((ncc >= cfg["strict"]["ncc"]) & (mad <= cfg["strict"]["mad"]))

    pairs: dict[tuple[int, int], dict[str, int]] = {}
    for k in range(len(ii)):
        a = int(recs[ii[k]].pid)
        b = int(recs[jj[k]].pid)
        if a > b:
            a, b = b, a
        rec = pairs.setdefault((a, b), {"near": 0, "strict": 0, "pix": 0})
        rec["near"] += 1
        rec["strict"] += int(strict[k])
        rec["pix"] += int(pix[k])

    cache_info = {
        "cache_path": str(dedup_cache_npz),
        "total_recs": len(recs),
        "unique_paths": len(paths),
        "npz_entries": int(len(z["ok"])),
        "train_good_images": int(len(tr_idx)),
        "near_id_pairs": len(pairs),
    }
    return pairs, cache_info


def _pairs_from_buckets(buckets: dict[str, set[int]]) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for pids in buckets.values():
        if len(pids) > 1:
            ps = sorted(pids)
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    pairs.add((ps[i], ps[j]))
    return pairs


def compute_aeri_splits(
    train_rows: list[dict],
    test_rows: list[dict],
    *,
    fsha_map: dict[str, str],
    pmd5_map: dict[str, str],
    near_pairs: dict[tuple[int, int], dict[str, int]],
    seed: int = SEED_DEFAULT,
    target_dev_tune_by_source: dict[str, int] | None = None,
    target_dev_decide_by_source: dict[str, int] | None = None,
    max_stratum_error: int = MAX_STRATUM_ERROR,
    expected_affected_test_pids: int | None = EXPECTED_AFFECTED_TEST_PIDS,
) -> dict:
    """Group AERI-PEDES train identities, apply fixed-fit constraints, and perform
    deterministic source-stratified group allocation into fit / dev-tune / dev-decide.
    """
    if target_dev_tune_by_source is None:
        target_dev_tune_by_source = dict(TARGET_DEV_TUNE_BY_SOURCE)
    if target_dev_decide_by_source is None:
        target_dev_decide_by_source = dict(TARGET_DEV_DECIDE_BY_SOURCE)

    # Collect per-PID metadata from train and test rows
    pid_source: dict[int, str] = {}
    pid_aerial_paths: dict[int, set[str]] = defaultdict(set)
    pid_ground_paths: dict[int, set[str]] = defaultdict(set)
    pid_all_paths: dict[int, set[str]] = defaultdict(set)
    pid_ag_p: dict[int, set[str]] = defaultdict(set)
    pid_ag_pt: dict[int, set[str]] = defaultdict(set)
    pid_ag_alt: dict[int, set[str]] = defaultdict(set)
    pt_to_train_pids: dict[str, set[int]] = defaultdict(set)
    caption_to_train_pids: dict[str, set[int]] = defaultdict(set)

    for row in train_rows:
        pid = int(row["pid"])
        a_rel = normalize_aeri_path(row["aerial_img"])
        g_rel = normalize_aeri_path(row["ground_img"])
        src = get_aeri_source(a_rel)
        g_src = get_aeri_source(g_rel)
        if src != g_src:
            raise RuntimeError(f"Train pid={pid} mixes sources {src!r} and {g_src!r}")
        if pid in pid_source and pid_source[pid] != src:
            raise RuntimeError(f"Train pid={pid} mixes sources {pid_source[pid]!r} and {src!r}")
        pid_source[pid] = src
        pid_aerial_paths[pid].add(a_rel)
        pid_ground_paths[pid].add(g_rel)
        pid_all_paths[pid].add(a_rel)
        pid_all_paths[pid].add(g_rel)
        caption_to_train_pids[row["caption"]].add(pid)
        if src == "AG-ReID.v2":
            for rel in (a_rel, g_rel):
                parsed = parse_ag_reid_v2_keys(rel)
                assert parsed is not None
                p_key, pt_key, alt_key = parsed
                pid_ag_p[pid].add(p_key)
                pid_ag_pt[pid].add(pt_key)
                pid_ag_alt[pid].add(alt_key)
                pt_to_train_pids[pt_key].add(pid)

    train_ids = sorted(pid_source.keys())

    test_pids: set[int] = set()
    test_pid_source: dict[int, str] = {}
    test_pid_ag_alt: dict[int, set[str]] = defaultdict(set)
    pt_to_test_pids: dict[str, set[int]] = defaultdict(set)
    test_captions_set: set[str] = set()

    for row in test_rows:
        pid = int(row["pid"])
        test_pids.add(pid)
        for cap in row.get("captions") or []:
            test_captions_set.add(cap)
        for raw_p in (row.get("file_paths") or []) + (row.get("ground_file_paths") or []):
            rel = normalize_aeri_path(raw_p)
            src = get_aeri_source(rel)
            if pid in test_pid_source and test_pid_source[pid] != src:
                raise RuntimeError(
                    f"Test pid={pid} mixes sources {test_pid_source[pid]!r} and {src!r}"
                )
            test_pid_source[pid] = src
            if src == "AG-ReID.v2":
                parsed = parse_ag_reid_v2_keys(rel)
                assert parsed is not None
                _, pt_key, alt_key = parsed
                test_pid_ag_alt[pid].add(alt_key)
                pt_to_test_pids[pt_key].add(pid)

    official_test_ids = sorted(test_pids)

    # Verify hash map coverage
    missing_hashes = [
        rel for pid in train_ids for rel in pid_all_paths[pid]
        if rel not in fsha_map or rel not in pmd5_map
    ]
    if missing_hashes:
        raise RuntimeError(
            f"Missing image hash entries for {len(missing_hashes)} paths (sample: {missing_hashes[:3]})"
        )

    # 1. Build cross-ID merge pairs
    # 1a: AG-ReID.v2 same P#T#, differing altitude A#
    ag_pt_pairs: set[tuple[int, int]] = set()
    for pt_key, pids in sorted(pt_to_train_pids.items()):
        if len(pids) > 1:
            ps = sorted(pids)
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    if pid_ag_alt[ps[i]] != pid_ag_alt[ps[j]]:
                        ag_pt_pairs.add((ps[i], ps[j]))

    # 1b: Exact file SHA256 or pixel MD5 identical images across different PIDs
    by_fsha_all: dict[str, set[int]] = defaultdict(set)
    by_pmd5_all: dict[str, set[int]] = defaultdict(set)
    by_path_all: dict[str, set[int]] = defaultdict(set)
    by_pmd5_aerial: dict[str, set[int]] = defaultdict(set)
    by_fsha_aerial: dict[str, set[int]] = defaultdict(set)
    for pid in train_ids:
        for rel in pid_all_paths[pid]:
            by_path_all[rel].add(pid)
            by_fsha_all[fsha_map[rel]].add(pid)
            by_pmd5_all[pmd5_map[rel]].add(pid)
        for rel in pid_aerial_paths[pid]:
            by_fsha_aerial[fsha_map[rel]].add(pid)
            by_pmd5_aerial[pmd5_map[rel]].add(pid)

    fsha_pairs = _pairs_from_buckets(by_fsha_all)
    pmd5_pairs = _pairs_from_buckets(by_pmd5_all)
    exact_dup_pairs = fsha_pairs | pmd5_pairs

    # 1c: check_overlap v1.2 near-duplicate pairs
    near_pair_set = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for (a, b) in near_pairs.keys()
        if int(a) != int(b) and int(a) in pid_source and int(b) in pid_source
    }

    uf = UnionFind(train_ids)
    ag_pt_merges = 0
    for a, b in sorted(ag_pt_pairs):
        if uf.union(a, b):
            ag_pt_merges += 1

    exact_dup_merges = 0
    for a, b in sorted(exact_dup_pairs):
        if uf.union(a, b):
            exact_dup_merges += 1

    near_only_merges = 0
    for a, b in sorted(near_pair_set):
        if uf.union(a, b):
            near_only_merges += 1

    group_to_pids: dict[int, list[int]] = defaultdict(list)
    for pid in train_ids:
        group_to_pids[uf.find(pid)].append(pid)

    id_to_group: dict[int, str] = {}
    group_meta: dict[str, dict] = {}
    for _, pids in sorted(group_to_pids.items(), key=lambda kv: min(kv[1])):
        sorted_pids = sorted(pids)
        gid = f"G{sorted_pids[0]:04d}"
        srcs = {pid_source[p] for p in sorted_pids}
        if len(srcs) != 1:
            raise RuntimeError(f"Merged group {gid} spans multiple sources: {sorted(srcs)}")
        src = next(iter(srcs))
        reasons = set()
        if len(sorted_pids) > 1:
            pid_set = set(sorted_pids)
            if any(a in pid_set and b in pid_set for a, b in ag_pt_pairs):
                reasons.add("ag_reid_v2_same_pt_diff_alt")
            if any(a in pid_set and b in pid_set for a, b in fsha_pairs):
                reasons.add("exact_file_sha256")
            if any(a in pid_set and b in pid_set for a, b in pmd5_pairs):
                reasons.add("exact_pixel_md5")
            if any(a in pid_set and b in pid_set for a, b in near_pair_set):
                reasons.add("overlap_v1_2_near")
        group_meta[gid] = {
            "group_id": gid,
            "source": src,
            "pids": sorted_pids,
            "num_ids": len(sorted_pids),
            "merge_reasons": sorted(reasons),
        }
        for p in sorted_pids:
            id_to_group[p] = gid

    multi_id_groups = [meta for meta in group_meta.values() if meta["num_ids"] > 1]
    multi_group_reason_counts = Counter(
        "+".join(meta["merge_reasons"]) for meta in multi_id_groups
    )

    # 2. Identify groups fixed into fit
    # 2a: source == from_AG-VPReID
    fixed_ag_vpreid_groups = {
        gid for gid, meta in group_meta.items() if meta["source"] == "from_AG-VPReID"
    }

    # 2b: shares AG-ReID.v2 P#T# with official test set
    overlap_test_pt_keys = sorted(set(pt_to_train_pids.keys()) & set(pt_to_test_pids.keys()))
    affected_test_pids = sorted(
        set().union(*(pt_to_test_pids[k] for k in overlap_test_pt_keys))
        if overlap_test_pt_keys
        else set()
    )
    if (
        expected_affected_test_pids is not None
        and len(affected_test_pids) != expected_affected_test_pids
    ):
        raise RuntimeError(
            f"AG-ReID.v2 P#T# train-test overlap affected test PIDs = {len(affected_test_pids)}, "
            f"expected {expected_affected_test_pids}"
        )
    test_linked_train_pids = sorted(
        set().union(*(pt_to_train_pids[k] for k in overlap_test_pt_keys))
        if overlap_test_pt_keys
        else set()
    )
    fixed_test_linked_groups = {id_to_group[p] for p in test_linked_train_pids}
    fixed_test_linked_group_pids = sorted(
        p for gid in fixed_test_linked_groups for p in group_meta[gid]["pids"]
    )

    # 2c: fewer than 2 distinct aerial images
    lt2_aerial_pids = sorted(p for p in train_ids if len(pid_aerial_paths[p]) < 2)
    fixed_lt2_aerial_groups = {id_to_group[p] for p in lt2_aerial_pids}

    all_fixed_groups = (
        fixed_ag_vpreid_groups | fixed_test_linked_groups | fixed_lt2_aerial_groups
    )

    group_to_split: dict[str, str] = {}
    group_fix_reasons: dict[str, list[str]] = {}
    for gid in sorted(group_meta.keys()):
        r = []
        if gid in fixed_ag_vpreid_groups:
            r.append("from_AG-VPReID")
        if gid in fixed_test_linked_groups:
            r.append("test_pt_overlap")
        if gid in fixed_lt2_aerial_groups:
            r.append("lt2_aerial_images")
        group_fix_reasons[gid] = r
        if r:
            group_to_split[gid] = "fit"

    # 3. Stratified group allocation for remaining groups
    strata: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for gid in sorted(group_meta.keys()):
        if gid in all_fixed_groups:
            continue
        meta = group_meta[gid]
        strata[meta["source"]].append((gid, meta["num_ids"]))

    expected_strata = sorted(
        set(target_dev_tune_by_source.keys()) | set(target_dev_decide_by_source.keys())
    )
    unexpected_strata = set(strata.keys()) - set(expected_strata)
    if unexpected_strata:
        raise RuntimeError(f"Unexpected non-fixed source strata: {sorted(unexpected_strata)}")

    rng = random.Random(seed)
    strata_report: dict[str, dict] = {}
    for src in expected_strata:
        g_list = strata.get(src, [])
        t_tune = int(target_dev_tune_by_source.get(src, 0))
        t_decide = int(target_dev_decide_by_source.get(src, 0))
        tune_g, decide_g, fit_g = allocate_stratum_groups(g_list, t_tune, t_decide, rng)
        actual_tune = sum(sz for _, sz in tune_g)
        actual_decide = sum(sz for _, sz in decide_g)
        actual_fit = sum(sz for _, sz in fit_g)
        if abs(actual_tune - t_tune) > max_stratum_error:
            raise RuntimeError(
                f"Stratum {src} dev-tune allocation error exceeds {max_stratum_error}: "
                f"target={t_tune}, actual={actual_tune}"
            )
        if abs(actual_decide - t_decide) > max_stratum_error:
            raise RuntimeError(
                f"Stratum {src} dev-decide allocation error exceeds {max_stratum_error}: "
                f"target={t_decide}, actual={actual_decide}"
            )
        for gid, _ in tune_g:
            group_to_split[gid] = "dev-tune"
        for gid, _ in decide_g:
            group_to_split[gid] = "dev-decide"
        for gid, _ in fit_g:
            group_to_split[gid] = "fit"
        strata_report[src] = {
            "eligible_groups": len(g_list),
            "eligible_ids": sum(sz for _, sz in g_list),
            "target_tune_ids": t_tune,
            "actual_tune_ids": actual_tune,
            "target_decide_ids": t_decide,
            "actual_decide_ids": actual_decide,
            "actual_fit_ids": actual_fit,
        }

    # Build split ID lists
    split_pids = {
        "fit": sorted(p for p in train_ids if group_to_split[id_to_group[p]] == "fit"),
        "dev_tune": sorted(p for p in train_ids if group_to_split[id_to_group[p]] == "dev-tune"),
        "dev_decide": sorted(
            p for p in train_ids if group_to_split[id_to_group[p]] == "dev-decide"
        ),
    }

    # 4. Zero-overlap integrity assertions across fit / dev-tune / dev-decide
    split_sets = {k: set(v) for k, v in split_pids.items()}
    split_groups = {k: {id_to_group[p] for p in v} for k, v in split_pids.items()}
    split_paths_all = {
        k: set().union(*(pid_all_paths[p] for p in v)) if v else set()
        for k, v in split_pids.items()
    }
    split_paths_aerial = {
        k: set().union(*(pid_aerial_paths[p] for p in v)) if v else set()
        for k, v in split_pids.items()
    }
    split_fsha_all = {k: {fsha_map[rel] for rel in split_paths_all[k]} for k in split_pids}
    split_pmd5_all = {k: {pmd5_map[rel] for rel in split_paths_all[k]} for k in split_pids}
    split_fsha_aerial = {k: {fsha_map[rel] for rel in split_paths_aerial[k]} for k in split_pids}
    split_pmd5_aerial = {k: {pmd5_map[rel] for rel in split_paths_aerial[k]} for k in split_pids}

    names = ("fit", "dev_tune", "dev_decide")
    overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            sa, sb = names[i], names[j]
            pair_key = f"{sa}__vs__{sb}"
            ov = {
                "ids": len(split_sets[sa] & split_sets[sb]),
                "groups": len(split_groups[sa] & split_groups[sb]),
                "paths_all": len(split_paths_all[sa] & split_paths_all[sb]),
                "paths_aerial": len(split_paths_aerial[sa] & split_paths_aerial[sb]),
                "file_sha256_all": len(split_fsha_all[sa] & split_fsha_all[sb]),
                "file_sha256_aerial": len(split_fsha_aerial[sa] & split_fsha_aerial[sb]),
                "pixel_md5_all": len(split_pmd5_all[sa] & split_pmd5_all[sb]),
                "pixel_md5_aerial": len(split_pmd5_aerial[sa] & split_pmd5_aerial[sb]),
            }
            overlaps[pair_key] = ov
            for metric_name, val in ov.items():
                if val != 0:
                    raise RuntimeError(
                        f"Split leakage detected for {pair_key} ({metric_name}): {val}"
                    )

    if sum(len(split_sets[k]) for k in names) != len(train_ids):
        raise RuntimeError(
            f"Split total ID mismatch: got {sum(len(split_sets[k]) for k in names)}, expected {len(train_ids)}"
        )
    test_id_set = set(official_test_ids)
    for k in names:
        if split_sets[k] & test_id_set:
            raise RuntimeError(f"Split {k} overlaps with official_test_ids")

    # 5. Report-only statistics (Section 3.5)
    # 5a: One-image-multi-ID counts
    def _multi_id_bucket_stats(buckets: dict[str, set[int]]) -> dict:
        shared_keys = [k for k, pids in buckets.items() if len(pids) > 1]
        involved_pids = (
            set().union(*(buckets[k] for k in shared_keys)) if shared_keys else set()
        )
        return {
            "shared_images": len(shared_keys),
            "involved_pids": len(involved_pids),
            "involved_pids_by_source": dict(
                sorted(Counter(pid_source[p] for p in involved_pids).items())
            ),
        }

    one_image_multi_id = {
        "by_pixel_md5_all_train": _multi_id_bucket_stats(by_pmd5_all),
        "by_file_sha256_all_train": _multi_id_bucket_stats(by_fsha_all),
        "by_pixel_md5_aerial_only": _multi_id_bucket_stats(by_pmd5_aerial),
        "by_file_sha256_aerial_only": _multi_id_bucket_stats(by_fsha_aerial),
        "by_file_path_all_train": _multi_id_bucket_stats(by_path_all),
    }

    # 5b: AG-ReID.v2 same P# but different T# between fit and validation sets
    def _same_p_diff_t_stats(set_a: set[int], set_b: set[int]) -> dict:
        a_by_p: dict[str, set[int]] = defaultdict(set)
        b_by_p: dict[str, set[int]] = defaultdict(set)
        for p in set_a:
            for pk in pid_ag_p.get(p, ()):
                a_by_p[pk].add(p)
        for p in set_b:
            for pk in pid_ag_p.get(p, ()):
                b_by_p[pk].add(p)
        shared_p_keys = set()
        involved_a = set()
        involved_b = set()
        pid_pairs = 0
        for pk in sorted(set(a_by_p) & set(b_by_p)):
            for pa in a_by_p[pk]:
                for pb in b_by_p[pk]:
                    if pid_ag_pt[pa] != pid_ag_pt[pb]:
                        shared_p_keys.add(pk)
                        involved_a.add(pa)
                        involved_b.add(pb)
                        pid_pairs += 1
        return {
            "shared_p_keys": len(shared_p_keys),
            "involved_fit_pids": len(involved_a),
            "involved_val_pids": len(involved_b),
            "involved_total_pids": len(involved_a | involved_b),
            "cross_split_pid_pairs": pid_pairs,
        }

    val_all_set = split_sets["dev_tune"] | split_sets["dev_decide"]
    same_p_diff_t = {
        "fit_vs_dev_tune": _same_p_diff_t_stats(split_sets["fit"], split_sets["dev_tune"]),
        "fit_vs_dev_decide": _same_p_diff_t_stats(split_sets["fit"], split_sets["dev_decide"]),
        "fit_vs_val_union": _same_p_diff_t_stats(split_sets["fit"], val_all_set),
        "dev_tune_vs_dev_decide": _same_p_diff_t_stats(
            split_sets["dev_tune"], split_sets["dev_decide"]
        ),
    }

    # 5c: Identical captions across different persons
    shared_train_caps = {
        cap: pids for cap, pids in caption_to_train_pids.items() if len(pids) > 1
    }
    shared_cap_pids = (
        set().union(*shared_train_caps.values()) if shared_train_caps else set()
    )
    cross_split_cap_counts = Counter()
    for cap, pids in shared_train_caps.items():
        sp_set = {group_to_split[id_to_group[p]] for p in pids}
        if len(sp_set) > 1:
            cross_split_cap_counts["+".join(sorted(sp_set))] += 1
        else:
            cross_split_cap_counts[f"within_{next(iter(sp_set))}"] += 1

    train_test_shared_caps = set(caption_to_train_pids.keys()) & test_captions_set
    cross_pid_captions = {
        "train_distinct_shared_captions": len(shared_train_caps),
        "train_extra_pid_caption_occurrences": sum(
            len(pids) - 1 for pids in shared_train_caps.values()
        ),
        "train_involved_pids": len(shared_cap_pids),
        "train_involved_pids_by_source": dict(
            sorted(Counter(pid_source[p] for p in shared_cap_pids).items())
        ),
        "by_split_membership": dict(sorted(cross_split_cap_counts.items())),
        "train_vs_official_test_shared_captions": len(train_test_shared_caps),
    }

    return {
        "seed": seed,
        "splits": split_pids,
        "official_test_ids": official_test_ids,
        "id_to_group": id_to_group,
        "group_meta": group_meta,
        "group_to_split": group_to_split,
        "group_fix_reasons": group_fix_reasons,
        "pid_source": pid_source,
        "pid_ag_alt": {p: sorted(v) for p, v in pid_ag_alt.items()},
        "test_pid_source": test_pid_source,
        "test_pid_ag_alt": {p: sorted(v) for p, v in test_pid_ag_alt.items()},
        "grouping_summary": {
            "total_train_ids": len(train_ids),
            "total_groups": len(group_meta),
            "multi_id_groups_count": len(multi_id_groups),
            "multi_id_groups_total_ids": sum(m["num_ids"] for m in multi_id_groups),
            "multi_id_groups_by_reason": dict(sorted(multi_group_reason_counts.items())),
            "pair_counts": {
                "ag_reid_v2_same_pt_diff_alt_pairs": len(ag_pt_pairs),
                "exact_file_sha256_pairs": len(fsha_pairs),
                "exact_pixel_md5_pairs": len(pmd5_pairs),
                "exact_dup_union_pairs": len(exact_dup_pairs),
                "overlap_v1_2_near_pairs": len(near_pair_set),
                "overlap_v1_2_near_only_pairs": len(near_pair_set - exact_dup_pairs),
            },
            "union_merges": {
                "ag_reid_v2_same_pt_diff_alt": ag_pt_merges,
                "exact_dup_additional": exact_dup_merges,
                "overlap_v1_2_near_additional": near_only_merges,
                "total_merges": ag_pt_merges + exact_dup_merges + near_only_merges,
            },
        },
        "fixed_fit_summary": {
            "from_AG_VPReID_groups": len(fixed_ag_vpreid_groups),
            "from_AG_VPReID_ids": sum(
                group_meta[g]["num_ids"] for g in fixed_ag_vpreid_groups
            ),
            "test_pt_overlap_keys": len(overlap_test_pt_keys),
            "affected_test_pids_count": len(affected_test_pids),
            "affected_test_pids": affected_test_pids,
            "test_linked_train_pids_direct_count": len(test_linked_train_pids),
            "test_linked_train_pids_direct": test_linked_train_pids,
            "test_linked_fixed_groups": len(fixed_test_linked_groups),
            "test_linked_fixed_train_pids_total": len(fixed_test_linked_group_pids),
            "lt2_aerial_pids_count": len(lt2_aerial_pids),
            "lt2_aerial_pids_by_source": dict(
                sorted(Counter(pid_source[p] for p in lt2_aerial_pids).items())
            ),
            "lt2_aerial_fixed_groups": len(fixed_lt2_aerial_groups),
            "total_fixed_groups": len(all_fixed_groups),
            "total_fixed_ids": sum(group_meta[g]["num_ids"] for g in all_fixed_groups),
        },
        "strata_allocation": strata_report,
        "integrity_overlaps": overlaps,
        "report_only_stats": {
            "one_image_multi_id": one_image_multi_id,
            "ag_reid_v2_same_p_diff_t": same_p_diff_t,
            "cross_pid_identical_captions": cross_pid_captions,
        },
    }


def compute_split_record_stats(records: list[dict], *, group_of_id: dict[int, str] | None = None) -> dict:
    """Compute detailed per-split statistics for comparison reporting."""
    ids = sorted({int(x["id"]) for x in records})
    src_ids: dict[str, set[int]] = defaultdict(set)
    distinct_aerial_by_pid: dict[int, set[str]] = defaultdict(set)
    distinct_caps_by_pid: dict[int, set[str]] = defaultdict(set)
    alt_ids: dict[str, set[int]] = defaultdict(set)
    total_caps = 0
    empty_cap_entries = 0

    for x in records:
        pid = int(x["id"])
        fp = x["file_path"]
        src = fp.split("/")[0]
        src_ids[src].add(pid)
        distinct_aerial_by_pid[pid].add(fp)
        caps = x["captions"]
        total_caps += len(caps)
        if not caps:
            empty_cap_entries += 1
        for c in caps:
            distinct_caps_by_pid[pid].add(c)
        if src == "AG-ReID.v2":
            parsed = parse_ag_reid_v2_keys(fp)
            if parsed is not None:
                alt_ids[parsed[2]].add(pid)

    n_ids = len(ids)
    n_entries = len(records)
    n_distinct_aerial = sum(len(v) for v in distinct_aerial_by_pid.values())
    n_distinct_caps_per_pid = sum(len(v) for v in distinct_caps_by_pid.values())
    out = {
        "num_ids": n_ids,
        "num_entries": n_entries,
        "num_distinct_aerial_images": n_distinct_aerial,
        "num_captions": total_caps,
        "num_distinct_captions_per_pid": n_distinct_caps_per_pid,
        "empty_caption_entries": empty_cap_entries,
        "avg_distinct_aerial_per_id": round(n_distinct_aerial / n_ids, 4) if n_ids else 0.0,
        "avg_entries_per_id": round(n_entries / n_ids, 4) if n_ids else 0.0,
        "avg_captions_per_id": round(total_caps / n_ids, 4) if n_ids else 0.0,
        "avg_distinct_captions_per_id": (
            round(n_distinct_caps_per_pid / n_ids, 4) if n_ids else 0.0
        ),
        "source_id_counts": {s: len(src_ids[s]) for s in sorted(src_ids)},
        "ag_reid_v2_altitude_id_counts": {
            alt: len(alt_ids[alt]) for alt in sorted(alt_ids)
        },
    }
    if group_of_id is not None:
        out["num_groups"] = len({group_of_id[p] for p in ids if p in group_of_id})
    return out


def build_aeri_splits_cli(
    *,
    aeri_root: Path,
    dedup_root: Path,
    dedup_run_dir: Path,
    dedup_cache_npz: Path,
    out_dir: Path,
    split_ids_out: Path,
    seed: int = SEED_DEFAULT,
    hash_workers: int = 16,
    match_workers: int = 8,
) -> dict:
    """End-to-end builder for real AERI-PEDES dataset."""
    aeri_root = Path(aeri_root).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    split_ids_out = Path(split_ids_out).expanduser().resolve()

    train_path = aeri_root / "train_caption.json"
    test_path = aeri_root / "test_caption.json"
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing train_caption.json: {train_path}")
    if not test_path.is_file():
        raise FileNotFoundError(f"Missing test_caption.json: {test_path}")

    train_sha = sha256_file(train_path)
    test_sha = sha256_file(test_path)
    train_rows = json.loads(train_path.read_text(encoding="utf-8"))
    test_rows = json.loads(test_path.read_text(encoding="utf-8"))

    # Section 1: Read-only raw data verification
    raw_validation = validate_raw_aeri_annotations(
        aeri_root,
        train_rows,
        test_rows,
        train_sha256=train_sha,
        test_sha256=test_sha,
        verify_files=True,
        verify_official_counts=True,
    )
    print(f"[OK] Verified raw AERI-PEDES train ({train_sha[:16]}...) and test ({test_sha[:16]}...)")

    # Compute exact file SHA256 and RGB pixel MD5 for all unique train images (aerial + ground)
    all_train_rel_paths = sorted(
        {
            normalize_aeri_path(row[key])
            for row in train_rows
            for key in ("aerial_img", "ground_img")
        }
    )
    print(f"Computing file SHA256 & pixel MD5 for {len(all_train_rel_paths)} train images...")
    fsha_map, pmd5_map = compute_image_hashes(aeri_root, all_train_rel_paths, workers=hash_workers)

    # Detect intra-train near-duplicate pairs using overlap-check v1.2 & cached features
    print("Detecting intra-train near-duplicate pairs via overlap-check v1.2 cache...")
    near_pairs, cache_info = detect_intra_train_near_pairs_aeri(
        dedup_root, dedup_run_dir, dedup_cache_npz, workers=match_workers
    )
    print(
        f"[OK] Cache verified ({cache_info['unique_paths']} paths == {cache_info['npz_entries']} npz); "
        f"near cross-ID pairs={len(near_pairs)}"
    )

    # Run deterministic split computation
    plan = compute_aeri_splits(
        train_rows,
        test_rows,
        fsha_map=fsha_map,
        pmd5_map=pmd5_map,
        near_pairs=near_pairs,
        seed=seed,
        expected_affected_test_pids=EXPECTED_AFFECTED_TEST_PIDS,
    )

    # Build all 5 standardized JSON files
    records_by_key = build_all_aeri_split_records(
        train_rows,
        test_rows,
        fit_ids=plan["splits"]["fit"],
        dev_tune_ids=plan["splits"]["dev_tune"],
        dev_decide_ids=plan["splits"]["dev_decide"],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    expected_split_sha256: dict[str, str] = {}
    split_file_reports: dict[str, dict] = {}
    manifest_lines: list[str] = []

    for key, _, filename in AERI_SPLIT_FILE_SPECS:
        file_path = out_dir / filename
        digest = write_reid_json(file_path, records_by_key[key])
        expected_split_sha256[key] = digest
        manifest_lines.append(f"{digest}  {filename}")
        split_file_reports[key] = {
            "filename": filename,
            "path": str(file_path),
            "sha256": digest,
            **compute_split_record_stats(
                records_by_key[key],
                group_of_id=plan["id_to_group"] if key != "official_test" else None,
            ),
        }

    # Write splits/aeri_split_ids.json (public-safe manifest ONLY)
    split_ids_payload = {
        "dataset": AERI_DATASET_NAME,
        "seed": int(seed),
        "official_train_sha256": train_sha,
        "official_test_sha256": test_sha,
        "expected_split_sha256": {
            key: expected_split_sha256[key] for key, _, _ in AERI_SPLIT_FILE_SPECS
        },
        "splits": {
            "fit": plan["splits"]["fit"],
            "dev_tune": plan["splits"]["dev_tune"],
            "dev_decide": plan["splits"]["dev_decide"],
        },
        "official_test_ids": plan["official_test_ids"],
    }
    split_ids_out.parent.mkdir(parents=True, exist_ok=True)
    with split_ids_out.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(split_ids_payload, ensure_ascii=False, indent=2) + "\n")
    split_ids_sha = sha256_file(split_ids_out)

    # Write local audit files inside out_dir (never tracked in git)
    groups_csv = out_dir / "aeri_split_groups.csv"
    with groups_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pid", "group_id", "source", "group_size", "merge_reasons", "fix_reasons", "split"])
        for pid in sorted(plan["pid_source"].keys()):
            gid = plan["id_to_group"][pid]
            meta = plan["group_meta"][gid]
            writer.writerow(
                [
                    pid,
                    gid,
                    meta["source"],
                    meta["num_ids"],
                    ";".join(meta["merge_reasons"]),
                    ";".join(plan["group_fix_reasons"][gid]),
                    plan["group_to_split"][gid],
                ]
            )

    (out_dir / "aeri_splits.sha256").write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n"
    )

    summary = {
        "dataset": AERI_DATASET_NAME,
        "seed": int(seed),
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "platform": platform.platform(),
        },
        "parameters": {
            "seed": int(seed),
            "target_dev_tune_by_source": TARGET_DEV_TUNE_BY_SOURCE,
            "target_dev_decide_by_source": TARGET_DEV_DECIDE_BY_SOURCE,
            "max_stratum_error": MAX_STRATUM_ERROR,
            "expected_affected_test_pids": EXPECTED_AFFECTED_TEST_PIDS,
            "hash_workers": hash_workers,
            "match_workers": match_workers,
        },
        "raw_validation": raw_validation,
        "cache_info": cache_info,
        "grouping_summary": plan["grouping_summary"],
        "fixed_fit_summary": plan["fixed_fit_summary"],
        "strata_allocation": plan["strata_allocation"],
        "integrity_overlaps": plan["integrity_overlaps"],
        "report_only_stats": plan["report_only_stats"],
        "splits": split_file_reports,
        "split_ids_json": {
            "path": str(split_ids_out),
            "sha256": split_ids_sha,
        },
    }
    (out_dir / "aeri_split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print("\n=== AERI-PEDES Split Summary ===")
    for key, _, filename in AERI_SPLIT_FILE_SPECS:
        st = split_file_reports[key]
        print(
            f"  {filename:28s} | IDs={st['num_ids']:4d} | entries={st['num_entries']:5d} | "
            f"aerial={st['num_distinct_aerial_images']:5d} | caps={st['num_captions']:5d} | "
            f"sha256={st['sha256']}"
        )
    print(f"[OK] Wrote {split_ids_out} (sha256={split_ids_sha})")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic group-stratified splits for AERI-PEDES"
    )
    parser.add_argument(
        "--aeri_root",
        type=Path,
        required=True,
        help="Path to AERI-PEDES root directory containing train_caption.json and test_caption.json",
    )
    parser.add_argument(
        "--dedup_root",
        type=Path,
        required=True,
        help="Path to overlap-check root directory containing overlap-check-1.2",
    )
    parser.add_argument(
        "--dedup_run_dir",
        type=Path,
        required=True,
        help="Path to overlap-check run directory containing config_used.json",
    )
    parser.add_argument(
        "--dedup_cache_npz",
        type=Path,
        required=True,
        help="Path to cached AERI feature npz file",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        required=True,
        help="Output directory for generated AERI annotation JSONs and audit reports",
    )
    parser.add_argument(
        "--split_ids_out",
        type=Path,
        default=ROOT / "splits" / "aeri_split_ids.json",
        help="Path to write public split ID manifest (default: <repo>/splits/aeri_split_ids.json)",
    )
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument("--hash_workers", type=int, default=16)
    parser.add_argument("--match_workers", type=int, default=8)
    args = parser.parse_args(argv)

    build_aeri_splits_cli(
        aeri_root=args.aeri_root,
        dedup_root=args.dedup_root,
        dedup_run_dir=args.dedup_run_dir,
        dedup_cache_npz=args.dedup_cache_npz,
        out_dir=args.out_dir,
        split_ids_out=args.split_ids_out,
        seed=args.seed,
        hash_workers=args.hash_workers,
        match_workers=args.match_workers,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
