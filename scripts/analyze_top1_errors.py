#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze top-1 retrieval errors against text attribute conflicts and image attribute probabilities.

Functional summary:
  1. Validates ``--dev_tune_anno`` via ``misc/split_guard.py`` (rejects official test,
     dev-decide, and fit annotations).
  2. Loads one or more ``per_query_dev_tune.csv`` files (utf-8-sig) and an attribute
     probability table readable by ``misc/pair_margin.py::AttributeLookupTable``.
  3. Evaluates mutually exclusive attribute conflicts and image-supported discrepancy
     scores ``d_i`` and ``d_j`` for all ``top1_correct=0`` queries at ``tau=0.3`` (plus
     reference curve ``0.1, 0.2, 0.4, 0.5``).
  4. Computes same-person (false-positive rate) and random same-source/same-view
     different-person controls under identical rules and thresholds.
  5. Outputs ``error_share.json``, ``error_share.csv``, ``error_samples.csv``, and
     ``run_info.json`` with query-person-clustered 1000-resample 95% bootstrap intervals.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from misc.pair_margin import AttributeLookupTable
from misc.split_guard import DEFAULT_SPLIT_IDS_PATH, check_annotation_file, sha256_file
from misc.text_attributes import (
    SLOT_VOCAB,
    are_values_mutually_exclusive,
    parse_caption_attributes,
)
from scripts.build_attribute_probe import (
    PROBE_SLOTS,
    aggregate_image_labels,
    extract_source,
    normalize_rel_path,
)

TAU_MAIN: float = 0.3
TAU_CURVE: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)
N_BOOTSTRAP: int = 1000
DIFF_PERSON_K: int = 10
N_ERROR_SAMPLES: int = 40
PASS_THRESHOLD: float = 0.25
FAIL_THRESHOLD: float = 0.15

REQUIRED_CSV_COLUMNS: Tuple[str, ...] = (
    "query_idx",
    "query_id",
    "query_source",
    "query_cam_id",
    "query_file_path",
    "query_caption",
    "top1_img_id",
    "top1_source",
    "top1_cam_id",
    "top1_file_path",
    "top1_correct",
)


def _git_commit(repo_root: Path = ROOT) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        check=False,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _cam_label(cam_id: int) -> str:
    if int(cam_id) == 0:
        return "aerial"
    if int(cam_id) == 1:
        return "ground"
    return f"cam{int(cam_id)}"


def _tau_key(tau: float) -> str:
    return f"{float(tau):.1f}"


def parse_query_attributes(caption: str) -> Dict[str, Optional[str]]:
    """Parse query caption into the 7 probe slots (treating ``no_bag`` as missing)."""
    parsed = parse_caption_attributes(caption)
    out: Dict[str, Optional[str]] = {}
    for slot in PROBE_SLOTS:
        val = parsed.get(slot)
        if slot == "bag" and val == "no_bag":
            val = None
        out[slot] = val
    return out


def build_image_index(anno_path: Path) -> Dict[str, dict]:
    """Load dev-tune annotations into normalized-path index with aggregated 7-slot labels."""
    raw = json.loads(Path(anno_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Annotation file must be a JSON list: {anno_path}")
    index: Dict[str, dict] = {}
    for row in raw:
        fp = normalize_rel_path(row["file_path"])
        if fp in index:
            raise ValueError(f"Duplicate file_path in annotation {anno_path}: {fp}")
        labels, _ = aggregate_image_labels(row["captions"])
        index[fp] = {
            "id": int(row["id"]),
            "cam_id": int(row.get("cam_id", 1)),
            "file_path": fp,
            "source": extract_source(fp),
            "labels": labels,
        }
    return index


def load_per_query_csv(csv_path: Path) -> List[dict]:
    """Load per_query_dev_tune.csv (utf-8-sig) and validate required columns."""
    resolved = Path(csv_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"per_query CSV not found: {resolved}")
    rows: List[dict] = []
    with resolved.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty per_query CSV: {resolved}")
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"per_query CSV {resolved} missing required columns: {missing}")
        for raw in reader:
            q_fp = normalize_rel_path(raw["query_file_path"])
            t_fp = normalize_rel_path(raw["top1_file_path"])
            rows.append(
                {
                    "query_idx": int(raw["query_idx"]),
                    "query_id": int(raw["query_id"]),
                    "query_source": raw["query_source"].strip() or extract_source(q_fp),
                    "query_cam_id": int(raw["query_cam_id"]),
                    "query_file_path": q_fp,
                    "query_caption": raw["query_caption"],
                    "top1_img_id": int(raw["top1_img_id"]),
                    "top1_source": raw["top1_source"].strip() or extract_source(t_fp),
                    "top1_cam_id": int(raw["top1_cam_id"]),
                    "top1_file_path": t_fp,
                    "top1_correct": int(raw["top1_correct"]),
                }
            )
    return rows


def evaluate_pair_conflicts(
    query_attrs: Dict[str, Optional[str]],
    target_attrs: Dict[str, Optional[str]],
    p_query: Dict[str, np.ndarray],
    p_target: Dict[str, np.ndarray],
) -> List[dict]:
    """Return mutually exclusive slot conflicts with ``d_i`` and ``d_j`` for pair ``(i, j)``."""
    conflicts: List[dict] = []
    for slot in PROBE_SLOTS:
        a = query_attrs.get(slot)
        b = target_attrs.get(slot)
        if a is None or b is None:
            continue
        if not are_values_mutually_exclusive(slot, a, b):
            continue
        vocab = SLOT_VOCAB[slot]
        ia = vocab.index(a)
        ib = vocab.index(b)
        pi = p_query[slot]
        pj = p_target[slot]
        # AttributeLookupTable loads JSON probabilities as float32; round back to
        # the 6-decimal JSON precision so exact decimal boundaries (e.g. 0.7 - 0.4 == 0.3)
        # are not broken by float32 representation error.
        d_i = max(0.0, round(round(float(pi[ia]), 6) - round(float(pi[ib]), 6), 6))
        d_j = max(0.0, round(round(float(pj[ib]), 6) - round(float(pj[ia]), 6), 6))
        conflicts.append(
            {
                "slot": slot,
                "a": a,
                "b": b,
                "d_i": d_i,
                "d_j": d_j,
            }
        )
    return conflicts


def classify_conflicts_at_tau(conflicts: Sequence[dict], tau: float) -> Tuple[bool, bool, bool]:
    """Return ``(text_conflict, one_sided, two_sided)`` at threshold ``tau`` (inclusive)."""
    if not conflicts:
        return False, False, False
    tau_f = float(tau)
    one_sided = any(round(float(c["d_i"]), 6) >= tau_f for c in conflicts)
    two_sided = any(
        round(float(c["d_i"]), 6) >= tau_f and round(float(c["d_j"]), 6) >= tau_f
        for c in conflicts
    )
    return True, one_sided, two_sided


def _bootstrap_ratio_ci(
    person_ids: Sequence[int],
    flags: Sequence[float],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
    query_level_weights: Optional[Sequence[float]] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Person-clustered bootstrap 95% CI for ratio ``sum(flags) / sum(weights)``."""
    n = len(flags)
    if n == 0:
        return None, None
    weights = [1.0] * n if query_level_weights is None else list(query_level_weights)
    p_num: Dict[int, float] = defaultdict(float)
    p_den: Dict[int, float] = defaultdict(float)
    for pid, f_val, w_val in zip(person_ids, flags, weights):
        p_num[int(pid)] += float(f_val)
        p_den[int(pid)] += float(w_val)
    sorted_pids = sorted(p_num.keys())
    n_p = len(sorted_pids)
    num_arr = np.array([p_num[p] for p in sorted_pids], dtype=np.float64)
    den_arr = np.array([p_den[p] for p in sorted_pids], dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    draw = rng.integers(0, n_p, size=(int(n_bootstrap), n_p))
    tot_num = num_arr[draw].sum(axis=1)
    tot_den = den_arr[draw].sum(axis=1)
    valid = tot_den > 0.0
    if not np.any(valid):
        return None, None
    ratios = tot_num[valid] / tot_den[valid]
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def _summarize_error_subset(
    records: Sequence[dict],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> dict:
    n_err = len(records)
    if n_err == 0:
        return {
            "n_errors": 0,
            "text_conflict": None,
            "text_conflict_ci95": [None, None],
            "one_sided": None,
            "one_sided_ci95": [None, None],
            "two_sided": None,
            "two_sided_ci95": [None, None],
            "tau_curve": {
                _tau_key(t): {"one_sided": None, "two_sided": None} for t in TAU_CURVE
            },
        }

    pids = [int(r["query_id"]) for r in records]
    tc_flags = [1.0 if r["text_conflict"] else 0.0 for r in records]
    tc_rate = float(np.mean(tc_flags))
    tc_lo, tc_hi = _bootstrap_ratio_ci(pids, tc_flags, n_bootstrap=n_bootstrap, seed=seed)

    curve: Dict[str, dict] = {}
    main_os = main_ts = None
    main_os_ci = [None, None]
    main_ts_ci = [None, None]
    for idx_t, tau in enumerate(TAU_CURVE):
        tk = _tau_key(tau)
        os_flags = [1.0 if r["one_sided"][tk] else 0.0 for r in records]
        ts_flags = [1.0 if r["two_sided"][tk] else 0.0 for r in records]
        os_rate = float(np.mean(os_flags))
        ts_rate = float(np.mean(ts_flags))
        os_lo, os_hi = _bootstrap_ratio_ci(
            pids, os_flags, n_bootstrap=n_bootstrap, seed=seed + 101 + idx_t * 17
        )
        ts_lo, ts_hi = _bootstrap_ratio_ci(
            pids, ts_flags, n_bootstrap=n_bootstrap, seed=seed + 307 + idx_t * 17
        )
        curve[tk] = {
            "one_sided": round(os_rate, 6),
            "one_sided_ci95": [round(os_lo, 6), round(os_hi, 6)],
            "two_sided": round(ts_rate, 6),
            "two_sided_ci95": [round(ts_lo, 6), round(ts_hi, 6)],
        }
        if abs(tau - TAU_MAIN) < 1e-9:
            main_os = round(os_rate, 6)
            main_ts = round(ts_rate, 6)
            main_os_ci = [round(os_lo, 6), round(os_hi, 6)]
            main_ts_ci = [round(ts_lo, 6), round(ts_hi, 6)]

    return {
        "n_errors": n_err,
        "text_conflict": round(tc_rate, 6),
        "text_conflict_ci95": [round(tc_lo, 6), round(tc_hi, 6)],
        "one_sided": main_os,
        "one_sided_ci95": main_os_ci,
        "two_sided": main_ts,
        "two_sided_ci95": main_ts_ci,
        "tau_curve": curve,
    }


def compute_controls_for_queries(
    queries: Sequence[dict],
    image_index: Dict[str, dict],
    attr_table: AttributeLookupTable,
    *,
    seed: int = 0,
    diff_k: int = DIFF_PERSON_K,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict:
    """Compute same-person (FPR) and random same-source/same-view different-person controls.

    Same-person control averages over all other images of the same person within each query first,
    then averages across all queries that have at least one other same-person image.
    Different-person control samples up to ``diff_k`` random same-source, same-view images of
    different persons per query (fixed seed), averages within query, then across queries.
    """
    by_person: Dict[int, List[str]] = defaultdict(list)
    by_src_cam: Dict[Tuple[str, int], List[Tuple[int, str]]] = defaultdict(list)
    for fp in sorted(image_index.keys()):
        info = image_index[fp]
        by_person[info["id"]].append(fp)
        by_src_cam[(info["source"], info["cam_id"])].append((info["id"], fp))

    # Cache parsed query captions
    q_attrs_cache: Dict[str, Dict[str, Optional[str]]] = {}

    def _get_q_attrs(cap: str) -> Dict[str, Optional[str]]:
        if cap not in q_attrs_cache:
            q_attrs_cache[cap] = parse_query_attributes(cap)
        return q_attrs_cache[cap]

    same_per_q_pids: List[int] = []
    same_per_q_tc: List[float] = []
    same_per_q_os: Dict[str, List[float]] = {_tau_key(t): [] for t in TAU_CURVE}
    same_per_q_ts: Dict[str, List[float]] = {_tau_key(t): [] for t in TAU_CURVE}

    diff_per_q_pids: List[int] = []
    diff_per_q_tc: List[float] = []
    diff_per_q_os: Dict[str, List[float]] = {_tau_key(t): [] for t in TAU_CURVE}
    diff_per_q_ts: Dict[str, List[float]] = {_tau_key(t): [] for t in TAU_CURVE}

    rng = random.Random(int(seed))

    for q in queries:
        q_id = int(q["query_id"])
        q_fp = q["query_file_path"]
        q_src = q["query_source"]
        q_cam = int(q["query_cam_id"])
        q_attrs = _get_q_attrs(q["query_caption"])
        p_i = attr_table.image_prob_by_path[q_fp]

        # 1. Same-person control: other images of the same person
        other_same = [fp for fp in by_person.get(q_id, ()) if fp != q_fp]
        if other_same:
            tc_vals = []
            os_vals = {_tau_key(t): [] for t in TAU_CURVE}
            ts_vals = {_tau_key(t): [] for t in TAU_CURVE}
            for fp_j in other_same:
                conflicts = evaluate_pair_conflicts(
                    q_attrs, image_index[fp_j]["labels"], p_i, attr_table.image_prob_by_path[fp_j]
                )
                tc_vals.append(1.0 if conflicts else 0.0)
                for tau in TAU_CURVE:
                    tk = _tau_key(tau)
                    _, o_f, t_f = classify_conflicts_at_tau(conflicts, tau)
                    os_vals[tk].append(1.0 if o_f else 0.0)
                    ts_vals[tk].append(1.0 if t_f else 0.0)
            same_per_q_pids.append(q_id)
            same_per_q_tc.append(float(np.mean(tc_vals)))
            for tau in TAU_CURVE:
                tk = _tau_key(tau)
                same_per_q_os[tk].append(float(np.mean(os_vals[tk])))
                same_per_q_ts[tk].append(float(np.mean(ts_vals[tk])))

        # 2. Different-person control: up to diff_k random same-source, same-view images of id != q_id
        cands = [fp for pid_j, fp in by_src_cam.get((q_src, q_cam), ()) if pid_j != q_id]
        if cands:
            k_pick = min(int(diff_k), len(cands))
            chosen = rng.sample(cands, k_pick)
            tc_vals = []
            os_vals = {_tau_key(t): [] for t in TAU_CURVE}
            ts_vals = {_tau_key(t): [] for t in TAU_CURVE}
            for fp_j in chosen:
                conflicts = evaluate_pair_conflicts(
                    q_attrs, image_index[fp_j]["labels"], p_i, attr_table.image_prob_by_path[fp_j]
                )
                tc_vals.append(1.0 if conflicts else 0.0)
                for tau in TAU_CURVE:
                    tk = _tau_key(tau)
                    _, o_f, t_f = classify_conflicts_at_tau(conflicts, tau)
                    os_vals[tk].append(1.0 if o_f else 0.0)
                    ts_vals[tk].append(1.0 if t_f else 0.0)
            diff_per_q_pids.append(q_id)
            diff_per_q_tc.append(float(np.mean(tc_vals)))
            for tau in TAU_CURVE:
                tk = _tau_key(tau)
                diff_per_q_os[tk].append(float(np.mean(os_vals[tk])))
                diff_per_q_ts[tk].append(float(np.mean(ts_vals[tk])))

    def _pack_ctrl(
        pids: List[int],
        tc_list: List[float],
        os_map: Dict[str, List[float]],
        ts_map: Dict[str, List[float]],
        seed_offset: int,
    ) -> dict:
        if not pids:
            return {
                "n_queries": 0,
                "text_conflict": None,
                "one_sided": None,
                "two_sided": None,
                "two_sided_ci95": [None, None],
                "tau_curve": {_tau_key(t): {"one_sided": None, "two_sided": None} for t in TAU_CURVE},
            }
        tc_m = float(np.mean(tc_list))
        curve = {}
        main_os = main_ts = None
        main_ts_ci = [None, None]
        for idx_t, tau in enumerate(TAU_CURVE):
            tk = _tau_key(tau)
            os_m = float(np.mean(os_map[tk]))
            ts_m = float(np.mean(ts_map[tk]))
            ts_lo, ts_hi = _bootstrap_ratio_ci(
                pids, ts_map[tk], n_bootstrap=n_bootstrap, seed=seed + seed_offset + idx_t * 19
            )
            curve[tk] = {
                "one_sided": round(os_m, 6),
                "two_sided": round(ts_m, 6),
                "two_sided_ci95": [round(ts_lo, 6), round(ts_hi, 6)],
            }
            if abs(tau - TAU_MAIN) < 1e-9:
                main_os = round(os_m, 6)
                main_ts = round(ts_m, 6)
                main_ts_ci = [round(ts_lo, 6), round(ts_hi, 6)]
        return {
            "n_queries": len(pids),
            "text_conflict": round(tc_m, 6),
            "one_sided": main_os,
            "two_sided": main_ts,
            "two_sided_ci95": main_ts_ci,
            "tau_curve": curve,
            "_raw_pids": pids,
            "_raw_two_sided_main": ts_map[_tau_key(TAU_MAIN)],
        }

    return {
        "same_person_fpr": _pack_ctrl(
            same_per_q_pids, same_per_q_tc, same_per_q_os, same_per_q_ts, seed_offset=5003
        ),
        "diff_person_same_source_view": _pack_ctrl(
            diff_per_q_pids, diff_per_q_tc, diff_per_q_os, diff_per_q_ts, seed_offset=6007
        ),
    }


def analyze_single_seed(
    csv_path: Path,
    rows: Sequence[dict],
    image_index: Dict[str, dict],
    attr_table: AttributeLookupTable,
    *,
    seed: int = 0,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict:
    """Analyze one per_query_dev_tune.csv seed completely."""
    error_records: List[dict] = []
    for row in rows:
        q_fp = row["query_file_path"]
        t_fp = row["top1_file_path"]
        if q_fp not in image_index or q_fp not in attr_table.image_prob_by_path:
            raise KeyError(f"query_file_path not found in dev-tune / attr_table: {q_fp}")
        if t_fp not in image_index or t_fp not in attr_table.image_prob_by_path:
            raise KeyError(f"top1_file_path not found in dev-tune / attr_table: {t_fp}")

        if int(row["top1_correct"]) != 0:
            continue

        q_attrs = parse_query_attributes(row["query_caption"])
        t_attrs = image_index[t_fp]["labels"]
        conflicts = evaluate_pair_conflicts(
            q_attrs,
            t_attrs,
            attr_table.image_prob_by_path[q_fp],
            attr_table.image_prob_by_path[t_fp],
        )

        os_by_tau: Dict[str, bool] = {}
        ts_by_tau: Dict[str, bool] = {}
        for tau in TAU_CURVE:
            tk = _tau_key(tau)
            _, o_f, t_f = classify_conflicts_at_tau(conflicts, tau)
            os_by_tau[tk] = o_f
            ts_by_tau[tk] = t_f

        slot_flags: Dict[str, dict] = {}
        conflict_by_slot = {c["slot"]: c for c in conflicts}
        for slot in PROBE_SLOTS:
            c = conflict_by_slot.get(slot)
            if c is None:
                slot_flags[slot] = {
                    "text_conflict": False,
                    "one_sided": {_tau_key(t): False for t in TAU_CURVE},
                    "two_sided": {_tau_key(t): False for t in TAU_CURVE},
                }
            else:
                slot_flags[slot] = {
                    "text_conflict": True,
                    "one_sided": {_tau_key(t): round(c["d_i"], 6) >= float(t) for t in TAU_CURVE},
                    "two_sided": {
                        _tau_key(t): (
                            round(c["d_i"], 6) >= float(t) and round(c["d_j"], 6) >= float(t)
                        )
                        for t in TAU_CURVE
                    },
                }

        view_pair = f"{_cam_label(row['query_cam_id'])}->{_cam_label(row['top1_cam_id'])}"
        error_records.append(
            {
                "query_idx": row["query_idx"],
                "query_id": row["query_id"],
                "query_source": row["query_source"],
                "query_cam_id": row["query_cam_id"],
                "query_file_path": q_fp,
                "top1_img_id": row["top1_img_id"],
                "top1_source": row["top1_source"],
                "top1_cam_id": row["top1_cam_id"],
                "top1_file_path": t_fp,
                "same_source": row["query_source"] == row["top1_source"],
                "view_pair": view_pair,
                "conflicts": conflicts,
                "text_conflict": bool(conflicts),
                "one_sided": os_by_tau,
                "two_sided": ts_by_tau,
                "slot_flags": slot_flags,
            }
        )

    overall = _summarize_error_subset(error_records, n_bootstrap=n_bootstrap, seed=seed)

    # Breakdown by attribute slot (denominator = all top-1 errors in this seed)
    by_slot: Dict[str, dict] = {}
    for s_idx, slot in enumerate(PROBE_SLOTS):
        slot_view_recs = [
            {
                "query_id": r["query_id"],
                "text_conflict": r["slot_flags"][slot]["text_conflict"],
                "one_sided": r["slot_flags"][slot]["one_sided"],
                "two_sided": r["slot_flags"][slot]["two_sided"],
            }
            for r in error_records
        ]
        by_slot[slot] = _summarize_error_subset(
            slot_view_recs, n_bootstrap=n_bootstrap, seed=seed + 1009 + s_idx * 31
        )

    # Breakdown by query source + same_source / cross_source
    sources = sorted({r["query_source"] for r in error_records})
    by_source: Dict[str, dict] = {}
    for src_idx, src in enumerate(sources):
        sub = [r for r in error_records if r["query_source"] == src]
        by_source[src] = _summarize_error_subset(
            sub, n_bootstrap=n_bootstrap, seed=seed + 2017 + src_idx * 37
        )
    by_source_match = {
        "same_source": _summarize_error_subset(
            [r for r in error_records if r["same_source"]],
            n_bootstrap=n_bootstrap,
            seed=seed + 2503,
        ),
        "cross_source": _summarize_error_subset(
            [r for r in error_records if not r["same_source"]],
            n_bootstrap=n_bootstrap,
            seed=seed + 2531,
        ),
    }

    # Breakdown by query view -> wrong-image view pair
    view_pairs = sorted({r["view_pair"] for r in error_records})
    by_view_pair: Dict[str, dict] = {}
    for vp_idx, vp in enumerate(view_pairs):
        sub = [r for r in error_records if r["view_pair"] == vp]
        by_view_pair[vp] = _summarize_error_subset(
            sub, n_bootstrap=n_bootstrap, seed=seed + 3019 + vp_idx * 41
        )

    controls_all = compute_controls_for_queries(
        rows, image_index, attr_table, seed=seed, diff_k=DIFF_PERSON_K, n_bootstrap=n_bootstrap
    )
    err_query_rows = [r for r in rows if int(r["top1_correct"]) == 0]
    controls_err = compute_controls_for_queries(
        err_query_rows,
        image_index,
        attr_table,
        seed=seed,
        diff_k=DIFF_PERSON_K,
        n_bootstrap=n_bootstrap,
    )

    return {
        "csv_name": Path(csv_path).name,
        "csv_parent": Path(csv_path).parent.name,
        "n_queries_total": len(rows),
        "n_top1_errors": len(error_records),
        "top1_error_rate": round(len(error_records) / len(rows), 6) if rows else None,
        "overall": overall,
        "by_slot": by_slot,
        "by_source": by_source,
        "by_source_match": by_source_match,
        "by_view_pair": by_view_pair,
        "controls": controls_all,
        "controls_on_top1_errors": controls_err,
        "_error_records": error_records,
    }


def _strip_private_keys(obj):
    if isinstance(obj, dict):
        return {k: _strip_private_keys(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private_keys(v) for v in obj]
    return obj


def _multi_seed_bootstrap_ci(
    per_seed_records: Sequence[Sequence[dict]],
    extractor,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> Tuple[Optional[float], Optional[float]]:
    """Cluster bootstrap over union of query_ids across all seeds (mean of per-seed ratios)."""
    all_pids = sorted(
        {int(r["query_id"]) for recs in per_seed_records for r in recs}
    )
    if not all_pids:
        return None, None
    pid_to_idx = {pid: i for i, pid in enumerate(all_pids)}
    n_p = len(all_pids)
    n_seeds = len(per_seed_records)

    num_mat = np.zeros((n_seeds, n_p), dtype=np.float64)
    den_mat = np.zeros((n_seeds, n_p), dtype=np.float64)
    for si, recs in enumerate(per_seed_records):
        for r in recs:
            pi = pid_to_idx[int(r["query_id"])]
            num_mat[si, pi] += float(extractor(r))
            den_mat[si, pi] += 1.0

    rng = np.random.default_rng(int(seed))
    draw = rng.integers(0, n_p, size=(int(n_bootstrap), n_p))
    boot_means = []
    for b in range(int(n_bootstrap)):
        chosen = draw[b]
        seed_vals = []
        for si in range(n_seeds):
            d = float(den_mat[si, chosen].sum())
            if d > 0.0:
                seed_vals.append(float(num_mat[si, chosen].sum()) / d)
        if seed_vals:
            boot_means.append(float(np.mean(seed_vals)))
    if not boot_means:
        return None, None
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def _aggregate_multi_seed_subset(
    per_seed_records: Sequence[Sequence[dict]],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> dict:
    per_seed_n = [len(recs) for recs in per_seed_records]
    if not any(per_seed_n):
        return {
            "n_errors_mean": 0.0,
            "text_conflict": None,
            "text_conflict_ci95": [None, None],
            "one_sided": None,
            "one_sided_ci95": [None, None],
            "two_sided": None,
            "two_sided_ci95": [None, None],
            "tau_curve": {
                _tau_key(t): {"one_sided": None, "two_sided": None} for t in TAU_CURVE
            },
        }

    def _mean_over_seeds(ext) -> float:
        vals = [
            float(np.mean([float(ext(r)) for r in recs]))
            for recs in per_seed_records
            if recs
        ]
        return float(np.mean(vals))

    tc_m = _mean_over_seeds(lambda r: 1.0 if r["text_conflict"] else 0.0)
    tc_lo, tc_hi = _multi_seed_bootstrap_ci(
        per_seed_records,
        lambda r: 1.0 if r["text_conflict"] else 0.0,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    curve = {}
    main_os = main_ts = None
    main_os_ci = [None, None]
    main_ts_ci = [None, None]
    for idx_t, tau in enumerate(TAU_CURVE):
        tk = _tau_key(tau)
        os_m = _mean_over_seeds(lambda r, k=tk: 1.0 if r["one_sided"][k] else 0.0)
        ts_m = _mean_over_seeds(lambda r, k=tk: 1.0 if r["two_sided"][k] else 0.0)
        os_lo, os_hi = _multi_seed_bootstrap_ci(
            per_seed_records,
            lambda r, k=tk: 1.0 if r["one_sided"][k] else 0.0,
            n_bootstrap=n_bootstrap,
            seed=seed + 101 + idx_t * 17,
        )
        ts_lo, ts_hi = _multi_seed_bootstrap_ci(
            per_seed_records,
            lambda r, k=tk: 1.0 if r["two_sided"][k] else 0.0,
            n_bootstrap=n_bootstrap,
            seed=seed + 307 + idx_t * 17,
        )
        curve[tk] = {
            "one_sided": round(os_m, 6),
            "one_sided_ci95": [round(os_lo, 6), round(os_hi, 6)],
            "two_sided": round(ts_m, 6),
            "two_sided_ci95": [round(ts_lo, 6), round(ts_hi, 6)],
        }
        if abs(tau - TAU_MAIN) < 1e-9:
            main_os = round(os_m, 6)
            main_ts = round(ts_m, 6)
            main_os_ci = [round(os_lo, 6), round(os_hi, 6)]
            main_ts_ci = [round(ts_lo, 6), round(ts_hi, 6)]

    return {
        "n_errors_mean": round(float(np.mean(per_seed_n)), 4),
        "text_conflict": round(tc_m, 6),
        "text_conflict_ci95": [round(tc_lo, 6), round(tc_hi, 6)],
        "one_sided": main_os,
        "one_sided_ci95": main_os_ci,
        "two_sided": main_ts,
        "two_sided_ci95": main_ts_ci,
        "tau_curve": curve,
    }


def determine_error_share_verdict(two_sided_mean: Optional[float]) -> str:
    """Apply fixed verdict rule on multi-seed average two_sided share at tau=0.3."""
    if two_sided_mean is None:
        return "fail"
    v = round(float(two_sided_mean), 9)
    if v >= PASS_THRESHOLD:
        return "pass"
    if v < FAIL_THRESHOLD:
        return "fail"
    return "borderline"


def _average_control_block(seed_results: Sequence[dict], key: str) -> dict:
    out = {}
    for ctrl_name in ("same_person_fpr", "diff_person_same_source_view"):
        blocks = [sr[key][ctrl_name] for sr in seed_results if sr[key][ctrl_name]["n_queries"] > 0]
        if not blocks:
            out[ctrl_name] = {
                "n_queries_mean": 0.0,
                "text_conflict": None,
                "one_sided": None,
                "two_sided": None,
                "two_sided_ci95": [None, None],
                "tau_curve": {_tau_key(t): {"one_sided": None, "two_sided": None} for t in TAU_CURVE},
            }
            continue
        curve = {}
        for tau in TAU_CURVE:
            tk = _tau_key(tau)
            curve[tk] = {
                "one_sided": round(float(np.mean([b["tau_curve"][tk]["one_sided"] for b in blocks])), 6),
                "two_sided": round(float(np.mean([b["tau_curve"][tk]["two_sided"] for b in blocks])), 6),
            }
        # Note: for controls over all queries, all seeds share identical queries; average CI bounds directly
        out[ctrl_name] = {
            "n_queries_mean": round(float(np.mean([b["n_queries"] for b in blocks])), 4),
            "text_conflict": round(float(np.mean([b["text_conflict"] for b in blocks])), 6),
            "one_sided": round(float(np.mean([b["one_sided"] for b in blocks])), 6),
            "two_sided": round(float(np.mean([b["two_sided"] for b in blocks])), 6),
            "two_sided_ci95": [
                round(float(np.mean([b["two_sided_ci95"][0] for b in blocks])), 6),
                round(float(np.mean([b["two_sided_ci95"][1] for b in blocks])), 6),
            ],
            "tau_curve": curve,
        }
    return out


def write_error_samples_csv(
    path: Path,
    seed_results: Sequence[dict],
    *,
    n_samples: int = N_ERROR_SAMPLES,
    seed: int = 0,
) -> int:
    """Sample up to ``n_samples`` two_sided (tau=0.3) errors deterministically for visual review."""
    tk_main = _tau_key(TAU_MAIN)
    pooled: Dict[Tuple[int, str, str], dict] = {}
    for sr in seed_results:
        seed_label = f"{sr['csv_parent']}/{sr['csv_name']}"
        for rec in sr["_error_records"]:
            if not rec["two_sided"][tk_main]:
                continue
            key = (int(rec["query_idx"]), rec["query_file_path"], rec["top1_file_path"])
            if key not in pooled:
                qualifying = [
                    c
                    for c in rec["conflicts"]
                    if round(float(c["d_i"]), 6) >= TAU_MAIN and round(float(c["d_j"]), 6) >= TAU_MAIN
                ]
                pooled[key] = {
                    "seed_labels": [seed_label],
                    "rec": rec,
                    "qualifying": qualifying,
                }
            else:
                if seed_label not in pooled[key]["seed_labels"]:
                    pooled[key]["seed_labels"].append(seed_label)

    sorted_keys = sorted(pooled.keys())
    rng = random.Random(int(seed))
    k_pick = min(int(n_samples), len(sorted_keys))
    picked_keys = rng.sample(sorted_keys, k_pick) if k_pick > 0 else []
    picked_keys.sort()

    fieldnames = [
        "sample_idx",
        "seed_sources",
        "query_idx",
        "query_id",
        "query_source",
        "query_cam_id",
        "query_file_path",
        "top1_img_id",
        "top1_source",
        "top1_cam_id",
        "top1_file_path",
        "conflict_slots",
        "conflict_details",
        "max_d_i",
        "max_d_j",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx, key in enumerate(picked_keys, start=1):
            item = pooled[key]
            rec = item["rec"]
            qual = item["qualifying"]
            slots_str = "|".join(c["slot"] for c in qual)
            details_str = "; ".join(
                f"{c['slot']}:{c['a']} vs {c['b']} (d_i={c['d_i']:.6f}, d_j={c['d_j']:.6f})"
                for c in qual
            )
            max_di = max(c["d_i"] for c in qual)
            max_dj = max(c["d_j"] for c in qual)
            writer.writerow(
                {
                    "sample_idx": idx,
                    "seed_sources": "|".join(item["seed_labels"]),
                    "query_idx": rec["query_idx"],
                    "query_id": rec["query_id"],
                    "query_source": rec["query_source"],
                    "query_cam_id": rec["query_cam_id"],
                    "query_file_path": rec["query_file_path"],
                    "top1_img_id": rec["top1_img_id"],
                    "top1_source": rec["top1_source"],
                    "top1_cam_id": rec["top1_cam_id"],
                    "top1_file_path": rec["top1_file_path"],
                    "conflict_slots": slots_str,
                    "conflict_details": details_str,
                    "max_d_i": f"{max_di:.6f}",
                    "max_d_j": f"{max_dj:.6f}",
                }
            )
    return len(picked_keys)


def write_error_share_csv(path: Path, report: dict) -> None:
    fieldnames = [
        "scope",
        "group_type",
        "group_name",
        "n_errors",
        "text_conflict",
        "text_conflict_ci95_low",
        "text_conflict_ci95_high",
        "one_sided_0.3",
        "one_sided_0.3_ci95_low",
        "one_sided_0.3_ci95_high",
        "two_sided_0.3",
        "two_sided_0.3_ci95_low",
        "two_sided_0.3_ci95_high",
        "two_sided_0.1",
        "two_sided_0.2",
        "two_sided_0.4",
        "two_sided_0.5",
    ]

    def _fmt(v) -> str:
        return "" if v is None else f"{float(v):.6f}"

    def _emit(writer, scope: str, gtype: str, gname: str, stats: dict) -> None:
        n_err = stats.get("n_errors", stats.get("n_errors_mean", 0))
        tc_ci = stats.get("text_conflict_ci95", [None, None])
        os_ci = stats.get("one_sided_ci95", [None, None])
        ts_ci = stats.get("two_sided_ci95", [None, None])
        curve = stats.get("tau_curve", {})
        writer.writerow(
            {
                "scope": scope,
                "group_type": gtype,
                "group_name": gname,
                "n_errors": n_err,
                "text_conflict": _fmt(stats.get("text_conflict")),
                "text_conflict_ci95_low": _fmt(tc_ci[0]),
                "text_conflict_ci95_high": _fmt(tc_ci[1]),
                "one_sided_0.3": _fmt(stats.get("one_sided")),
                "one_sided_0.3_ci95_low": _fmt(os_ci[0]),
                "one_sided_0.3_ci95_high": _fmt(os_ci[1]),
                "two_sided_0.3": _fmt(stats.get("two_sided")),
                "two_sided_0.3_ci95_low": _fmt(ts_ci[0]),
                "two_sided_0.3_ci95_high": _fmt(ts_ci[1]),
                "two_sided_0.1": _fmt(curve.get("0.1", {}).get("two_sided")),
                "two_sided_0.2": _fmt(curve.get("0.2", {}).get("two_sided")),
                "two_sided_0.4": _fmt(curve.get("0.4", {}).get("two_sided")),
                "two_sided_0.5": _fmt(curve.get("0.5", {}).get("two_sided")),
            }
        )

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        # Multi-seed summary first
        ms = report["multi_seed_mean"]
        _emit(writer, "multi_seed_mean", "overall", "all", ms["overall"])
        for slot in PROBE_SLOTS:
            _emit(writer, "multi_seed_mean", "slot", slot, ms["by_slot"][slot])
        for src in sorted(ms["by_source"].keys()):
            _emit(writer, "multi_seed_mean", "source", src, ms["by_source"][src])
        for sm in sorted(ms["by_source_match"].keys()):
            _emit(writer, "multi_seed_mean", "source_match", sm, ms["by_source_match"][sm])
        for vp in sorted(ms["by_view_pair"].keys()):
            _emit(writer, "multi_seed_mean", "view_pair", vp, ms["by_view_pair"][vp])

        # Controls summary
        for ctrl_name in ("same_person_fpr", "diff_person_same_source_view"):
            c = ms["controls"][ctrl_name]
            _emit(
                writer,
                "multi_seed_mean",
                "control_all_queries",
                ctrl_name,
                {
                    "n_errors": c.get("n_queries_mean", 0),
                    "text_conflict": c.get("text_conflict"),
                    "text_conflict_ci95": [None, None],
                    "one_sided": c.get("one_sided"),
                    "one_sided_ci95": [None, None],
                    "two_sided": c.get("two_sided"),
                    "two_sided_ci95": c.get("two_sided_ci95", [None, None]),
                    "tau_curve": c.get("tau_curve", {}),
                },
            )

        # Per-seed rows
        for idx, sr in enumerate(report["per_seed"]):
            scope = f"seed_{idx}:{sr['csv_parent']}/{sr['csv_name']}"
            _emit(writer, scope, "overall", "all", sr["overall"])
            for slot in PROBE_SLOTS:
                _emit(writer, scope, "slot", slot, sr["by_slot"][slot])
            for src in sorted(sr["by_source"].keys()):
                _emit(writer, scope, "source", src, sr["by_source"][src])
            for vp in sorted(sr["by_view_pair"].keys()):
                _emit(writer, scope, "view_pair", vp, sr["by_view_pair"][vp])


def run_error_analysis(
    *,
    per_query_csvs: Sequence[Path],
    dev_tune_anno: Path,
    attr_table_path: Path,
    out_dir: Path,
    seed: int = 0,
    split_ids_path: Optional[Path] = None,
    command: Optional[Sequence[str]] = None,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict:
    """Validate inputs, run top-1 error analysis across seeds, and write all output files."""
    if not per_query_csvs:
        raise ValueError("At least one --per_query_csv path is required")

    # Guard: strictly reject official test, dev-decide, and fit annotations
    dev_tune_sha, _ = check_annotation_file(
        dev_tune_anno,
        role="dev_tune",
        eval_only=False,
        allow_test_sanity=False,
        allow_dev_decide=False,
        final_full_train=False,
        split_ids_path=split_ids_path,
    )

    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is non-empty (refusing to overwrite): {out_dir}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    image_index = build_image_index(dev_tune_anno)
    attr_table = AttributeLookupTable.from_file(attr_table_path)
    attr_table.validate_coverage(list(image_index.keys()))

    seed_results: List[dict] = []
    input_sha256: Dict[str, str] = {
        "dev_tune_anno": dev_tune_sha,
        "attr_table": sha256_file(attr_table_path),
    }
    split_ids_resolved = (
        Path(split_ids_path).expanduser().resolve()
        if split_ids_path is not None
        else DEFAULT_SPLIT_IDS_PATH.resolve()
    )
    input_sha256["split_ids"] = sha256_file(split_ids_resolved)

    for idx, csv_p in enumerate(per_query_csvs):
        resolved_csv = Path(csv_p).expanduser().resolve()
        input_sha256[f"per_query_csv_{idx}"] = sha256_file(resolved_csv)
        rows = load_per_query_csv(resolved_csv)
        sr = analyze_single_seed(
            resolved_csv,
            rows,
            image_index,
            attr_table,
            seed=int(seed) + idx * 7919,
            n_bootstrap=n_bootstrap,
        )
        seed_results.append(sr)

    # Multi-seed aggregation with cross-seed query-person cluster bootstrap
    all_seed_err_lists = [sr["_error_records"] for sr in seed_results]
    ms_overall = _aggregate_multi_seed_subset(
        all_seed_err_lists, n_bootstrap=n_bootstrap, seed=int(seed)
    )

    ms_by_slot: Dict[str, dict] = {}
    for s_idx, slot in enumerate(PROBE_SLOTS):
        slot_lists = [
            [
                {
                    "query_id": r["query_id"],
                    "text_conflict": r["slot_flags"][slot]["text_conflict"],
                    "one_sided": r["slot_flags"][slot]["one_sided"],
                    "two_sided": r["slot_flags"][slot]["two_sided"],
                }
                for r in recs
            ]
            for recs in all_seed_err_lists
        ]
        ms_by_slot[slot] = _aggregate_multi_seed_subset(
            slot_lists, n_bootstrap=n_bootstrap, seed=int(seed) + 1009 + s_idx * 31
        )

    all_sources = sorted({r["query_source"] for recs in all_seed_err_lists for r in recs})
    ms_by_source: Dict[str, dict] = {}
    for src_idx, src in enumerate(all_sources):
        src_lists = [[r for r in recs if r["query_source"] == src] for recs in all_seed_err_lists]
        ms_by_source[src] = _aggregate_multi_seed_subset(
            src_lists, n_bootstrap=n_bootstrap, seed=int(seed) + 2017 + src_idx * 37
        )

    ms_by_source_match = {
        "same_source": _aggregate_multi_seed_subset(
            [[r for r in recs if r["same_source"]] for recs in all_seed_err_lists],
            n_bootstrap=n_bootstrap,
            seed=int(seed) + 2503,
        ),
        "cross_source": _aggregate_multi_seed_subset(
            [[r for r in recs if not r["same_source"]] for recs in all_seed_err_lists],
            n_bootstrap=n_bootstrap,
            seed=int(seed) + 2531,
        ),
    }

    all_vps = sorted({r["view_pair"] for recs in all_seed_err_lists for r in recs})
    ms_by_view_pair: Dict[str, dict] = {}
    for vp_idx, vp in enumerate(all_vps):
        vp_lists = [[r for r in recs if r["view_pair"] == vp] for recs in all_seed_err_lists]
        ms_by_view_pair[vp] = _aggregate_multi_seed_subset(
            vp_lists, n_bootstrap=n_bootstrap, seed=int(seed) + 3019 + vp_idx * 41
        )

    ms_controls = _average_control_block(seed_results, "controls")
    ms_controls_err = _average_control_block(seed_results, "controls_on_top1_errors")

    verdict = determine_error_share_verdict(ms_overall["two_sided"])
    samples_path = out_dir / "error_samples.csv"
    n_written_samples = write_error_samples_csv(
        samples_path, seed_results, n_samples=N_ERROR_SAMPLES, seed=int(seed)
    )

    report = {
        "seed": int(seed),
        "num_seeds": len(seed_results),
        "tau_main": TAU_MAIN,
        "tau_curve": list(TAU_CURVE),
        "n_bootstrap": int(n_bootstrap),
        "verdict": verdict,
        "verdict_metric": "multi_seed_mean.overall.two_sided (tau=0.3)",
        "verdict_value": ms_overall["two_sided"],
        "verdict_rule": {
            "pass_min": PASS_THRESHOLD,
            "fail_below": FAIL_THRESHOLD,
            "note": "same_person_fpr is reported alongside and does not modify the verdict rule",
        },
        "same_person_fpr_main": ms_controls["same_person_fpr"]["two_sided"],
        "diff_person_control_main": ms_controls["diff_person_same_source_view"]["two_sided"],
        "error_samples_written": n_written_samples,
        "multi_seed_mean": {
            "overall": ms_overall,
            "by_slot": ms_by_slot,
            "by_source": ms_by_source,
            "by_source_match": ms_by_source_match,
            "by_view_pair": ms_by_view_pair,
            "controls": ms_controls,
            "controls_on_top1_errors": ms_controls_err,
        },
        "per_seed": _strip_private_keys(seed_results),
    }

    share_json_path = out_dir / "error_share.json"
    share_csv_path = out_dir / "error_share.csv"
    share_json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_error_share_csv(share_csv_path, report)

    output_sha256 = {
        "error_share.json": sha256_file(share_json_path),
        "error_share.csv": sha256_file(share_csv_path),
        "error_samples.csv": sha256_file(samples_path),
    }

    run_info = {
        "script": "scripts/analyze_top1_errors.py",
        "command": list(command) if command is not None else [],
        "git_commit": _git_commit(),
        "seed": int(seed),
        "tau_main": TAU_MAIN,
        "tau_curve": list(TAU_CURVE),
        "n_bootstrap": int(n_bootstrap),
        "diff_person_k": DIFF_PERSON_K,
        "input_sha256": dict(sorted(input_sha256.items())),
        "software_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scipy": importlib.metadata.version("scipy"),
            "pillow": PIL.__version__,
        },
        "output_sha256": output_sha256,
    }
    run_info_path = out_dir / "run_info.json"
    run_info_path.write_text(
        json.dumps(run_info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "report": report,
        "run_info": run_info,
        "output_paths": {
            "error_share_json": str(share_json_path),
            "error_share_csv": str(share_csv_path),
            "error_samples_csv": str(samples_path),
            "run_info_json": str(run_info_path),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze dev-tune top-1 retrieval errors with text conflicts and attribute probabilities."
    )
    parser.add_argument(
        "--per_query_csv",
        type=Path,
        nargs="+",
        required=True,
        help="One or more per_query_dev_tune.csv files (utf-8-sig), one per seed.",
    )
    parser.add_argument("--dev_tune_anno", type=Path, required=True, help="Path to dev-tune annotation JSON.")
    parser.add_argument(
        "--attr_table",
        type=Path,
        required=True,
        help="Path to dev-tune attribute probability table JSON.",
    )
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory (must not be non-empty).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for controls, sampling, and bootstrap.")
    parser.add_argument(
        "--split_ids",
        type=Path,
        default=None,
        help="Optional split_ids.json path for guard checks (defaults to splits/split_ids.json).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    t0 = time.perf_counter()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cmd_list = [sys.executable, str(Path(__file__).name)] + (
        list(argv) if argv is not None else sys.argv[1:]
    )
    res = run_error_analysis(
        per_query_csvs=args.per_query_csv,
        dev_tune_anno=args.dev_tune_anno,
        attr_table_path=args.attr_table,
        out_dir=args.out_dir,
        seed=args.seed,
        split_ids_path=args.split_ids,
        command=cmd_list,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[DONE] Saved error analysis to {args.out_dir} "
        f"(verdict={res['report']['verdict']}, elapsed={elapsed:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
