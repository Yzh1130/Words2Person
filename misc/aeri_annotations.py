"""Unified AERI-PEDES annotation normalization, validation, conversion, and serialization.

Shared by ``scripts/build_aeri_splits.py`` and ``scripts/materialize_aeri_splits.py``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

AERI_DATASET_NAME = "AERI-PEDES"
AERI_PATH_PREFIX = "AERI-PEDES/"

AERI_OFFICIAL_TRAIN_SHA256_PREFIX = "97595882c8ddbbcd"
AERI_OFFICIAL_TEST_SHA256_PREFIX = "30d973925080af44"

AERI_SPLIT_FILE_SPECS = (
    ("fit", "fit", "aeri_fit_reid.json"),
    ("dev_tune", "dev-tune", "aeri_dev_tune_reid.json"),
    ("dev_decide", "dev-decide", "aeri_dev_decide_reid.json"),
    ("train_full", "train", "aeri_train_full_reid.json"),
    ("official_test", "test", "aeri_official_test_reid.json"),
)

AERI_SOURCES = ("from_AG-VPReID", "AG-ReID.v2", "G2APS-ReID")

AG_REID_V2_PTA_RE = re.compile(r"(P\d+)(T\d+)(A\d+)")
AG_REID_V2_AERIAL_RE = re.compile(r"C0(?!\d)")
G2APS_AERIAL_RE = re.compile(r"_c0(?!\d)")


def sha256_file(path: Path | str) -> str:
    """Compute lowercase hexadecimal SHA256 digest of a file."""
    resolved = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_aeri_path(raw_path: str) -> str:
    """Normalize separators to '/' and strip a leading 'AERI-PEDES/' prefix if present."""
    if not isinstance(raw_path, str):
        raise ValueError(f"Expected string image path, got {type(raw_path).__name__}")
    normalized = raw_path.replace("\\", "/")
    if normalized.startswith(AERI_PATH_PREFIX):
        normalized = normalized[len(AERI_PATH_PREFIX):]
    if not normalized:
        raise ValueError(f"Empty path after normalization from {raw_path!r}")
    parts = [part for part in normalized.split("/") if part]
    if ".." in parts:
        raise ValueError(f"Path traversal ('..') is forbidden in AERI path: {raw_path!r}")
    return normalized


def get_aeri_source(path: str) -> str:
    """Return the first path segment (source name) of a normalized AERI-PEDES path."""
    return normalize_aeri_path(path).split("/")[0]


def is_aeri_aerial_path(path: str) -> bool:
    """Check whether a normalized AERI-PEDES relative path belongs to the aerial view.

    Rules:
      - from_AG-VPReID: path contains '/air/'
      - AG-ReID.v2: filename contains 'C0'
      - G2APS-ReID: filename contains '_c0'
    """
    rel = normalize_aeri_path(path)
    src = rel.split("/")[0]
    base = rel.split("/")[-1]
    if src == "from_AG-VPReID":
        return "/air/" in f"/{rel}"
    if src == "AG-ReID.v2":
        return bool(AG_REID_V2_AERIAL_RE.search(base))
    if src == "G2APS-ReID":
        return bool(G2APS_AERIAL_RE.search(base))
    raise ValueError(f"Unknown AERI-PEDES source {src!r} in path {rel!r}")


def parse_ag_reid_v2_keys(path: str) -> tuple[str, str, str] | None:
    """Extract (P#, P#T#, A#) from an AG-ReID.v2 filename; return None for other sources."""
    rel = normalize_aeri_path(path)
    if rel.split("/")[0] != "AG-ReID.v2":
        return None
    base = rel.split("/")[-1]
    match = AG_REID_V2_PTA_RE.search(base)
    if not match:
        raise ValueError(f"Failed to parse AG-ReID.v2 P#T#A# key from {rel!r}")
    p_key, t_key, alt_key = match.groups()
    return p_key, f"{p_key}{t_key}", alt_key


def _parse_int_pid(row: dict, key: str = "pid") -> int:
    if key not in row:
        raise ValueError(f"Annotation row missing required field {key!r}")
    raw = row[key]
    if isinstance(raw, bool):
        raise ValueError(f"Invalid boolean {key!r}: {raw!r}")
    return int(raw)


def convert_train_rows_to_reid(
    train_rows: list[dict],
    *,
    split_tag: str,
    allowed_pids: set[int] | frozenset[int] | None = None,
) -> list[dict]:
    """Convert raw AERI-PEDES train_caption.json rows for fit or train_full.

    Preserves row order and keeps every row without deduplication.
    Field order: id, file_path, captions, cam_id, split, dataset, image_id, ground_file_path.
    """
    pid_filter = set(int(p) for p in allowed_pids) if allowed_pids is not None else None
    records: list[dict] = []
    for row in train_rows:
        pid = _parse_int_pid(row, "pid")
        if pid_filter is not None and pid not in pid_filter:
            continue
        caption = row["caption"]
        if not isinstance(caption, str):
            raise ValueError(f"Expected string 'caption' for pid={pid}, got {type(caption).__name__}")
        records.append(
            {
                "id": pid,
                "file_path": normalize_aeri_path(row["aerial_img"]),
                "captions": [caption],
                "cam_id": 0,
                "split": split_tag,
                "dataset": AERI_DATASET_NAME,
                "image_id": row["image_id"],
                "ground_file_path": normalize_aeri_path(row["ground_img"]),
            }
        )
    return records


def convert_dev_rows_to_reid(
    train_rows: list[dict],
    *,
    split_tag: str,
    allowed_pids: set[int] | frozenset[int],
) -> list[dict]:
    """Convert raw AERI-PEDES train_caption.json rows for dev-tune or dev-decide.

    Gallery contains aerial images only:
      - One entry per distinct (pid, aerial_file_path), ordered by first appearance.
      - Each person's distinct captions are retained once, attached to the aerial image
        where that (pid, caption) first appears.
      - Aerial images with no assigned captions keep ``captions: []`` and remain in gallery.
    Field order: id, file_path, captions, cam_id, split, dataset.
    """
    pid_filter = set(int(p) for p in allowed_pids)
    records: list[dict] = []
    entry_by_key: dict[tuple[int, str], dict] = {}
    seen_caps_by_pid: dict[int, set[str]] = defaultdict(set)

    for row in train_rows:
        pid = _parse_int_pid(row, "pid")
        if pid not in pid_filter:
            continue
        file_path = normalize_aeri_path(row["aerial_img"])
        caption = row["caption"]
        if not isinstance(caption, str):
            raise ValueError(f"Expected string 'caption' for pid={pid}, got {type(caption).__name__}")

        key = (pid, file_path)
        entry = entry_by_key.get(key)
        if entry is None:
            entry = {
                "id": pid,
                "file_path": file_path,
                "captions": [],
                "cam_id": 0,
                "split": split_tag,
                "dataset": AERI_DATASET_NAME,
            }
            entry_by_key[key] = entry
            records.append(entry)

        if caption not in seen_caps_by_pid[pid]:
            seen_caps_by_pid[pid].add(caption)
            entry["captions"].append(caption)

    return records


def convert_official_test_to_reid(test_rows: list[dict]) -> list[dict]:
    """Convert raw AERI-PEDES test_caption.json rows for official_test.

    One entry per aerial image in official order; all captions for a person are attached
    in original order (without deduplication) to that person's first aerial image.
    Field order: id, file_path, captions, cam_id, split, dataset.
    """
    records: list[dict] = []
    for row in test_rows:
        pid = _parse_int_pid(row, "pid")
        file_paths = row.get("file_paths")
        captions = row.get("captions")
        if not isinstance(file_paths, list) or not file_paths:
            raise ValueError(f"Official test entry pid={pid} missing non-empty 'file_paths'")
        if not isinstance(captions, list):
            raise ValueError(f"Official test entry pid={pid} missing list 'captions'")
        for cap in captions:
            if not isinstance(cap, str):
                raise ValueError(
                    f"Official test entry pid={pid} has non-string caption: {type(cap).__name__}"
                )
        for idx, raw_fp in enumerate(file_paths):
            records.append(
                {
                    "id": pid,
                    "file_path": normalize_aeri_path(raw_fp),
                    "captions": list(captions) if idx == 0 else [],
                    "cam_id": 0,
                    "split": "test",
                    "dataset": AERI_DATASET_NAME,
                }
            )
    return records


def build_all_aeri_split_records(
    train_rows: list[dict],
    test_rows: list[dict],
    *,
    fit_ids: set[int] | frozenset[int] | list[int],
    dev_tune_ids: set[int] | frozenset[int] | list[int],
    dev_decide_ids: set[int] | frozenset[int] | list[int],
) -> dict[str, list[dict]]:
    """Build all five standardized AERI-PEDES annotation record lists."""
    return {
        "fit": convert_train_rows_to_reid(train_rows, split_tag="fit", allowed_pids=set(fit_ids)),
        "dev_tune": convert_dev_rows_to_reid(
            train_rows, split_tag="dev-tune", allowed_pids=set(dev_tune_ids)
        ),
        "dev_decide": convert_dev_rows_to_reid(
            train_rows, split_tag="dev-decide", allowed_pids=set(dev_decide_ids)
        ),
        "train_full": convert_train_rows_to_reid(train_rows, split_tag="train", allowed_pids=None),
        "official_test": convert_official_test_to_reid(test_rows),
    }


def write_reid_json(path: Path | str, records: list[dict]) -> str:
    """Serialize annotation records identically to scripts/materialize_splits.py.

    Uses indent=2, ensure_ascii=False, UTF-8, and CRLF line endings so SHA256
    digests match identically on Windows and Linux.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    with out_path.open("w", encoding="utf-8", newline="\r\n") as handle:
        handle.write(serialized)
    return sha256_file(out_path)


def validate_raw_aeri_annotations(
    aeri_root: Path | str | None,
    train_rows: list[dict],
    test_rows: list[dict],
    *,
    train_sha256: str | None = None,
    test_sha256: str | None = None,
    verify_files: bool = True,
    verify_official_counts: bool = True,
) -> dict:
    """Read-only verification of raw AERI-PEDES train_caption.json and test_caption.json."""
    if verify_official_counts:
        if train_sha256 is None or not train_sha256.lower().startswith(AERI_OFFICIAL_TRAIN_SHA256_PREFIX):
            raise RuntimeError(
                f"train_caption.json SHA256 prefix mismatch: got {train_sha256!r}, "
                f"expected prefix {AERI_OFFICIAL_TRAIN_SHA256_PREFIX!r}"
            )
        if test_sha256 is None or not test_sha256.lower().startswith(AERI_OFFICIAL_TEST_SHA256_PREFIX):
            raise RuntimeError(
                f"test_caption.json SHA256 prefix mismatch: got {test_sha256!r}, "
                f"expected prefix {AERI_OFFICIAL_TEST_SHA256_PREFIX!r}"
            )

    train_pids: set[int] = set()
    train_pid_aerial: set[tuple[int, str]] = set()
    train_pid_ground: set[tuple[int, str]] = set()
    train_caps_global: set[str] = set()
    train_pid_sources: dict[int, set[str]] = defaultdict(set)
    train_all_paths: set[str] = set()
    aerial_mismatch_train = 0
    ground_mismatch_train = 0

    for row in train_rows:
        pid = _parse_int_pid(row, "pid")
        train_pids.add(pid)
        a_rel = normalize_aeri_path(row["aerial_img"])
        g_rel = normalize_aeri_path(row["ground_img"])
        train_pid_aerial.add((pid, a_rel))
        train_pid_ground.add((pid, g_rel))
        train_all_paths.add(a_rel)
        train_all_paths.add(g_rel)
        train_caps_global.add(row["caption"])
        train_pid_sources[pid].add(get_aeri_source(a_rel))
        train_pid_sources[pid].add(get_aeri_source(g_rel))
        if not is_aeri_aerial_path(a_rel):
            aerial_mismatch_train += 1
        if is_aeri_aerial_path(g_rel):
            ground_mismatch_train += 1

    multi_src_train = [pid for pid, srcs in train_pid_sources.items() if len(srcs) != 1]
    if multi_src_train:
        raise RuntimeError(
            f"Found {len(multi_src_train)} train pid(s) spanning multiple sources: {sorted(multi_src_train)[:5]}"
        )
    train_source_counts = Counter(next(iter(srcs)) for srcs in train_pid_sources.values())

    test_pids: set[int] = set()
    test_aerial_count = 0
    test_ground_count = 0
    test_caption_count = 0
    test_pid_sources: dict[int, set[str]] = defaultdict(set)
    test_all_paths: set[str] = set()
    aerial_mismatch_test = 0
    ground_mismatch_test = 0

    for row in test_rows:
        pid = _parse_int_pid(row, "pid")
        test_pids.add(pid)
        fps = row.get("file_paths") or []
        gfps = row.get("ground_file_paths") or []
        caps = row.get("captions") or []
        test_aerial_count += len(fps)
        test_ground_count += len(gfps)
        test_caption_count += len(caps)
        for raw_p in fps:
            rel = normalize_aeri_path(raw_p)
            test_all_paths.add(rel)
            test_pid_sources[pid].add(get_aeri_source(rel))
            if not is_aeri_aerial_path(rel):
                aerial_mismatch_test += 1
        for raw_p in gfps:
            rel = normalize_aeri_path(raw_p)
            test_all_paths.add(rel)
            test_pid_sources[pid].add(get_aeri_source(rel))
            if is_aeri_aerial_path(rel):
                ground_mismatch_test += 1

    multi_src_test = [pid for pid, srcs in test_pid_sources.items() if len(srcs) != 1]
    if multi_src_test:
        raise RuntimeError(
            f"Found {len(multi_src_test)} test pid(s) spanning multiple sources: {sorted(multi_src_test)[:5]}"
        )
    test_source_counts = Counter(next(iter(srcs)) for srcs in test_pid_sources.values())

    pid_overlap = train_pids & test_pids
    if pid_overlap:
        raise RuntimeError(
            f"Train and test pids overlap ({len(pid_overlap)} pids): {sorted(pid_overlap)[:5]}"
        )

    total_view_mismatches = (
        aerial_mismatch_train + ground_mismatch_train + aerial_mismatch_test + ground_mismatch_test
    )
    if total_view_mismatches != 0:
        raise RuntimeError(
            "AERI-PEDES view check failed: "
            f"train_aerial={aerial_mismatch_train}, train_ground={ground_mismatch_train}, "
            f"test_aerial={aerial_mismatch_test}, test_ground={ground_mismatch_test}"
        )

    missing_files = 0
    if verify_files:
        if aeri_root is None:
            raise ValueError("aeri_root is required when verify_files=True")
        root = Path(aeri_root).expanduser().resolve()
        for rel in sorted(train_all_paths | test_all_paths):
            if not (root / rel).is_file():
                missing_files += 1
        if missing_files != 0:
            raise RuntimeError(f"Missing {missing_files} AERI-PEDES image file(s) under {root}")

    if verify_official_counts:
        checks = [
            ("train_rows", len(train_rows), 76007),
            ("train_pids_count", len(train_pids), 3522),
            ("train_pids_contiguous_0_3521", train_pids == set(range(0, 3522)), True),
            ("train_dedup_aerial", len(train_pid_aerial), 38378),
            ("train_dedup_ground", len(train_pid_ground), 24890),
            ("train_dedup_captions", len(train_caps_global), 26193),
            ("train_src_from_AG-VPReID", train_source_counts.get("from_AG-VPReID", 0), 2027),
            ("train_src_AG-ReID.v2", train_source_counts.get("AG-ReID.v2", 0), 722),
            ("train_src_G2APS-ReID", train_source_counts.get("G2APS-ReID", 0), 773),
            ("test_pids_count", len(test_pids), 1000),
            ("test_pids_contiguous_3523_4522", test_pids == set(range(3523, 4523)), True),
            ("test_aerial", test_aerial_count, 5525),
            ("test_ground", test_ground_count, 4220),
            ("test_captions", test_caption_count, 6141),
            ("test_src_AG-ReID.v2", test_source_counts.get("AG-ReID.v2", 0), 597),
            ("test_src_G2APS-ReID", test_source_counts.get("G2APS-ReID", 0), 403),
        ]
        mismatches = [(name, actual, exp) for name, actual, exp in checks if actual != exp]
        if mismatches:
            detail = "; ".join(f"{name}: got {actual}, expected {exp}" for name, actual, exp in mismatches)
            raise RuntimeError(f"AERI-PEDES raw data verification failed: {detail}")

    return {
        "train_sha256": train_sha256,
        "test_sha256": test_sha256,
        "train_rows": len(train_rows),
        "train_num_pids": len(train_pids),
        "train_pid_min": min(train_pids) if train_pids else None,
        "train_pid_max": max(train_pids) if train_pids else None,
        "train_dedup_aerial": len(train_pid_aerial),
        "train_dedup_ground": len(train_pid_ground),
        "train_dedup_captions_global": len(train_caps_global),
        "train_source_counts": dict(sorted(train_source_counts.items())),
        "train_multi_source_pids": len(multi_src_train),
        "test_num_pids": len(test_pids),
        "test_pid_min": min(test_pids) if test_pids else None,
        "test_pid_max": max(test_pids) if test_pids else None,
        "test_aerial": test_aerial_count,
        "test_ground": test_ground_count,
        "test_captions": test_caption_count,
        "test_source_counts": dict(sorted(test_source_counts.items())),
        "test_multi_source_pids": len(multi_src_test),
        "train_test_pid_overlap": len(pid_overlap),
        "missing_files": missing_files,
        "view_mismatches": {
            "train_aerial": aerial_mismatch_train,
            "train_ground": ground_mismatch_train,
            "test_aerial": aerial_mismatch_test,
            "test_ground": ground_mismatch_test,
            "total": total_view_mismatches,
        },
    }
