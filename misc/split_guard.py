"""Official TAG-PEDES test-set guard, ID-level split interception, and checkpoint-bound locked_config."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import yaml

OFFICIAL_TEST_ANNO_SHA256 = (
    "40d549b5669bcc46c98cb5a45ec5e4d79770899b90f5a4b92c8bf310d7b93b3b"
)

DEV_DECIDE_ANNO_SHA256 = (
    "a219f8f42b821519ccfa31e495eeabfcb16337938337e69d06f3fe1f28d0e619"
)

DEFAULT_SPLIT_IDS_PATH = Path(__file__).resolve().parents[1] / "splits" / "split_ids.json"


class OfficialTestSetGuardError(RuntimeError):
    """Raised when official test_reid.json is accessed without explicit sanity permission."""


class SplitIDGuardError(RuntimeError):
    """Raised when annotation person IDs violate split boundaries or split_ids.json is invalid."""


class DevDecideGuardError(SplitIDGuardError):
    """Raised when dev-decide is passed during training or evaluated without a valid locked_config."""


class LockedConfigValidationError(RuntimeError):
    """Raised when --locked_config or checkpoint metadata is missing or mismatches."""


def _is_valid_sha256(value) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip().lower()
    return len(s) == 64 and all(ch in "0123456789abcdef" for ch in s)


def sha256_file(path) -> str:
    resolved = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_git_commit(repo_root=None) -> str:
    cwd = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(cwd),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise LockedConfigValidationError(
            f"Unable to determine current git commit for locked_config verification: {detail}"
        )
    return result.stdout.strip()


def load_split_ids(split_ids_path=None) -> dict:
    """Load and validate splits/split_ids.json containing person IDs and expected SHA256s."""
    is_custom = split_ids_path is not None
    resolved = (
        Path(split_ids_path).expanduser().resolve()
        if split_ids_path is not None
        else DEFAULT_SPLIT_IDS_PATH.resolve()
    )
    if not resolved.is_file():
        raise SplitIDGuardError(f"split_ids.json does not exist: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SplitIDGuardError(f"Failed to parse split_ids.json ({resolved}): {exc}") from exc
    if not isinstance(payload, dict):
        raise SplitIDGuardError(f"split_ids.json must be a JSON object: {resolved}")

    official_train_sha = payload.get("official_train_sha256")
    if not _is_valid_sha256(official_train_sha):
        raise SplitIDGuardError(
            f"split_ids.json ({resolved}) missing valid 64-char 'official_train_sha256'"
        )

    expected_shas = payload.get("expected_split_sha256")
    if not isinstance(expected_shas, dict):
        raise SplitIDGuardError(
            f"split_ids.json ({resolved}) missing required 'expected_split_sha256' mapping"
        )
    for key in ("fit", "dev_tune", "dev_decide"):
        if not _is_valid_sha256(expected_shas.get(key)):
            raise SplitIDGuardError(
                f"split_ids.json ({resolved}) missing valid 64-char expected_split_sha256['{key}']"
            )

    splits = payload.get("splits")
    if not isinstance(splits, dict):
        raise SplitIDGuardError(
            f"split_ids.json ({resolved}) missing required 'splits' mapping"
        )
    parsed_sets = {}
    for key in ("fit", "dev_tune", "dev_decide"):
        raw_list = splits.get(key)
        if not isinstance(raw_list, list) or not raw_list:
            raise SplitIDGuardError(
                f"split_ids.json ({resolved}) missing non-empty ID list splits['{key}']"
            )
        parsed_sets[key] = frozenset(int(pid) for pid in raw_list)

    if parsed_sets["fit"] & parsed_sets["dev_tune"]:
        raise SplitIDGuardError(f"split_ids.json ({resolved}) has overlap between fit and dev_tune")
    if parsed_sets["fit"] & parsed_sets["dev_decide"]:
        raise SplitIDGuardError(f"split_ids.json ({resolved}) has overlap between fit and dev_decide")
    if parsed_sets["dev_tune"] & parsed_sets["dev_decide"]:
        raise SplitIDGuardError(
            f"split_ids.json ({resolved}) has overlap between dev_tune and dev_decide"
        )

    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "is_custom": is_custom,
        "seed": payload.get("seed"),
        "official_train_sha256": official_train_sha.strip().lower(),
        "expected_split_sha256": {
            key: expected_shas[key].strip().lower() for key in ("fit", "dev_tune", "dev_decide")
        },
        "fit_ids": parsed_sets["fit"],
        "dev_tune_ids": parsed_sets["dev_tune"],
        "dev_decide_ids": parsed_sets["dev_decide"],
    }


def extract_annotation_person_ids(ann_file) -> set[int]:
    resolved = Path(ann_file).expanduser().resolve()
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SplitIDGuardError(f"Annotation file must be a JSON list: {resolved}")
    ids = set()
    for row in data:
        if not isinstance(row, dict) or "id" not in row:
            raise SplitIDGuardError(f"Annotation entry missing 'id' field in {resolved}")
        ids.add(int(row["id"]))
    return ids


def annotation_has_dev_decide_ids(ann_file, split_ids_info: dict) -> set[int]:
    ann_ids = extract_annotation_person_ids(ann_file)
    return ann_ids & split_ids_info["dev_decide_ids"]


def load_locked_config(locked_config_path) -> dict:
    path = Path(locked_config_path).expanduser().resolve()
    if not path.is_file():
        raise LockedConfigValidationError(f"locked_config file does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise LockedConfigValidationError("locked_config must be a JSON/YAML mapping")
    return payload


def extract_checkpoint_locked_metadata(resume_path) -> dict:
    """Strictly read control, seed, margin params, epochs, and commit from checkpoint ONLY.

    Never falls back to CLI arguments. Raises LockedConfigValidationError if config is absent.
    """
    if not resume_path:
        raise LockedConfigValidationError("dev-decide evaluation requires --resume PATH")
    resolved = Path(resume_path).expanduser().resolve()
    if not resolved.is_file():
        raise LockedConfigValidationError(f"Checkpoint file does not exist: {resolved}")
    import torch

    ckpt_sha = sha256_file(resolved)
    ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise LockedConfigValidationError(
            f"Checkpoint {resolved} must be a dict containing saved 'config'; CLI fallback is forbidden"
        )
    saved_cfg = ckpt.get("config")
    if saved_cfg is None:
        raise LockedConfigValidationError(
            f"Checkpoint {resolved} does not contain saved 'config'; CLI fallback is forbidden"
        )

    def _get(obj, key):
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    exp = _get(saved_cfg, "experiment")
    misc = _get(saved_cfg, "misc")
    sched = _get(saved_cfg, "schedule")
    if exp is None or misc is None:
        raise LockedConfigValidationError(
            f"Checkpoint {resolved} saved 'config' is missing 'experiment' or 'misc' section"
        )

    control = _get(exp, "margin_mode")
    strength = _get(exp, "margin_strength")
    m_max = _get(exp, "margin_max")
    seed = _get(misc, "seed")
    if control is None or strength is None or m_max is None or seed is None:
        raise LockedConfigValidationError(
            f"Checkpoint {resolved} saved 'config' missing required fields "
            "(experiment.margin_mode, experiment.margin_strength, experiment.margin_max, misc.seed); "
            "CLI fallback is forbidden"
        )
    if isinstance(seed, bool):
        raise LockedConfigValidationError(f"Checkpoint {resolved} saved misc.seed is invalid: {seed!r}")

    train_epochs = ckpt.get("epoch")
    if train_epochs is None and sched is not None:
        train_epochs = _get(sched, "epoch")
    if train_epochs is None or isinstance(train_epochs, bool):
        raise LockedConfigValidationError(
            f"Checkpoint {resolved} is missing required 'train_epochs' "
            "(neither checkpoint['epoch'] nor config.schedule.epoch is set); "
            "cannot verify locked_config for dev-decide evaluation"
        )
    train_epochs = int(train_epochs)
    if train_epochs < 1:
        raise LockedConfigValidationError(
            f"Checkpoint {resolved} has invalid 'train_epochs': {train_epochs}"
        )

    train_git_commit = ckpt.get("train_git_commit")
    if not train_git_commit:
        train_git_commit = _get(misc, "train_git_commit")
    if not isinstance(train_git_commit, str) or not train_git_commit.strip():
        raise LockedConfigValidationError(
            f"Checkpoint {resolved} is missing required 'train_git_commit' "
            "(neither checkpoint['train_git_commit'] nor config.misc.train_git_commit is set); "
            "cannot verify locked_config for dev-decide evaluation"
        )
    train_git_commit = train_git_commit.strip()

    return {
        "checkpoint_path": str(resolved),
        "checkpoint_sha256": ckpt_sha,
        "control": str(control),
        "seed": int(seed),
        "margin_strength": float(strength),
        "margin_max": float(m_max),
        "train_epochs": train_epochs,
        "train_git_commit": train_git_commit,
    }


def validate_locked_config(
    locked_config_path,
    *,
    dev_decide_sha256: str,
    checkpoint_sha256: str,
    margin_mode: str,
    seed: int,
    margin_strength: float,
    margin_max: float,
    train_epochs: int | None = None,
    train_git_commit: str | None = None,
    repo_root=None,
    expected_git_commit: str | None = None,
    fit_sha256: str | None = None,
    dev_tune_sha256: str | None = None,
) -> dict:
    """Strictly validate locked_config (commit, splits, controls, and checkpoint registry).

    Required keys in locked_config:
      - git_commit: str matching current repo HEAD commit
      - split_sha256: dict containing 64-char SHA256 for 'fit', 'dev_tune', 'dev_decide'
      - controls: dict mapping control name (e.g. 'A0', 'A6', 'A8') to
                  {'margin_strength': float, 'margin_max': float}
      - checkpoints: non-empty list of dicts, each containing:
                     {'control', 'seed', 'checkpoint_sha256', 'train_git_commit', 'train_epochs'}
    """
    if not locked_config_path:
        raise DevDecideGuardError(
            "BLOCKED: dev-decide evaluation requires --locked_config PATH."
        )
    if not _is_valid_sha256(checkpoint_sha256):
        raise LockedConfigValidationError(
            f"Invalid checkpoint_sha256 provided for locked_config validation: {checkpoint_sha256!r}"
        )
    payload = load_locked_config(locked_config_path)

    # 1. git_commit
    locked_commit = payload.get("git_commit")
    if not isinstance(locked_commit, str) or not locked_commit.strip():
        raise LockedConfigValidationError(
            "locked_config is missing required non-empty 'git_commit'"
        )
    actual_commit = (
        expected_git_commit.strip()
        if expected_git_commit is not None
        else current_git_commit(repo_root=repo_root)
    )
    if locked_commit.strip().lower() != actual_commit.lower():
        raise LockedConfigValidationError(
            f"locked_config git_commit mismatch: locked={locked_commit!r}, current={actual_commit!r}"
        )

    # 2. split_sha256
    split_hashes = payload.get("split_sha256")
    if not isinstance(split_hashes, dict):
        raise LockedConfigValidationError(
            "locked_config is missing required mapping 'split_sha256'"
        )
    for req_key in ("fit", "dev_tune", "dev_decide"):
        if not _is_valid_sha256(split_hashes.get(req_key)):
            raise LockedConfigValidationError(
                f"locked_config split_sha256['{req_key}'] must be a 64-char SHA256 hex string"
            )
    if split_hashes["dev_decide"].strip().lower() != dev_decide_sha256.lower():
        raise LockedConfigValidationError(
            "locked_config split_sha256['dev_decide'] mismatch: "
            f"locked={split_hashes['dev_decide']}, actual={dev_decide_sha256}"
        )
    if fit_sha256 is not None and split_hashes["fit"].strip().lower() != fit_sha256.lower():
        raise LockedConfigValidationError(
            "locked_config split_sha256['fit'] mismatch: "
            f"locked={split_hashes['fit']}, actual={fit_sha256}"
        )
    if dev_tune_sha256 is not None and split_hashes["dev_tune"].strip().lower() != dev_tune_sha256.lower():
        raise LockedConfigValidationError(
            "locked_config split_sha256['dev_tune'] mismatch: "
            f"locked={split_hashes['dev_tune']}, actual={dev_tune_sha256}"
        )

    # 3. controls (selected strength per control)
    controls = payload.get("controls")
    if not isinstance(controls, dict) or not controls:
        raise LockedConfigValidationError(
            "locked_config is missing required non-empty mapping 'controls'"
        )
    if margin_mode not in controls or not isinstance(controls[margin_mode], dict):
        raise LockedConfigValidationError(
            f"locked_config['controls'] does not contain locked settings for mode '{margin_mode}'"
        )
    ctrl_cfg = controls[margin_mode]
    if "margin_strength" not in ctrl_cfg or "margin_max" not in ctrl_cfg:
        raise LockedConfigValidationError(
            f"locked_config['controls']['{margin_mode}'] must specify 'margin_strength' and 'margin_max'"
        )
    locked_strength = float(ctrl_cfg["margin_strength"])
    locked_max = float(ctrl_cfg["margin_max"])
    if abs(locked_strength - float(margin_strength)) > 1e-9:
        raise LockedConfigValidationError(
            f"locked_config margin_strength mismatch for {margin_mode}: "
            f"locked={locked_strength}, checkpoint={margin_strength}"
        )
    if abs(locked_max - float(margin_max)) > 1e-9:
        raise LockedConfigValidationError(
            f"locked_config margin_max mismatch for {margin_mode}: "
            f"locked={locked_max}, checkpoint={margin_max}"
        )

    # 4. checkpoints list binding
    checkpoints = payload.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        raise LockedConfigValidationError(
            "locked_config is missing required non-empty list 'checkpoints'"
        )
    matched_entry = None
    for idx, entry in enumerate(checkpoints):
        if not isinstance(entry, dict):
            raise LockedConfigValidationError(f"locked_config['checkpoints'][{idx}] must be a dict")
        for req_field in ("control", "seed", "checkpoint_sha256", "train_git_commit", "train_epochs"):
            if req_field not in entry or entry[req_field] is None:
                raise LockedConfigValidationError(
                    f"locked_config['checkpoints'][{idx}] missing required field '{req_field}'"
                )
        if not isinstance(entry["control"], str) or not entry["control"].strip():
            raise LockedConfigValidationError(
                f"locked_config['checkpoints'][{idx}]['control'] must be a non-empty string"
            )
        if isinstance(entry["seed"], bool) or not isinstance(entry["seed"], int):
            raise LockedConfigValidationError(
                f"locked_config['checkpoints'][{idx}]['seed'] must be an integer"
            )
        if not _is_valid_sha256(entry["checkpoint_sha256"]):
            raise LockedConfigValidationError(
                f"locked_config['checkpoints'][{idx}]['checkpoint_sha256'] must be a 64-char SHA256 hex string"
            )
        if not isinstance(entry["train_git_commit"], str) or not entry["train_git_commit"].strip():
            raise LockedConfigValidationError(
                f"locked_config['checkpoints'][{idx}]['train_git_commit'] must be a non-empty string"
            )
        if isinstance(entry["train_epochs"], bool) or not isinstance(entry["train_epochs"], int) or entry["train_epochs"] < 1:
            raise LockedConfigValidationError(
                f"locked_config['checkpoints'][{idx}]['train_epochs'] must be a positive integer"
            )
        if entry["checkpoint_sha256"].strip().lower() == checkpoint_sha256.strip().lower():
            if matched_entry is not None:
                raise LockedConfigValidationError(
                    f"Duplicate checkpoint_sha256 in locked_config['checkpoints']: {checkpoint_sha256}"
                )
            matched_entry = entry

    if matched_entry is None:
        raise LockedConfigValidationError(
            f"Checkpoint SHA256 {checkpoint_sha256} is NOT listed in locked_config['checkpoints']"
        )
    if matched_entry["control"].strip() != str(margin_mode).strip():
        raise LockedConfigValidationError(
            f"locked_config checkpoint control mismatch: "
            f"locked={matched_entry['control']!r}, checkpoint={margin_mode!r}"
        )
    if int(matched_entry["seed"]) != int(seed):
        raise LockedConfigValidationError(
            f"locked_config checkpoint seed mismatch: "
            f"locked={matched_entry['seed']}, checkpoint={seed}"
        )
    if train_epochs is None or isinstance(train_epochs, bool) or int(train_epochs) < 1:
        raise LockedConfigValidationError(
            "Checkpoint metadata is missing required 'train_epochs' for locked_config verification"
        )
    if not isinstance(train_git_commit, str) or not train_git_commit.strip():
        raise LockedConfigValidationError(
            "Checkpoint metadata is missing required 'train_git_commit' for locked_config verification"
        )
    if int(matched_entry["train_epochs"]) != int(train_epochs):
        raise LockedConfigValidationError(
            f"locked_config checkpoint train_epochs mismatch: "
            f"locked={matched_entry['train_epochs']}, checkpoint={train_epochs}"
        )
    if matched_entry["train_git_commit"].strip().lower() != train_git_commit.strip().lower():
        raise LockedConfigValidationError(
            f"locked_config checkpoint train_git_commit mismatch: "
            f"locked={matched_entry['train_git_commit']!r}, checkpoint={train_git_commit!r}"
        )

    out = dict(payload)
    out["matched_checkpoint"] = matched_entry
    return out


def check_annotation_file(
    ann_file,
    *,
    role: str,
    eval_only: bool = False,
    allow_test_sanity: bool = False,
    allow_dev_decide: bool = False,
    final_full_train: bool = False,
    split_ids_path=None,
    split_ids_info: dict | None = None,
    logger=None,
    official_test_sha256: str = OFFICIAL_TEST_ANNO_SHA256,
    dev_decide_sha256: str = DEV_DECIDE_ANNO_SHA256,
):
    """Hash ``ann_file`` and enforce official test-set SHA256 guard and ID-level split guards.

    Returns ``(sha256_hex, is_official_test)``.
    """
    resolved = Path(ann_file).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Annotation file does not exist ({role}): {resolved}")

    file_sha = sha256_file(resolved)

    # Guard 1: Official TAG-PEDES test_reid.json (SHA256)
    is_official_test = file_sha.lower() == official_test_sha256.lower()
    if is_official_test:
        if role == "train":
            raise OfficialTestSetGuardError(
                f"BLOCKED: official TAG-PEDES test annotation ({resolved}, sha256={file_sha}) "
                "can NEVER be used as training data."
            )
        if eval_only and allow_test_sanity:
            banner = (
                "========================================================================\n"
                "WARNING: OFFICIAL TAG-PEDES TEST SET SANITY CHECK ENABLED\n"
                f"  role={role} | file={resolved}\n"
                f"  sha256={file_sha}\n"
                "  Allowed ONLY because both --eval_only and --allow_test_sanity are set.\n"
                "  Do NOT use official test results for method/param/epoch/threshold choices.\n"
                "========================================================================"
            )
            if logger is not None:
                for line in banner.splitlines():
                    logger.warning(line)
            else:
                print(banner)
            return file_sha, True

        raise OfficialTestSetGuardError(
            f"BLOCKED: evaluation annotation '{resolved}' matches official TAG-PEDES "
            f"test_reid.json (sha256={file_sha}). Official test set is protected by default. "
            "To run the legacy checkpoint sanity check, pass BOTH "
            "--eval_only AND --allow_test_sanity."
        )

    # Guard 2: ID-level split boundary enforcement using splits/split_ids.json
    if split_ids_info is None:
        split_ids_info = load_split_ids(split_ids_path)

    ann_ids = extract_annotation_person_ids(resolved)
    hit_fit = ann_ids & split_ids_info["fit_ids"]
    hit_tune = ann_ids & split_ids_info["dev_tune_ids"]
    hit_decide = ann_ids & split_ids_info["dev_decide_ids"]
    expected_decide_sha = split_ids_info["expected_split_sha256"]["dev_decide"]
    is_dev_decide = (
        (role == "dev_decide")
        or (file_sha.lower() in (dev_decide_sha256.lower(), expected_decide_sha.lower()))
        or bool(hit_decide)
    )

    if not eval_only:
        if final_full_train:
            if role in ("dev_tune", "dev_decide") or (role != "train" and is_dev_decide):
                raise DevDecideGuardError(
                    f"BLOCKED: --final_full_train forbids passing dev-tune or dev-decide "
                    f"(got role={role}, file={resolved})."
                )
        else:
            if role == "train":
                if hit_decide:
                    raise DevDecideGuardError(
                        f"BLOCKED: training annotation '{resolved}' contains {len(hit_decide)} "
                        f"dev-decide person ID(s) (sample: {sorted(hit_decide)[:5]}). "
                        "Use fit_reid.json for split training, or --final_full_train only after locking."
                    )
                if hit_tune:
                    raise SplitIDGuardError(
                        f"BLOCKED: training annotation '{resolved}' contains {len(hit_tune)} "
                        f"dev-tune person ID(s) (sample: {sorted(hit_tune)[:5]}). "
                        "Use fit_reid.json for split training, or --final_full_train only after locking."
                    )
            elif role == "dev_tune":
                if hit_decide:
                    raise DevDecideGuardError(
                        f"BLOCKED: dev-tune annotation '{resolved}' contains {len(hit_decide)} "
                        f"dev-decide person ID(s) (sample: {sorted(hit_decide)[:5]})."
                    )
                if hit_fit:
                    raise SplitIDGuardError(
                        f"BLOCKED: dev-tune annotation '{resolved}' contains {len(hit_fit)} "
                        f"fit person ID(s) (sample: {sorted(hit_fit)[:5]})."
                    )
            elif is_dev_decide:
                raise DevDecideGuardError(
                    f"BLOCKED: dev-decide annotation '{resolved}' (role={role}, sha256={file_sha}) "
                    "is strictly forbidden during training."
                )
    else:
        if role != "train" and is_dev_decide and not allow_dev_decide:
            raise DevDecideGuardError(
                f"BLOCKED: evaluation annotation '{resolved}' (role={role}) contains "
                f"{len(hit_decide)} dev-decide person ID(s) (sample: {sorted(hit_decide)[:5]}) "
                "or matches dev-decide. Evaluation MUST pass --locked_config."
            )

    return file_sha, False


def collect_split_hashes(split_paths: dict) -> dict:
    """Compute {role: {'path': str, 'sha256': str}} for all non-None annotation paths."""
    result = {}
    for role, path in split_paths.items():
        if path is None:
            continue
        resolved = Path(path).expanduser().resolve()
        result[role] = {
            "path": str(resolved),
            "sha256": sha256_file(resolved),
        }
    return result
