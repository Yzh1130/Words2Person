"""Pairwise contrastive margin builders for controlled margin modes A0-A8.

Controls:
  A0: No margin (exact baseline path).
  A1: Fixed margin on all cross-ID negative pairs.
  A2: Fixed margin on same-source cross-ID negative pairs only.
  A3: Text-length adaptive margin.
  A4: Text-only mutually-exclusive attribute difference margin.
  A5: One-sided visually supported attribute margin on (image x, text y):
        Image x has text attribute u, text y has attribute v, (u, v) mutually exclusive:
          d_img(x, y) = max(0, p_x(u) - p_x(v))
          M_i2t[x, y] = min(m_max, alpha * sum_a d_img(x, y))  on id_x != id_y, 0 on positives.
        Image-to-text uses M_i2t (query image x); text-to-image uses M_i2t.T (candidate image x).
  A6: Two-sided visually supported attribute margin:
        For each slot a where text x explicitly states u, text y explicitly states v,
        and (u, v) are mutually exclusive:
          d_x = max(0, p_x(u) - p_x(v))
          d_y = max(0, p_y(v) - p_y(u))
          s(x, y) = sum_a d_x * d_y
        m(x, y) = min(m_max, alpha * s(x, y))   on negative pairs (id_x != id_y), 0 on positives.
  A7: Shuffled A6 — symmetrically permutes A6 margin values within same-source negative pairs
      and separately within cross-source negative pairs while preserving exact value distribution.
  A8: Row-wise total negative-mass balanced control (same strength as A6):
        For each direction, each row, over negative candidates j (id_j != id_i):
          u_j = logit_scale * cos_j
          b_j = logit_scale * m_A6(i, j)
          c = logsumexp(u_j + b_j) - logsumexp(u_j)   (c = 0 if no negatives; detached)
        Adds c to all negative logits in that row; positives unchanged.
        Computed separately for global features and TSE features, and for i2t and t2i.

All margins and A8 shifts:
  - Are strictly 0 on positive pairs (id_i == id_j).
  - Are detached (never backpropagate gradients).
  - Equal exact 0 (identical to A0) whenever margin_strength == 0.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from misc.text_attributes import (
    SLOT_NAMES,
    SLOT_VOCAB,
    build_mutex_matrices,
    encode_attributes_to_indices,
    parse_caption_attributes,
)

VALID_MARGIN_MODES = ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")
IMAGE_PROB_MARGIN_MODES = ("A5", "A6", "A7", "A8")


class AttributeTableValidationError(RuntimeError):
    """Raised when an attribute table is missing, incomplete, or contains invalid probabilities."""


def _normalize_rel_path(path_str: str) -> str:
    return str(path_str).replace("\\", "/")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class AttributeLookupTable:
    """Precomputed lookup table for text slot indices and frozen image attribute probabilities."""

    def __init__(
        self,
        text_slot_by_key: Optional[Dict[Tuple[str, int], Dict[str, int]]] = None,
        image_prob_by_path: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        source_path: Optional[str] = None,
        sha256: Optional[str] = None,
    ):
        self.text_slot_by_key = {
            (_normalize_rel_path(k[0]), int(k[1])): v
            for k, v in (text_slot_by_key or {}).items()
        }
        self.image_prob_by_path = {
            _normalize_rel_path(fp): probs
            for fp, probs in (image_prob_by_path or {}).items()
        }
        self.source_path = source_path
        self.sha256 = sha256
        self._caption_cache: Dict[str, Dict[str, int]] = {}

    @property
    def has_image_probs(self) -> bool:
        return len(self.image_prob_by_path) > 0

    @classmethod
    def from_file(cls, path: str | Path) -> "AttributeLookupTable":
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Attribute table not found: {resolved}")
        digest = _sha256_file(resolved)
        if resolved.suffix == ".pt":
            payload = torch.load(resolved, map_location="cpu", weights_only=False)
            return cls._from_payload(payload, source_path=str(resolved), sha256=digest)
        if resolved.suffix == ".npz":
            data = np.load(resolved, allow_pickle=True)
            meta = json.loads(str(data["meta_json"]))
            file_paths = meta["image_file_paths"]
            caption_keys = [tuple(k) for k in meta["caption_keys"]]
            text_slot_by_key: Dict[Tuple[str, int], Dict[str, int]] = {}
            for idx, key in enumerate(caption_keys):
                text_slot_by_key[(_normalize_rel_path(key[0]), int(key[1]))] = {
                    slot: int(data[f"text_{slot}"][idx]) for slot in SLOT_NAMES
                }
            image_prob_by_path: Dict[str, Dict[str, np.ndarray]] = {}
            for idx, fp in enumerate(file_paths):
                image_prob_by_path[_normalize_rel_path(fp)] = {
                    slot: np.asarray(data[f"img_{slot}"][idx], dtype=np.float32)
                    for slot in SLOT_NAMES
                    if f"img_{slot}" in data
                }
            return cls(
                text_slot_by_key=text_slot_by_key,
                image_prob_by_path=image_prob_by_path,
                source_path=str(resolved),
                sha256=digest,
            )
        if resolved.suffix == ".json":
            payload = json.loads(resolved.read_text(encoding="utf-8"))
            return cls._from_payload(payload, source_path=str(resolved), sha256=digest)
        raise ValueError(f"Unsupported attribute table format: {resolved.suffix}")

    @classmethod
    def _from_payload(
        cls,
        payload: dict,
        *,
        source_path: Optional[str] = None,
        sha256: Optional[str] = None,
    ) -> "AttributeLookupTable":
        text_slot_by_key: Dict[Tuple[str, int], Dict[str, int]] = {}
        for raw_key, slot_dict in payload.get("text_slots", {}).items():
            if isinstance(raw_key, str) and "::" in raw_key:
                fp, cidx = raw_key.rsplit("::", 1)
                key = (_normalize_rel_path(fp), int(cidx))
            else:
                key = (_normalize_rel_path(raw_key[0]), int(raw_key[1]))
            text_slot_by_key[key] = {slot: int(slot_dict.get(slot, -1)) for slot in SLOT_NAMES}
        image_prob_by_path: Dict[str, Dict[str, np.ndarray]] = {}
        for fp, prob_dict in payload.get("image_probs", {}).items():
            image_prob_by_path[_normalize_rel_path(fp)] = {
                slot: np.asarray(probs, dtype=np.float32)
                for slot, probs in prob_dict.items()
            }
        return cls(
            text_slot_by_key=text_slot_by_key,
            image_prob_by_path=image_prob_by_path,
            source_path=source_path,
            sha256=sha256,
        )

    @staticmethod
    def _validate_slot_probs(fp: str, slot: str, probs: np.ndarray) -> np.ndarray:
        arr = np.asarray(probs, dtype=np.float32)
        expected_k = len(SLOT_VOCAB[slot])
        if arr.ndim != 1 or arr.shape[0] != expected_k:
            raise AttributeTableValidationError(
                f"Attribute table slot '{slot}' probability length mismatch for '{fp}': "
                f"got shape {arr.shape}, expected ({expected_k},)"
            )
        if not np.isfinite(arr).all():
            raise AttributeTableValidationError(
                f"Attribute table slot '{slot}' contains NaN/Inf for '{fp}'"
            )
        if float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
            raise AttributeTableValidationError(
                f"Attribute table slot '{slot}' probabilities out of [0, 1] for '{fp}': "
                f"min={float(arr.min()):.6f}, max={float(arr.max()):.6f}"
            )
        return arr

    def validate_coverage(self, image_file_paths: Sequence[str]) -> Dict[str, object]:
        """Strictly validate 100% image path coverage and per-slot probability integrity."""
        unique_paths = sorted({_normalize_rel_path(fp) for fp in image_file_paths})
        if not unique_paths:
            raise AttributeTableValidationError("Training annotation contains no image file paths")
        missing = [fp for fp in unique_paths if fp not in self.image_prob_by_path]
        if missing:
            preview = missing[:5]
            raise AttributeTableValidationError(
                f"Attribute table missing {len(missing)}/{len(unique_paths)} training image paths "
                f"(first {len(preview)} missing: {preview})"
            )
        for fp in unique_paths:
            entry = self.image_prob_by_path[fp]
            for slot in SLOT_NAMES:
                if slot not in entry:
                    raise AttributeTableValidationError(
                        f"Attribute table missing slot '{slot}' for image '{fp}'"
                    )
                self._validate_slot_probs(fp, slot, entry[slot])
        covered = len(unique_paths)
        return {
            "path": self.source_path,
            "sha256": self.sha256,
            "total_train_images": covered,
            "covered_images": covered,
            "missing_images": 0,
            "coverage_rate": 1.0,
        }

    def get_batch_text_slots(
        self,
        file_paths: Sequence[str],
        caption_local_ids: Sequence[int],
        captions: Sequence[str],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        batch_size = len(captions)
        result: Dict[str, torch.Tensor] = {}
        per_sample: list[Dict[str, int]] = []
        for fp, cidx, cap in zip(file_paths, caption_local_ids, captions):
            key = (_normalize_rel_path(fp), int(cidx))
            entry = self.text_slot_by_key.get(key)
            if entry is None:
                entry = self._caption_cache.get(cap)
                if entry is None:
                    entry = encode_attributes_to_indices(parse_caption_attributes(cap))
                    self._caption_cache[cap] = entry
            per_sample.append(entry)
        for slot in SLOT_NAMES:
            arr = [per_sample[i][slot] for i in range(batch_size)]
            result[slot] = torch.tensor(arr, dtype=torch.long, device=device)
        return result

    def get_batch_image_probs(
        self,
        file_paths: Sequence[str],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        batch_size = len(file_paths)
        norm_paths = [_normalize_rel_path(fp) for fp in file_paths]
        missing = [fp for fp in norm_paths if fp not in self.image_prob_by_path]
        if missing:
            unique_missing = list(dict.fromkeys(missing))
            raise AttributeTableValidationError(
                f"Attribute table missing {len(unique_missing)} batch image path(s) "
                f"(first {min(5, len(unique_missing))}: {unique_missing[:5]})"
            )
        result: Dict[str, torch.Tensor] = {}
        for slot in SLOT_NAMES:
            k = len(SLOT_VOCAB[slot])
            mat = np.empty((batch_size, k), dtype=np.float32)
            for i, fp in enumerate(norm_paths):
                entry = self.image_prob_by_path[fp]
                if slot not in entry:
                    raise AttributeTableValidationError(
                        f"Attribute table missing slot '{slot}' for image '{fp}'"
                    )
                mat[i] = self._validate_slot_probs(fp, slot, entry[slot])
            result[slot] = torch.from_numpy(mat).to(device=device, dtype=torch.float32)
        return result


def _cap_margin(raw: torch.Tensor, m_max: float) -> torch.Tensor:
    if m_max > 0.0:
        return torch.clamp(raw, min=0.0, max=float(m_max))
    return torch.clamp(raw, min=0.0)


@torch.no_grad()
def compute_a4_text_diff_score(
    text_slots: Dict[str, torch.Tensor],
    mutex_tensors: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Count mutually exclusive attribute slots explicitly mentioned by both texts."""
    first_slot = next(iter(text_slots.values()))
    b = first_slot.shape[0]
    score = torch.zeros((b, b), dtype=torch.float32, device=first_slot.device)
    for slot in SLOT_NAMES:
        u = text_slots[slot]  # [B]
        valid = u >= 0
        u_safe = u.clamp_min(0)
        mutex = mutex_tensors[slot]  # [K, K]
        is_mutex = mutex[u_safe[:, None], u_safe[None, :]]  # [B, B]
        both_valid = valid[:, None] & valid[None, :]
        score = score + (is_mutex & both_valid).float()
    return score


@torch.no_grad()
def compute_a5_a6_score(
    text_slots: Dict[str, torch.Tensor],
    image_probs: Dict[str, torch.Tensor],
    mutex_tensors: Dict[str, torch.Tensor],
    two_sided: bool,
) -> torch.Tensor:
    """Compute image-by-text (M_i2t[x, y]) discrepancy matrix for A5 or A6.

    Row x indexes image x (text attribute u, image prob p_x); column y indexes text y (attr v).
    For each slot a where text x explicitly states u, text y explicitly states v, and (u, v) mutex:
      d_x = max(0, p_x(u) - p_x(v))
      d_y = max(0, p_y(v) - p_y(u))
      A5 (two_sided=False): s_i2t(x, y) = sum_a d_x
                            (for t2i, caller transposes so element [y, x] uses image x!)
      A6 (two_sided=True) : s_i2t(x, y) = sum_a d_x * d_y  (symmetric)
    """
    first_slot = next(iter(text_slots.values()))
    b = first_slot.shape[0]
    device = first_slot.device
    score = torch.zeros((b, b), dtype=torch.float32, device=device)

    for slot in SLOT_NAMES:
        u = text_slots[slot]  # [B]
        p = image_probs[slot].float()  # [B, K]
        valid = u >= 0
        if not torch.any(valid):
            continue
        u_safe = u.clamp_min(0)
        mutex = mutex_tensors[slot]  # [K, K]
        active = (valid[:, None] & valid[None, :]) & mutex[u_safe[:, None], u_safe[None, :]]
        if not torch.any(active):
            continue

        # p_x_u[x] = p_x(u_x), shape [B, 1]
        row_idx = torch.arange(b, device=device)
        p_x_u = p[row_idx, u_safe].unsqueeze(1)  # [B, 1]
        # p_x_v[x, y] = p_x(v_y), shape [B, B]
        p_x_v = p[:, u_safe]  # [B, B]
        d_x = torch.clamp(p_x_u - p_x_v, min=0.0)  # [B, B]

        if two_sided:
            # d_y[x, y] = max(0, p_y(v_y) - p_y(u_x)) == d_x.t()[x, y]
            d_y = d_x.t()
            contrib = d_x * d_y
        else:
            contrib = d_x
        score = score + contrib * active.float()
    return score


@torch.no_grad()
def shuffle_a6_margins(
    a6_margin: torch.Tensor,
    ids: torch.Tensor,
    source_ids: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Construct A7 by symmetrically permuting A6 margins within same-source negative pairs
    and separately within cross-source negative pairs while preserving exact value distribution.
    """
    b = a6_margin.shape[0]
    device = a6_margin.device
    out = torch.zeros_like(a6_margin)

    neg_mask = ~ids.view(-1, 1).eq(ids.view(1, -1))
    same_src = source_ids.view(-1, 1).eq(source_ids.view(1, -1))
    upper = torch.triu(torch.ones((b, b), dtype=torch.bool, device=device), diagonal=1)

    for subset_mask in (neg_mask & same_src & upper, neg_mask & (~same_src) & upper):
        idx_i, idx_j = torch.nonzero(subset_mask, as_tuple=True)
        n = idx_i.numel()
        if n == 0:
            continue
        vals = a6_margin[idx_i, idx_j]
        perm = torch.randperm(n, generator=generator, device="cpu").to(device)
        shuffled_vals = vals[perm]
        out[idx_i, idx_j] = shuffled_vals
        out[idx_j, idx_i] = shuffled_vals
    return out


@torch.no_grad()
def compute_a8_row_balance_shift(
    logits_no_margin: torch.Tensor,
    margin_logits: torch.Tensor,
    neg_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute detached per-row shift c [B, 1] for A8 negative-mass balancing.

    For each row i, over negative columns j (neg_mask[i, j] == True):
      u_j = logits_no_margin[i, j]
      b_j = margin_logits[i, j]
      c_i = logsumexp(u_j + b_j) - logsumexp(u_j)
    Rows with zero negatives receive c_i = 0.0.
    """
    u = logits_no_margin.detach().float()
    b = margin_logits.detach().float()
    neg = neg_mask.detach().bool()

    has_neg = neg.any(dim=1)  # [B]
    c = torch.zeros((u.shape[0], 1), dtype=torch.float32, device=u.device)
    if not torch.any(has_neg):
        return c

    neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=u.device)
    u_neg = torch.where(neg[has_neg], u[has_neg], neg_inf)
    ub_neg = torch.where(neg[has_neg], u[has_neg] + b[has_neg], neg_inf)

    lse_u = torch.logsumexp(u_neg, dim=1, keepdim=True)
    lse_ub = torch.logsumexp(ub_neg, dim=1, keepdim=True)
    c[has_neg] = lse_ub - lse_u
    return c.detach()


def apply_a8_balanced_logits(
    cosine_similarities: torch.Tensor,
    a6_margin: torch.Tensor,
    neg_mask: torch.Tensor,
    logit_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute A8 balanced logits for one direction (i2t or t2i) and one branch (global or TSE).

    Returns ``(balanced_logits, c_shift)`` where ``c_shift`` has shape ``[B, 1]`` and no grad.
    """
    raw_logits = logit_scale * cosine_similarities
    with torch.no_grad():
        scale_val = logit_scale.detach().float()
        margin_logits = scale_val * a6_margin.detach().float()
        c_shift = compute_a8_row_balance_shift(
            raw_logits.detach(),
            margin_logits,
            neg_mask,
        )
    neg_f = neg_mask.detach().to(raw_logits.dtype)
    balanced_logits = raw_logits + neg_f * c_shift.to(raw_logits.dtype)
    return balanced_logits, c_shift


@torch.no_grad()
def _direction_top_neg_indices(margin_mat: torch.Tensor, neg_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """For each row, return (argmax_neg_col or -1 if row max <= 0, max_val)."""
    masked = margin_mat.float().masked_fill(~neg_mask, float("-inf"))
    max_vals, argmax_cols = masked.max(dim=1)
    has_pos = torch.isfinite(max_vals) & (max_vals > 0.0)
    top_cols = torch.where(has_pos, argmax_cols, torch.full_like(argmax_cols, -1))
    return top_cols, torch.where(has_pos, max_vals, torch.zeros_like(max_vals))


@torch.no_grad()
def _direction_max_sets_disjoint_rate(
    m_a: torch.Tensor,
    m_b: torch.Tensor,
    neg_mask: torch.Tensor,
    eps: float = 1e-7,
) -> float:
    """Tie-aware disagreement rate: fraction of rows with negatives whose max-margin negative sets
    do not intersect (or exactly one has positive margin while the other is all-zero).
    """
    has_neg = neg_mask.any(dim=1)
    if not torch.any(has_neg):
        return 0.0
    a = m_a.float().masked_fill(~neg_mask, float("-inf"))
    b = m_b.float().masked_fill(~neg_mask, float("-inf"))
    max_a = a.max(dim=1, keepdim=True)[0]
    max_b = b.max(dim=1, keepdim=True)[0]
    pos_a = torch.isfinite(max_a[:, 0]) & (max_a[:, 0] > 0.0)
    pos_b = torch.isfinite(max_b[:, 0]) & (max_b[:, 0] > 0.0)

    set_a = neg_mask & pos_a[:, None] & (m_a.float() >= max_a - eps)
    set_b = neg_mask & pos_b[:, None] & (m_b.float() >= max_b - eps)

    both_zero = (~pos_a) & (~pos_b)
    both_pos_overlap = pos_a & pos_b & (set_a & set_b).any(dim=1)
    agree = both_zero | both_pos_overlap
    disagree = (~agree) & has_neg
    return float(disagree.sum().item()) / float(has_neg.sum().item())


@torch.no_grad()
def _top_k_sim_margin_share(
    margin_mat: torch.Tensor,
    cos_mat: torch.Tensor,
    neg_mask: torch.Tensor,
    k: int = 10,
) -> float:
    """Fraction of total added margin mass landing on the top-k highest-similarity negatives per row."""
    m = margin_mat.float() * neg_mask.float()
    total_mass = float(m.sum().item())
    if total_mass <= 0.0:
        return 0.0
    b, n = cos_mat.shape
    k_eff = min(int(k), n)
    if k_eff <= 0:
        return 0.0
    neg_cos = cos_mat.detach().float().masked_fill(~neg_mask, float("-inf"))
    top_vals, top_idx = torch.topk(neg_cos, k=k_eff, dim=1)
    valid_top = torch.isfinite(top_vals)
    gathered_m = torch.gather(m, dim=1, index=top_idx) * valid_top.float()
    return float(gathered_m.sum().item()) / total_mass


@torch.no_grad()
def compute_detailed_margin_diagnostics(
    margin_i2t: torch.Tensor,
    neg_mask: torch.Tensor,
    m_max: float,
    cos_i2t: Optional[torch.Tensor] = None,
    cos_t2i: Optional[torch.Tensor] = None,
    cos_i2t_tse: Optional[torch.Tensor] = None,
    cos_t2i_tse: Optional[torch.Tensor] = None,
    a4_margin: Optional[torch.Tensor] = None,
    a5_margin_i2t: Optional[torch.Tensor] = None,
    a6_margin: Optional[torch.Tensor] = None,
    topk: int = 10,
) -> Dict[str, float]:
    """Compute Stage-1 Revision 4 detailed diagnostics for A4/A5/A6 margins.

    All metrics respect the exact directional convention:
      - i2t uses M_i2t
      - t2i uses M_i2t.T
    """
    stats = summarize_margin(margin_i2t, neg_mask, m_max=m_max)
    neg_t2i = neg_mask.t()
    margin_t2i = margin_i2t.t()

    # Share of added margin falling on top-10 highest-similarity negatives (global & TSE)
    if cos_i2t is not None and cos_t2i is not None:
        share_i2t = _top_k_sim_margin_share(margin_i2t, cos_i2t, neg_mask, k=topk)
        share_t2i = _top_k_sim_margin_share(margin_t2i, cos_t2i, neg_t2i, k=topk)
        stats["margin_top10_sim_share_i2t"] = share_i2t
        stats["margin_top10_sim_share_t2i"] = share_t2i
        stats["margin_top10_sim_share"] = 0.5 * (share_i2t + share_t2i)
    if cos_i2t_tse is not None and cos_t2i_tse is not None:
        share_i2t_tse = _top_k_sim_margin_share(margin_i2t, cos_i2t_tse, neg_mask, k=topk)
        share_t2i_tse = _top_k_sim_margin_share(margin_t2i, cos_t2i_tse, neg_t2i, k=topk)
        stats["margin_top10_sim_share_tse"] = 0.5 * (share_i2t_tse + share_t2i_tse)

    # Per-query max-margin negative disagreement across A4, A5, A6
    if a4_margin is not None and a5_margin_i2t is not None and a6_margin is not None:
        dir_results = []
        for nm, m4, m5, m6 in (
            (neg_mask, a4_margin, a5_margin_i2t, a6_margin),
            (neg_t2i, a4_margin.t(), a5_margin_i2t.t(), a6_margin.t()),
        ):
            has_neg = nm.any(dim=1)
            denom = float(has_neg.sum().item())
            if denom <= 0.0:
                dir_results.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                continue
            t4, _ = _direction_top_neg_indices(m4, nm)
            t5, _ = _direction_top_neg_indices(m5, nm)
            t6, _ = _direction_top_neg_indices(m6, nm)
            d45 = float(((t4 != t5) & has_neg).sum().item()) / denom
            d46 = float(((t4 != t6) & has_neg).sum().item()) / denom
            d56 = float(((t5 != t6) & has_neg).sum().item()) / denom
            d_any = float((((t4 != t5) | (t4 != t6) | (t5 != t6)) & has_neg).sum().item()) / denom
            s45 = _direction_max_sets_disjoint_rate(m4, m5, nm)
            s46 = _direction_max_sets_disjoint_rate(m4, m6, nm)
            s56 = _direction_max_sets_disjoint_rate(m5, m6, nm)
            dir_results.append((d45, d46, d56, d_any, s45, s46, s56))

        stats["top_neg_disagree_a4_a5"] = 0.5 * (dir_results[0][0] + dir_results[1][0])
        stats["top_neg_disagree_a4_a6"] = 0.5 * (dir_results[0][1] + dir_results[1][1])
        stats["top_neg_disagree_a5_a6"] = 0.5 * (dir_results[0][2] + dir_results[1][2])
        stats["top_neg_disagree_any"] = 0.5 * (dir_results[0][3] + dir_results[1][3])
        stats["top_neg_disagree_a4_a5_i2t"] = dir_results[0][0]
        stats["top_neg_disagree_a4_a5_t2i"] = dir_results[1][0]
        stats["top_neg_disagree_a4_a6_i2t"] = dir_results[0][1]
        stats["top_neg_disagree_a4_a6_t2i"] = dir_results[1][1]
        stats["top_neg_disagree_a5_a6_i2t"] = dir_results[0][2]
        stats["top_neg_disagree_a5_a6_t2i"] = dir_results[1][2]
        stats["top_neg_disagree_set_a4_a5"] = 0.5 * (dir_results[0][4] + dir_results[1][4])
        stats["top_neg_disagree_set_a4_a6"] = 0.5 * (dir_results[0][5] + dir_results[1][5])
        stats["top_neg_disagree_set_a5_a6"] = 0.5 * (dir_results[0][6] + dir_results[1][6])

    return stats


class PairMarginBuilder:
    """Stateful helper that builds [B, B] detached image-by-text margins for A0-A8."""

    def __init__(
        self,
        mode: str = "A0",
        strength: float = 0.0,
        m_max: float = 0.0,
        text_length_cap: int = 77,
        attr_table: Optional[AttributeLookupTable] = None,
        shuffle_seed: int = 0,
    ):
        if mode not in VALID_MARGIN_MODES:
            raise ValueError(f"Unsupported margin_mode '{mode}'; valid: {VALID_MARGIN_MODES}")
        if strength < 0.0:
            raise ValueError("margin_strength must be non-negative")
        if m_max < 0.0:
            raise ValueError("margin_max must be non-negative")
        self.mode = mode
        self.strength = float(strength)
        self.m_max = float(m_max)
        self.text_length_cap = max(1, int(text_length_cap))
        self.attr_table = attr_table or AttributeLookupTable()
        self.shuffle_seed = int(shuffle_seed)
        self._step_counter = 0
        self._mutex_cpu = {
            slot: torch.tensor(mat, dtype=torch.bool)
            for slot, mat in build_mutex_matrices().items()
        }
        self._mutex_by_device: Dict[torch.device, Dict[str, torch.Tensor]] = {}

    def _get_mutex(self, device: torch.device) -> Dict[str, torch.Tensor]:
        cached = self._mutex_by_device.get(device)
        if cached is None:
            cached = {slot: t.to(device) for slot, t in self._mutex_cpu.items()}
            self._mutex_by_device[device] = cached
        return cached

    @property
    def is_noop(self) -> bool:
        return self.mode == "A0" or self.strength == 0.0

    @torch.no_grad()
    def build_a4_a5_a6_family(
        self,
        ids: torch.Tensor,
        captions: Optional[Sequence[str]] = None,
        file_paths: Optional[Sequence[str]] = None,
        caption_local_ids: Optional[Sequence[int]] = None,
        text_slots: Optional[Dict[str, torch.Tensor]] = None,
        image_probs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Compute A4, A5 (image x text), and A6 margin matrices under current strength/m_max."""
        device = ids.device
        b = ids.shape[0]
        neg_mask = ~ids.view(-1, 1).eq(ids.view(1, -1))
        neg_f = neg_mask.float()
        mutex = self._get_mutex(device)

        if text_slots is None:
            if captions is None or file_paths is None:
                raise ValueError("A4/A5/A6 require captions and file_paths (or pre-extracted text_slots)")
            cap_ids = caption_local_ids if caption_local_ids is not None else [0] * b
            text_slots = self.attr_table.get_batch_text_slots(
                file_paths, cap_ids, captions, device
            )
        s4 = compute_a4_text_diff_score(text_slots, mutex)
        m4 = (_cap_margin(self.strength * s4, self.m_max) * neg_f).detach()

        if image_probs is None:
            if file_paths is not None and self.attr_table.has_image_probs:
                image_probs = self.attr_table.get_batch_image_probs(file_paths, device)
            else:
                return m4, None, None

        s5 = compute_a5_a6_score(text_slots, image_probs, mutex, two_sided=False)
        s6 = compute_a5_a6_score(text_slots, image_probs, mutex, two_sided=True)
        m5 = (_cap_margin(self.strength * s5, self.m_max) * neg_f).detach()
        m6 = (_cap_margin(self.strength * s6, self.m_max) * neg_f).detach()
        return m4, m5, m6

    @torch.no_grad()
    def build(
        self,
        ids: torch.Tensor,
        source_ids: torch.Tensor,
        captions: Optional[Sequence[str]] = None,
        file_paths: Optional[Sequence[str]] = None,
        caption_local_ids: Optional[Sequence[int]] = None,
        text_word_lens: Optional[torch.Tensor] = None,
        text_slots: Optional[Dict[str, torch.Tensor]] = None,
        image_probs: Optional[Dict[str, torch.Tensor]] = None,
        return_family: bool = False,
    ):
        """Build image-by-text pairwise margin matrix [B, B] and summary statistics.

        For A8, returns the underlying A6 margin matrix (used by the model to compute
        row-wise detached negative-mass balance shift c separately for global & TSE).
        Returns ``(None, stats)`` (or ``(None, stats, None)``) when mode == 'A0' or strength == 0.0.
        """
        if self.is_noop:
            empty = {
                "margin_nonzero_ratio": 0.0,
                "margin_nonzero_mean": 0.0,
                "margin_max": 0.0,
                "margin_sum": 0.0,
                "margin_at_cap_ratio": 0.0,
                "margin_at_cap_of_nonzero_ratio": 0.0,
            }
            return (None, empty, None) if return_family else (None, empty)

        device = ids.device
        b = ids.shape[0]
        neg_mask = ~ids.view(-1, 1).eq(ids.view(1, -1))
        same_src_neg = neg_mask & source_ids.view(-1, 1).eq(source_ids.view(1, -1))
        family = None

        if self.mode == "A1":
            val = min(self.strength, self.m_max) if self.m_max > 0.0 else self.strength
            margin = neg_mask.float() * val
        elif self.mode == "A2":
            val = min(self.strength, self.m_max) if self.m_max > 0.0 else self.strength
            margin = same_src_neg.float() * val
        elif self.mode == "A3":
            if text_word_lens is None:
                if captions is None:
                    raise ValueError("A3 requires captions or text_word_lens")
                lens = torch.tensor(
                    [len(c.split()) for c in captions],
                    dtype=torch.float32,
                    device=device,
                )
            else:
                lens = text_word_lens.to(device=device, dtype=torch.float32)
            norm_len = torch.clamp(lens, min=0.0, max=float(self.text_length_cap)) / float(
                self.text_length_cap
            )
            score = 0.5 * (norm_len[:, None] + norm_len[None, :])
            margin = _cap_margin(self.strength * score, self.m_max) * neg_mask.float()
        elif self.mode in ("A4", "A5", "A6", "A7", "A8"):
            if self.mode in IMAGE_PROB_MARGIN_MODES:
                if image_probs is None:
                    if file_paths is None:
                        raise AttributeTableValidationError(
                            f"{self.mode} requires file_paths or pre-extracted image_probs"
                        )
                    if not self.attr_table.has_image_probs:
                        raise AttributeTableValidationError(
                            f"Margin mode {self.mode} with strength={self.strength} requires "
                            "a populated margin_attr_table with image probabilities"
                        )
                    image_probs = self.attr_table.get_batch_image_probs(file_paths, device)
            m4, m5, m6 = self.build_a4_a5_a6_family(
                ids=ids,
                captions=captions,
                file_paths=file_paths,
                caption_local_ids=caption_local_ids,
                text_slots=text_slots,
                image_probs=image_probs,
            )
            family = (m4, m5, m6)
            if self.mode == "A4":
                margin = m4
            else:
                if m5 is None or m6 is None:
                    raise AttributeTableValidationError(
                        f"Failed to compute visual margins for mode {self.mode}: missing image_probs"
                    )
                if self.mode == "A5":
                    margin = m5
                elif self.mode in ("A6", "A8"):
                    margin = m6
                elif self.mode == "A7":
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(self.shuffle_seed + self._step_counter)
                    self._step_counter += 1
                    margin = shuffle_a6_margins(m6, ids, source_ids, generator=gen)
        else:
            raise ValueError(f"Unhandled margin_mode: {self.mode}")

        margin = (margin * neg_mask.float()).detach()
        stats = summarize_margin(margin, neg_mask, m_max=self.m_max)
        if return_family:
            return margin, stats, family
        return margin, stats


@torch.no_grad()
def summarize_margin(margin: torch.Tensor, neg_mask: torch.Tensor, m_max: float = 0.0) -> Dict[str, float]:
    neg_vals = margin[neg_mask]
    if neg_vals.numel() == 0:
        return {
            "margin_nonzero_ratio": 0.0,
            "margin_nonzero_mean": 0.0,
            "margin_max": 0.0,
            "margin_sum": 0.0,
            "margin_at_cap_ratio": 0.0,
            "margin_at_cap_of_nonzero_ratio": 0.0,
        }
    nz = neg_vals[neg_vals > 0]
    nz_ratio = float(nz.numel()) / float(neg_vals.numel())
    nz_mean = float(nz.mean().item()) if nz.numel() > 0 else 0.0
    actual_max = float(neg_vals.max().item())
    m_sum = float(neg_vals.sum().item())
    if m_max > 0.0:
        at_cap = (neg_vals >= float(m_max) - 1e-7).sum().item()
        at_cap_ratio = float(at_cap) / float(neg_vals.numel())
        at_cap_of_nz = float(at_cap) / float(nz.numel()) if nz.numel() > 0 else 0.0
    else:
        at_cap_ratio = 0.0
        at_cap_of_nz = 0.0
    return {
        "margin_nonzero_ratio": nz_ratio,
        "margin_nonzero_mean": nz_mean,
        "margin_max": actual_max,
        "margin_sum": m_sum,
        "margin_at_cap_ratio": at_cap_ratio,
        "margin_at_cap_of_nonzero_ratio": at_cap_of_nz,
    }
