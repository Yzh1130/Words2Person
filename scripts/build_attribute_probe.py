#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train frozen CLIP ViT-B/16 linear attribute probes and export attribute tables.

Functional summary:
  1. Validates input annotation files via ``misc/split_guard.py`` (rejects official test
     and dev-decide annotations unconditionally).
  2. Extracts frozen float32 features using a minimal CLIP ViT-B/16 forward built directly
     from the checkpoint ``state_dict`` (verified against ``torch.jit.load`` ``encode_image``
     on CPU float32 with cosine similarity >= 0.9999).
  3. Aggregates caption-parsed attribute labels per image across 7 target slots
     (excluding ``hat`` and treating ``no_bag`` as missing).
  4. Selects per-slot L2 regularization inside ``fit`` only (person-grouped 20% inner
     validation split, class-balanced log loss) and trains class-balanced float64 L-BFGS
     multinomial logistic regression probes with 5-fold person-grouped source-stratified
     out-of-fold predictions for ``fit`` and full-fit predictions for ``dev-tune``, plus
     a source-only one-hot baseline probe.
  5. Exports ``attr_table_fit.json``, ``attr_table_dev_tune.json``, ``readability.json``,
     ``readability.csv``, and ``run_info.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from misc.pair_margin import AttributeLookupTable
from misc.split_guard import DEFAULT_SPLIT_IDS_PATH, check_annotation_file, sha256_file
from misc.text_attributes import (
    SLOT_NAMES,
    SLOT_VOCAB,
    encode_attributes_to_indices,
    parse_caption_attributes,
)

PROBE_SLOTS: Tuple[str, ...] = (
    "upper_color",
    "lower_color",
    "upper_type",
    "lower_type",
    "shoe_color",
    "bag",
    "gender",
)
L2_GRID: Tuple[float, ...] = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
CLIP_IMAGE_SIZE: int = 224
CLIP_MEAN: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
CLIP_PARITY_MIN_COSINE: float = 0.9999
MIN_AERIAL_EVAL_CLASS_COUNT: int = 10
READABILITY_DIFF_THRESHOLD: float = 0.15
N_FOLDS: int = 5
L2_VAL_FOLD: int = 0
N_BOOTSTRAP: int = 1000
FEATURE_DIM: int = 512 + 768 * 3  # 2816


def normalize_rel_path(path: str) -> str:
    return str(path).replace("\\", "/").lstrip("./")


def extract_source(file_path: str) -> str:
    norm = normalize_rel_path(file_path)
    return norm.split("/", 1)[0] if "/" in norm else "unknown"


def _git_commit(repo_root: Path = ROOT) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        check=False,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


# ---------------------------------------------------------------------------
# 1. Minimal frozen CLIP ViT-B/16 feature extractor (float32, no view_token)
# ---------------------------------------------------------------------------


def build_clip_eval_transform() -> transforms.Compose:
    """Direct bicubic resize to 224x224 + official CLIP normalization (no augmentation)."""
    return transforms.Compose(
        [
            transforms.Resize(
                (CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ]
    )


class _MinimalResidualAttentionBlock(nn.Module):
    def __init__(self, width: int, num_heads: int, mlp_dim: int):
        super().__init__()
        self.width = width
        self.num_heads = num_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * width, width, dtype=torch.float32))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * width, dtype=torch.float32))
        self.out_proj_weight = nn.Parameter(torch.empty(width, width, dtype=torch.float32))
        self.out_proj_bias = nn.Parameter(torch.empty(width, dtype=torch.float32))
        self.ln_1_weight = nn.Parameter(torch.empty(width, dtype=torch.float32))
        self.ln_1_bias = nn.Parameter(torch.empty(width, dtype=torch.float32))
        self.c_fc_weight = nn.Parameter(torch.empty(mlp_dim, width, dtype=torch.float32))
        self.c_fc_bias = nn.Parameter(torch.empty(mlp_dim, dtype=torch.float32))
        self.c_proj_weight = nn.Parameter(torch.empty(width, mlp_dim, dtype=torch.float32))
        self.c_proj_bias = nn.Parameter(torch.empty(width, dtype=torch.float32))
        self.ln_2_weight = nn.Parameter(torch.empty(width, dtype=torch.float32))
        self.ln_2_bias = nn.Parameter(torch.empty(width, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.layer_norm(x, (self.width,), self.ln_1_weight, self.ln_1_bias, eps=1e-5)
        attn_out, _ = F.multi_head_attention_forward(
            query=h,
            key=h,
            value=h,
            embed_dim_to_check=self.width,
            num_heads=self.num_heads,
            in_proj_weight=self.in_proj_weight,
            in_proj_bias=self.in_proj_bias,
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0.0,
            out_proj_weight=self.out_proj_weight,
            out_proj_bias=self.out_proj_bias,
            training=False,
            need_weights=False,
        )
        x = x + attn_out
        h2 = F.layer_norm(x, (self.width,), self.ln_2_weight, self.ln_2_bias, eps=1e-5)
        m = F.linear(h2, self.c_fc_weight, self.c_fc_bias)
        m = m * torch.sigmoid(1.702 * m)  # OpenAI CLIP QuickGELU
        m = F.linear(m, self.c_proj_weight, self.c_proj_bias)
        return x + m


class MinimalClipViTB16(nn.Module):
    """Minimal frozen float32 CLIP ViT-B/16 visual encoder constructed from state_dict."""

    def __init__(self, state_dict: Dict[str, torch.Tensor]):
        super().__init__()
        prefix = "visual." if "visual.conv1.weight" in state_dict else ""
        conv_w = state_dict[f"{prefix}conv1.weight"].detach().float()
        if conv_w.ndim != 4 or conv_w.shape[2] != conv_w.shape[3]:
            raise ValueError(f"Unexpected conv1.weight shape: {tuple(conv_w.shape)}")
        self.width = int(conv_w.shape[0])
        self.patch_size = int(conv_w.shape[2])
        self.grid_size = CLIP_IMAGE_SIZE // self.patch_size
        if self.grid_size != 14:
            raise ValueError(
                f"Expected ViT-B/16 14x14 patch grid for 224x224 input, got {self.grid_size}x{self.grid_size}"
            )
        self.num_heads = self.width // 64

        self.conv1_weight = nn.Parameter(conv_w.clone())
        self.class_embedding = nn.Parameter(
            state_dict[f"{prefix}class_embedding"].detach().float().clone()
        )
        self.positional_embedding = nn.Parameter(
            state_dict[f"{prefix}positional_embedding"].detach().float().clone()
        )
        self.ln_pre_weight = nn.Parameter(
            state_dict[f"{prefix}ln_pre.weight"].detach().float().clone()
        )
        self.ln_pre_bias = nn.Parameter(
            state_dict[f"{prefix}ln_pre.bias"].detach().float().clone()
        )
        self.ln_post_weight = nn.Parameter(
            state_dict[f"{prefix}ln_post.weight"].detach().float().clone()
        )
        self.ln_post_bias = nn.Parameter(
            state_dict[f"{prefix}ln_post.bias"].detach().float().clone()
        )
        self.proj = nn.Parameter(state_dict[f"{prefix}proj"].detach().float().clone())

        block_indices = sorted(
            {
                int(k.split("resblocks.")[1].split(".")[0])
                for k in state_dict
                if k.startswith(f"{prefix}transformer.resblocks.")
            }
        )
        if not block_indices:
            raise ValueError("No visual transformer.resblocks found in CLIP state_dict")
        self.blocks = nn.ModuleList()
        for bi in block_indices:
            bp = f"{prefix}transformer.resblocks.{bi}."
            mlp_dim = int(state_dict[f"{bp}mlp.c_fc.weight"].shape[0])
            blk = _MinimalResidualAttentionBlock(self.width, self.num_heads, mlp_dim)
            with torch.no_grad():
                blk.in_proj_weight.copy_(state_dict[f"{bp}attn.in_proj_weight"].detach().float())
                blk.in_proj_bias.copy_(state_dict[f"{bp}attn.in_proj_bias"].detach().float())
                blk.out_proj_weight.copy_(state_dict[f"{bp}attn.out_proj.weight"].detach().float())
                blk.out_proj_bias.copy_(state_dict[f"{bp}attn.out_proj.bias"].detach().float())
                blk.ln_1_weight.copy_(state_dict[f"{bp}ln_1.weight"].detach().float())
                blk.ln_1_bias.copy_(state_dict[f"{bp}ln_1.bias"].detach().float())
                blk.c_fc_weight.copy_(state_dict[f"{bp}mlp.c_fc.weight"].detach().float())
                blk.c_fc_bias.copy_(state_dict[f"{bp}mlp.c_fc.bias"].detach().float())
                blk.c_proj_weight.copy_(state_dict[f"{bp}mlp.c_proj.weight"].detach().float())
                blk.c_proj_bias.copy_(state_dict[f"{bp}mlp.c_proj.bias"].detach().float())
                blk.ln_2_weight.copy_(state_dict[f"{bp}ln_2.weight"].detach().float())
                blk.ln_2_bias.copy_(state_dict[f"{bp}ln_2.bias"].detach().float())
            self.blocks.append(blk)

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward_cls_and_2816(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cls_proj [B, 512], concat_feat [B, 2816])`` in float32."""
        x = x.float()
        b = x.shape[0]
        x = F.conv2d(x, self.conv1_weight, bias=None, stride=self.patch_size)
        x = x.reshape(b, self.width, -1).permute(0, 2, 1)  # [B, 196, 768]
        cls_tok = self.class_embedding.view(1, 1, self.width).expand(b, 1, self.width)
        x = torch.cat([cls_tok, x], dim=1)  # [B, 197, 768]
        x = x + self.positional_embedding.unsqueeze(0)
        x = F.layer_norm(x, (self.width,), self.ln_pre_weight, self.ln_pre_bias, eps=1e-5)

        x = x.permute(1, 0, 2)  # [197, B, 768]
        for blk in self.blocks:
            x = blk(x)
        x = x.permute(1, 0, 2)  # [B, 197, 768]

        x_post = F.layer_norm(x, (self.width,), self.ln_post_weight, self.ln_post_bias, eps=1e-5)
        cls_proj = x_post[:, 0, :] @ self.proj  # [B, 512]

        patches = x_post[:, 1:, :].reshape(b, self.grid_size, self.grid_size, self.width)
        band_top = patches[:, 0:5, :, :].mean(dim=(1, 2))    # rows 0-4
        band_mid = patches[:, 5:10, :, :].mean(dim=(1, 2))   # rows 5-9
        band_bot = patches[:, 10:14, :, :].mean(dim=(1, 2))  # rows 10-13

        seg_cls = F.normalize(cls_proj, p=2, dim=-1, eps=1e-12)
        seg_top = F.normalize(band_top, p=2, dim=-1, eps=1e-12)
        seg_mid = F.normalize(band_mid, p=2, dim=-1, eps=1e-12)
        seg_bot = F.normalize(band_bot, p=2, dim=-1, eps=1e-12)
        feat_2816 = torch.cat([seg_cls, seg_top, seg_mid, seg_bot], dim=-1)
        return cls_proj, feat_2816


def _node_attr_value(node, name: str):
    if name not in node.attributeNames():
        return None
    kind = node.kindOf(name)
    return getattr(node, kind)(name)


def _patch_clip_jit_to_cpu_float32(jit_model: torch.jit.ScriptModule) -> torch.jit.ScriptModule:
    """Patch traced cuda/fp16 constants in OpenAI CLIP TorchScript graphs to CPU float32."""
    device_holder = torch.jit.trace(
        lambda: torch.ones([]).to(torch.device("cpu")), example_inputs=[]
    )
    device_node = [
        n for n in device_holder.graph.findAllNodes("prim::Constant") if "Device" in repr(n)
    ][-1]

    def _patch_device(module) -> None:
        try:
            graphs = [module.graph] if hasattr(module, "graph") else []
        except RuntimeError:
            graphs = []
        if hasattr(module, "forward1"):
            graphs.append(module.forward1.graph)
        for graph in graphs:
            for node in graph.findAllNodes("prim::Constant"):
                val = _node_attr_value(node, "value")
                if val is not None and str(val).startswith("cuda"):
                    node.copyAttributes(device_node)

    jit_model.apply(_patch_device)
    for sub in (jit_model.encode_image, jit_model.encode_text):
        _patch_device(sub)

    float_holder = torch.jit.trace(lambda: torch.ones([]).float(), example_inputs=[])
    float_input = list(float_holder.graph.findNode("aten::to").inputs())[1]
    float_node = float_input.node()

    def _patch_float(module) -> None:
        try:
            graphs = [module.graph] if hasattr(module, "graph") else []
        except RuntimeError:
            graphs = []
        if hasattr(module, "forward1"):
            graphs.append(module.forward1.graph)
        for graph in graphs:
            for node in graph.findAllNodes("aten::to"):
                inputs = list(node.inputs())
                for i in (1, 2):
                    if i < len(inputs):
                        n = inputs[i].node()
                        if _node_attr_value(n, "value") == 5:
                            n.copyAttributes(float_node)

    jit_model.apply(_patch_float)
    for sub in (jit_model.encode_image, jit_model.encode_text):
        _patch_float(sub)

    jit_model.to(device="cpu", dtype=torch.float32)
    jit_model.eval()
    return jit_model


def load_minimal_vit_and_verify_parity(
    clip_checkpoint: Path,
    *,
    seed: int = 0,
    min_cosine: float = CLIP_PARITY_MIN_COSINE,
) -> Tuple[MinimalClipViTB16, dict]:
    """Load CLIP ViT-B/16 TorchScript checkpoint, build minimal ViT, and verify CPU float32 parity."""
    resolved = Path(clip_checkpoint).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"CLIP checkpoint not found: {resolved}")

    jit_model = torch.jit.load(str(resolved), map_location="cpu")
    sd = jit_model.state_dict()
    minimal_vit = MinimalClipViTB16(sd).cpu().float().eval()
    jit_model = _patch_clip_jit_to_cpu_float32(jit_model)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    dummy = torch.randn(4, 3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE, generator=gen, dtype=torch.float32)

    with torch.no_grad():
        ref_cls = jit_model.encode_image(dummy).cpu().float()
        got_cls, got_2816 = minimal_vit.forward_cls_and_2816(dummy)

    if got_2816.shape != (4, FEATURE_DIM):
        raise RuntimeError(f"Expected 2816-d feature, got {tuple(got_2816.shape)}")
    cos = F.cosine_similarity(ref_cls, got_cls, dim=-1)
    min_c = float(cos.min().item())
    mean_c = float(cos.mean().item())
    per_sample = [float(v) for v in cos.tolist()]
    if min_c < float(min_cosine):
        raise RuntimeError(
            f"Minimal CLIP ViT-B/16 forward parity check FAILED: "
            f"min_cosine={min_c:.8f} < required {min_cosine:.6f} (per_sample={per_sample})"
        )
    parity_info = {
        "seed": int(seed),
        "threshold": float(min_cosine),
        "min_cosine": min_c,
        "mean_cosine": mean_c,
        "per_sample_cosine": per_sample,
        "passed": True,
    }
    return minimal_vit, parity_info


class _ImageListDataset(Dataset):
    def __init__(self, image_dir: Path, file_paths: Sequence[str]):
        self.image_dir = Path(image_dir)
        self.file_paths = list(file_paths)
        self.transform = build_clip_eval_transform()

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[int, torch.Tensor]:
        rel = self.file_paths[idx]
        full = self.image_dir / rel
        with Image.open(full) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        return idx, tensor


@torch.no_grad()
def extract_clip_features(
    minimal_vit: MinimalClipViTB16,
    image_dir: Path,
    file_paths: Sequence[str],
    *,
    batch_size: int = 128,
    num_workers: int = 4,
    device: torch.device,
) -> np.ndarray:
    """Extract [N, 2816] float32 features on ``device`` without mixed precision."""
    ds = _ImageListDataset(image_dir, file_paths)
    loader = DataLoader(
        ds,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=max(0, int(num_workers)),
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    model = minimal_vit.to(device=device, dtype=torch.float32).eval()
    feats = np.empty((len(file_paths), FEATURE_DIM), dtype=np.float32)
    for idxs, imgs in loader:
        imgs = imgs.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))
        _, f2816 = model.forward_cls_and_2816(imgs)
        feats[idxs.numpy()] = f2816.cpu().numpy()
    return feats


# ---------------------------------------------------------------------------
# 2. Image-level attribute label aggregation
# ---------------------------------------------------------------------------


def aggregate_image_labels(
    captions: Sequence[str],
) -> Tuple[Dict[str, Optional[str]], List[Dict[str, int]]]:
    """Parse all captions of an image and aggregate per-image labels for ``PROBE_SLOTS``.

    Rules:
      - ``no_bag`` is treated as missing (``None``) per caption before aggregation.
      - ``hat`` is excluded from ``PROBE_SLOTS`` (not trained, not evaluated).
      - If captions provide exactly 1 distinct non-missing value for a slot -> use it.
      - If captions conflict (>= 2 distinct non-missing values) -> ``None`` (excluded).
      - If no caption provides a value -> ``None`` (missing).
    """
    per_caption_parsed = [parse_caption_attributes(cap) for cap in captions]
    per_caption_encoded = [encode_attributes_to_indices(p) for p in per_caption_parsed]

    img_labels: Dict[str, Optional[str]] = {}
    for slot in PROBE_SLOTS:
        vals = set()
        for parsed in per_caption_parsed:
            v = parsed.get(slot)
            if slot == "bag" and v == "no_bag":
                v = None
            if v is not None:
                vals.add(v)
        img_labels[slot] = next(iter(vals)) if len(vals) == 1 else None
    return img_labels, per_caption_encoded


def load_annotation_records(
    anno_path: Path,
    *,
    limit_images: Optional[int] = None,
    seed: int = 0,
) -> List[dict]:
    """Load annotation JSON into deterministic image records with parsed labels."""
    raw = json.loads(Path(anno_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Annotation file must be a JSON list: {anno_path}")

    records: List[dict] = []
    seen_fp = set()
    for row in raw:
        fp = normalize_rel_path(row["file_path"])
        if fp in seen_fp:
            raise ValueError(f"Duplicate file_path in annotation {anno_path}: {fp}")
        seen_fp.add(fp)
        captions = list(row["captions"])
        labels, cap_encoded = aggregate_image_labels(captions)
        records.append(
            {
                "id": int(row["id"]),
                "cam_id": int(row.get("cam_id", 1)),
                "file_path": fp,
                "source": extract_source(fp),
                "captions": captions,
                "labels": labels,
                "caption_encoded": cap_encoded,
            }
        )

    # Sort deterministically by file_path before optional smoke limiting
    records.sort(key=lambda r: r["file_path"])
    if limit_images is not None:
        lim = int(limit_images)
        if lim <= 0:
            raise ValueError(f"--limit_images must be positive, got {lim}")
        if lim < len(records):
            # Deterministic person-grouped, source-interleaved sampling for smoke runs
            by_person: Dict[int, List[dict]] = defaultdict(list)
            for rec in records:
                by_person[rec["id"]].append(rec)
            by_source_persons: Dict[str, List[int]] = defaultdict(list)
            for pid in sorted(by_person.keys()):
                src = by_person[pid][0]["source"]
                by_source_persons[src].append(pid)
            rng = random.Random(int(seed))
            queues = []
            for src in sorted(by_source_persons.keys()):
                pids = list(by_source_persons[src])
                rng.shuffle(pids)
                queues.append(pids)
            selected: List[dict] = []
            while len(selected) < lim and any(queues):
                for q in queues:
                    if not q or len(selected) >= lim:
                        continue
                    pid = q.pop(0)
                    for rec in by_person[pid]:
                        if len(selected) < lim:
                            selected.append(rec)
            selected.sort(key=lambda r: r["file_path"])
            records = selected
    return records


def summarize_label_counts(records: Sequence[dict]) -> Dict[str, int]:
    counts = {slot: 0 for slot in PROBE_SLOTS}
    for rec in records:
        for slot in PROBE_SLOTS:
            if rec["labels"][slot] is not None:
                counts[slot] += 1
    return counts


# ---------------------------------------------------------------------------
# 3. Person-grouped source-stratified folds & float64 L-BFGS multinomial probe
# ---------------------------------------------------------------------------


def assign_person_grouped_stratified_folds(
    records: Sequence[dict],
    *,
    n_folds: int = N_FOLDS,
    seed: int = 0,
) -> Tuple[Dict[int, int], List[dict]]:
    """Assign each unique person_id to exactly one fold, stratified by source."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    person_source: Dict[int, str] = {}
    for rec in sorted(records, key=lambda r: (r["id"], r["file_path"])):
        pid = int(rec["id"])
        if pid not in person_source:
            person_source[pid] = rec["source"]

    by_source: Dict[str, List[int]] = defaultdict(list)
    for pid, src in sorted(person_source.items()):
        by_source[src].append(pid)

    rng = random.Random(int(seed))
    person_to_fold: Dict[int, int] = {}
    cursor = 0
    for src in sorted(by_source.keys()):
        pids = list(by_source[src])
        rng.shuffle(pids)
        for pid in pids:
            person_to_fold[pid] = cursor % n_folds
            cursor += 1

    fold_summary: List[dict] = []
    for k in range(n_folds):
        fold_pids = [pid for pid, fk in person_to_fold.items() if fk == k]
        src_cnt = Counter(person_source[pid] for pid in fold_pids)
        fold_summary.append(
            {
                "fold": k,
                "num_persons": len(fold_pids),
                "persons_by_source": dict(sorted(src_cnt.items())),
            }
        )
    return person_to_fold, fold_summary


def fit_multinomial_logreg_lbfgs(
    X: np.ndarray,
    y: np.ndarray,
    *,
    num_classes: int,
    l2: float,
    maxiter: int = 500,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Train deterministic float64 class-balanced multinomial logistic regression via LBFGS."""
    X64 = np.asarray(X, dtype=np.float64)
    y_int = np.asarray(y, dtype=np.int64)
    n_samples, n_features = X64.shape
    active_classes = sorted({int(v) for v in y_int.tolist()})
    k_active = len(active_classes)

    if n_samples == 0 or k_active == 0:
        return (
            np.zeros((0, n_features), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            [],
        )
    if k_active == 1:
        return (
            np.zeros((1, n_features), dtype=np.float64),
            np.zeros((1,), dtype=np.float64),
            active_classes,
        )

    cls_to_local = {c: idx for idx, c in enumerate(active_classes)}
    y_local = np.array([cls_to_local[int(v)] for v in y_int], dtype=np.int64)
    counts = np.bincount(y_local, minlength=k_active).astype(np.float64)
    # Inverse-frequency class-balanced weights normalized so sum(w) == 1.0
    sample_weights = 1.0 / (float(k_active) * counts[y_local])
    l2_f = float(l2)

    X_t = torch.from_numpy(np.ascontiguousarray(X64))
    y_t = torch.from_numpy(y_local)
    w_t = torch.from_numpy(sample_weights)
    row_t = torch.arange(n_samples, dtype=torch.long)

    W = torch.zeros((k_active, n_features), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((k_active,), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [W, b],
        lr=1.0,
        max_iter=int(maxiter),
        tolerance_grad=1e-8,
        tolerance_change=1e-12,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        logits = torch.matmul(X_t, W.t()) + b.unsqueeze(0)
        log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        loss = -torch.sum(w_t * log_probs[row_t, y_t]) + 0.5 * l2_f * torch.sum(W * W)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return W.detach().cpu().numpy().copy(), b.detach().cpu().numpy().copy(), active_classes


def predict_proba_full(
    X: np.ndarray,
    W_active: np.ndarray,
    b_active: np.ndarray,
    active_classes: Sequence[int],
    num_classes: int,
) -> np.ndarray:
    """Predict full ``[N, num_classes]`` probabilities (unseen classes strictly 0.0)."""
    X64 = np.asarray(X, dtype=np.float64)
    n_samples = X64.shape[0]
    probs_full = np.zeros((n_samples, num_classes), dtype=np.float64)
    k_active = len(active_classes)
    if n_samples == 0 or k_active == 0:
        return probs_full
    if k_active == 1:
        probs_full[:, int(active_classes[0])] = 1.0
        return probs_full
    X_t = torch.from_numpy(np.ascontiguousarray(X64))
    W_t = torch.from_numpy(np.ascontiguousarray(W_active, dtype=np.float64))
    b_t = torch.from_numpy(np.ascontiguousarray(b_active, dtype=np.float64))
    logits = torch.matmul(X_t, W_t.t()) + b_t.unsqueeze(0)
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    probs_active = torch.exp(log_probs).numpy()
    for local_idx, global_cls in enumerate(active_classes):
        probs_full[:, int(global_cls)] = probs_active[:, local_idx]
    return probs_full


def class_balanced_log_loss(y_true: np.ndarray, probs_full: np.ndarray) -> float:
    """Mean per-class negative log-likelihood over classes present in ``y_true``."""
    y_int = np.asarray(y_true, dtype=np.int64)
    present = sorted({int(v) for v in y_int.tolist()})
    if not present:
        return float("nan")
    per_class = []
    for c in present:
        mask = y_int == c
        p_c = np.clip(probs_full[mask, c], 1e-12, 1.0)
        per_class.append(float(np.mean(-np.log(p_c))))
    return float(np.mean(per_class))


def train_oof_and_full_slot_probe(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    fold_ids_fit: np.ndarray,
    person_ids_fit: np.ndarray,
    X_dev: np.ndarray,
    *,
    num_classes: int,
    l2_grid: Sequence[float] = L2_GRID,
    val_fold: int = L2_VAL_FOLD,
    n_folds: int = N_FOLDS,
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, float], List[dict]]:
    """Select L2 on inner 80/20 person split inside fit, compute 5-fold OOF on fit, and predict dev-tune."""
    labeled_mask = y_fit >= 0
    inner_tr_mask = labeled_mask & (fold_ids_fit != val_fold)
    inner_va_mask = labeled_mask & (fold_ids_fit == val_fold)

    # Assert strict person separation for L2 selection
    tr_pids_l2 = set(int(p) for p in person_ids_fit[inner_tr_mask].tolist())
    va_pids_l2 = set(int(p) for p in person_ids_fit[inner_va_mask].tolist())
    if tr_pids_l2 & va_pids_l2:
        raise RuntimeError("Person leakage detected between inner train and val splits for L2 selection")

    l2_scores: Dict[str, float] = {}
    best_l2 = float(l2_grid[0])
    best_loss = float("inf")
    for l2_val in l2_grid:
        l2_f = float(l2_val)
        if not np.any(inner_tr_mask) or not np.any(inner_va_mask):
            l2_scores[f"{l2_f:g}"] = float("nan")
            continue
        W, b, act = fit_multinomial_logreg_lbfgs(
            X_fit[inner_tr_mask], y_fit[inner_tr_mask], num_classes=num_classes, l2=l2_f
        )
        p_val = predict_proba_full(X_fit[inner_va_mask], W, b, act, num_classes=num_classes)
        loss = class_balanced_log_loss(y_fit[inner_va_mask], p_val)
        l2_scores[f"{l2_f:g}"] = round(loss, 8)
        if np.isfinite(loss) and loss < best_loss:
            best_loss = loss
            best_l2 = l2_f

    # Strict 5-fold out-of-fold predictions for ALL fit images
    oof_probs = np.zeros((X_fit.shape[0], num_classes), dtype=np.float64)
    fold_audit: List[dict] = []
    for k in range(n_folds):
        tr_mask = labeled_mask & (fold_ids_fit != k)
        pred_mask = fold_ids_fit == k
        tr_pids = set(int(p) for p in person_ids_fit[tr_mask].tolist())
        pred_pids = set(int(p) for p in person_ids_fit[pred_mask].tolist())
        if tr_pids & pred_pids:
            raise RuntimeError(f"Person leakage detected in OOF fold {k}")
        W_k, b_k, act_k = fit_multinomial_logreg_lbfgs(
            X_fit[tr_mask], y_fit[tr_mask], num_classes=num_classes, l2=best_l2
        )
        if np.any(pred_mask):
            oof_probs[pred_mask] = predict_proba_full(
                X_fit[pred_mask], W_k, b_k, act_k, num_classes=num_classes
            )
        fold_audit.append(
            {
                "fold": k,
                "train_labeled_images": int(np.sum(tr_mask)),
                "train_persons": len(tr_pids),
                "pred_images": int(np.sum(pred_mask)),
                "pred_persons": len(pred_pids),
                "person_overlap": 0,
            }
        )

    # Full-fit probe for dev-tune images
    W_full, b_full, act_full = fit_multinomial_logreg_lbfgs(
        X_fit[labeled_mask], y_fit[labeled_mask], num_classes=num_classes, l2=best_l2
    )
    dev_probs = predict_proba_full(X_dev, W_full, b_full, act_full, num_classes=num_classes)
    return oof_probs, dev_probs, best_l2, l2_scores, fold_audit


def build_source_onehot_features(
    fit_records: Sequence[dict],
    dev_records: Sequence[dict],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build source one-hot matrices using sorted source vocabulary observed in fit."""
    source_vocab = sorted({rec["source"] for rec in fit_records})
    src_to_idx = {s: i for i, s in enumerate(source_vocab)}
    X_fit = np.zeros((len(fit_records), len(source_vocab)), dtype=np.float64)
    for i, rec in enumerate(fit_records):
        X_fit[i, src_to_idx[rec["source"]]] = 1.0
    X_dev = np.zeros((len(dev_records), len(source_vocab)), dtype=np.float64)
    for i, rec in enumerate(dev_records):
        idx = src_to_idx.get(rec["source"])
        if idx is not None:
            X_dev[i, idx] = 1.0
    return X_fit, X_dev, source_vocab


# ---------------------------------------------------------------------------
# 4. Readability evaluation, person-level bootstrap CI, and verdict
# ---------------------------------------------------------------------------


def select_aerial_eval_classes(
    dev_records: Sequence[dict],
    *,
    min_count: int = MIN_AERIAL_EVAL_CLASS_COUNT,
) -> Dict[str, List[str]]:
    """Select classes with >= min_count labeled images in dev-tune aerial (cam_id=0)."""
    eval_classes: Dict[str, List[str]] = {}
    for slot in PROBE_SLOTS:
        cnt = Counter()
        for rec in dev_records:
            if int(rec["cam_id"]) != 0:
                continue
            val = rec["labels"][slot]
            if val is not None:
                cnt[val] += 1
        eval_classes[slot] = [c for c in SLOT_VOCAB[slot] if cnt[c] >= int(min_count)]
    return eval_classes


def _balanced_accuracy_from_arrays(
    y_true: np.ndarray,
    preds_all: np.ndarray,
    eval_indices: Sequence[int],
) -> Optional[float]:
    recalls = []
    for c_idx in eval_indices:
        mask = y_true == c_idx
        if np.any(mask):
            recalls.append(float(np.mean(preds_all[mask] == c_idx)))
    if not recalls:
        return None
    return float(np.mean(recalls))


def evaluate_slot_readability(
    y_true: np.ndarray,
    probs_full: np.ndarray,
    person_ids: np.ndarray,
    *,
    slot: str,
    eval_class_names: Sequence[str],
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> dict:
    """Evaluate balanced accuracy (argmax over ALL classes), chance level, diff, and person-bootstrap 95% CI."""
    vocab = SLOT_VOCAB[slot]
    eval_indices = [vocab.index(c) for c in eval_class_names]
    labeled_mask = y_true >= 0
    n_labeled = int(np.sum(labeled_mask))

    # Prediction MUST take argmax over ALL classes, never restricted to eval_class_names
    preds_all = np.argmax(probs_full, axis=1).astype(np.int64)

    class_counts = {
        c: int(np.sum(y_true == vocab.index(c))) for c in eval_class_names
    }
    if not eval_indices or n_labeled == 0:
        return {
            "n_labeled": n_labeled,
            "n_eval_classes": len(eval_indices),
            "eval_classes": list(eval_class_names),
            "eval_class_counts": class_counts,
            "balanced_accuracy": None,
            "chance_level": (1.0 / len(eval_indices)) if eval_indices else None,
            "diff": None,
            "diff_pp": None,
            "ci95_low": None,
            "ci95_high": None,
            "diff_ci95_low": None,
            "diff_ci95_high": None,
            "meets_15pp": False,
        }

    bal_acc = _balanced_accuracy_from_arrays(y_true, preds_all, eval_indices)
    chance = 1.0 / float(len(eval_indices))
    diff = (bal_acc - chance) if bal_acc is not None else None
    meets_15pp = (diff is not None) and (round(diff, 9) >= READABILITY_DIFF_THRESHOLD)

    # Person-clustered bootstrap over unique persons with labeled images in this view
    labeled_indices = np.nonzero(labeled_mask)[0]
    by_person: Dict[int, List[int]] = defaultdict(list)
    for idx in labeled_indices.tolist():
        by_person[int(person_ids[idx])].append(idx)
    sorted_pids = sorted(by_person.keys())
    n_persons = len(sorted_pids)
    person_y = [y_true[by_person[pid]] for pid in sorted_pids]
    person_p = [preds_all[by_person[pid]] for pid in sorted_pids]

    # Pre-compute per-person (hits, counts) vectors over eval_indices for fast exact bootstrap
    k_eval = len(eval_indices)
    p_hits = np.zeros((n_persons, k_eval), dtype=np.float64)
    p_cnts = np.zeros((n_persons, k_eval), dtype=np.float64)
    for pi in range(n_persons):
        yi = person_y[pi]
        pred_i = person_p[pi]
        for ci, c_idx in enumerate(eval_indices):
            m = yi == c_idx
            cnt_c = int(np.sum(m))
            if cnt_c > 0:
                p_cnts[pi, ci] = float(cnt_c)
                p_hits[pi, ci] = float(np.sum(pred_i[m] == c_idx))

    rng = np.random.default_rng(int(seed))
    boot_vals = []
    if n_persons > 0 and n_bootstrap > 0:
        draw = rng.integers(0, n_persons, size=(int(n_bootstrap), n_persons))
        for b_idx in range(int(n_bootstrap)):
            chosen = draw[b_idx]
            tot_cnt = p_cnts[chosen].sum(axis=0)
            tot_hit = p_hits[chosen].sum(axis=0)
            valid_c = tot_cnt > 0.0
            if np.any(valid_c):
                boot_vals.append(float(np.mean(tot_hit[valid_c] / tot_cnt[valid_c])))

    if boot_vals:
        ci_low = float(np.percentile(boot_vals, 2.5))
        ci_high = float(np.percentile(boot_vals, 97.5))
        diff_ci_low = ci_low - chance
        diff_ci_high = ci_high - chance
    else:
        ci_low = ci_high = diff_ci_low = diff_ci_high = None

    return {
        "n_labeled": n_labeled,
        "n_eval_classes": len(eval_indices),
        "eval_classes": list(eval_class_names),
        "eval_class_counts": class_counts,
        "balanced_accuracy": round(bal_acc, 6) if bal_acc is not None else None,
        "chance_level": round(chance, 6),
        "diff": round(diff, 6) if diff is not None else None,
        "diff_pp": round(100.0 * diff, 4) if diff is not None else None,
        "ci95_low": round(ci_low, 6) if ci_low is not None else None,
        "ci95_high": round(ci_high, 6) if ci_high is not None else None,
        "diff_ci95_low": round(diff_ci_low, 6) if diff_ci_low is not None else None,
        "diff_ci95_high": round(diff_ci_high, 6) if diff_ci_high is not None else None,
        "meets_15pp": bool(meets_15pp),
    }


def determine_readability_verdict(aerial_slot_results: Dict[str, dict]) -> Tuple[str, int]:
    """Apply fixed readability decision rule on dev-tune aerial only."""
    n_pass = sum(
        1 for slot in PROBE_SLOTS if bool(aerial_slot_results.get(slot, {}).get("meets_15pp", False))
    )
    if n_pass >= 3:
        return "pass", n_pass
    if n_pass == 2:
        return "borderline", n_pass
    return "fail", n_pass


def _evaluate_split_all_views(
    records: Sequence[dict],
    clip_probs_by_slot: Dict[str, np.ndarray],
    src_probs_by_slot: Dict[str, np.ndarray],
    eval_classes: Dict[str, List[str]],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> Dict[str, Dict[str, dict]]:
    cam_ids = np.array([int(r["cam_id"]) for r in records], dtype=np.int64)
    person_ids = np.array([int(r["id"]) for r in records], dtype=np.int64)
    view_masks = {
        "aerial": cam_ids == 0,
        "ground": cam_ids == 1,
        "all": np.ones(len(records), dtype=bool),
    }

    out: Dict[str, Dict[str, dict]] = {}
    for v_idx, (view_name, mask) in enumerate(view_masks.items()):
        view_res: Dict[str, dict] = {}
        for s_idx, slot in enumerate(PROBE_SLOTS):
            vocab = SLOT_VOCAB[slot]
            y_all = np.array(
                [vocab.index(r["labels"][slot]) if r["labels"][slot] is not None else -1 for r in records],
                dtype=np.int64,
            )
            boot_seed = int(seed) * 1009 + v_idx * 97 + s_idx * 13
            clip_m = evaluate_slot_readability(
                y_all[mask],
                clip_probs_by_slot[slot][mask],
                person_ids[mask],
                slot=slot,
                eval_class_names=eval_classes[slot],
                n_bootstrap=n_bootstrap,
                seed=boot_seed,
            )
            src_m = evaluate_slot_readability(
                y_all[mask],
                src_probs_by_slot[slot][mask],
                person_ids[mask],
                slot=slot,
                eval_class_names=eval_classes[slot],
                n_bootstrap=n_bootstrap,
                seed=boot_seed,
            )
            merged = dict(clip_m)
            merged["source_only_balanced_accuracy"] = src_m["balanced_accuracy"]
            merged["source_only_diff"] = src_m["diff"]
            merged["source_only_diff_pp"] = src_m["diff_pp"]
            merged["source_only_ci95_low"] = src_m["ci95_low"]
            merged["source_only_ci95_high"] = src_m["ci95_high"]
            view_res[slot] = merged
        out[view_name] = view_res
    return out


# ---------------------------------------------------------------------------
# 5. Deterministic attribute table serialization & pipeline orchestration
# ---------------------------------------------------------------------------


def build_attribute_table_payload(
    records: Sequence[dict],
    probs_by_slot: Dict[str, np.ndarray],
    *,
    split_name: str,
    smoke: bool,
    seed: int,
    limit_images: Optional[int],
) -> dict:
    """Build deterministic JSON payload compatible with ``AttributeLookupTable.from_file``."""
    text_slots_raw: Dict[str, Dict[str, int]] = {}
    image_probs_raw: Dict[str, Dict[str, List[float]]] = {}

    for i, rec in enumerate(records):
        fp = rec["file_path"]
        for cap_idx, enc in enumerate(rec["caption_encoded"]):
            key = f"{fp}::{cap_idx}"
            text_slots_raw[key] = {slot: int(enc[slot]) for slot in SLOT_NAMES}

        slot_probs: Dict[str, List[float]] = {}
        for slot in SLOT_NAMES:
            if slot == "hat":
                slot_probs[slot] = [0.5, 0.5]
            else:
                vec = probs_by_slot[slot][i]
                rounded = [round(float(np.clip(v, 0.0, 1.0)), 6) for v in vec.tolist()]
                if slot == "bag":
                    no_bag_idx = SLOT_VOCAB["bag"].index("no_bag")
                    rounded[no_bag_idx] = 0.0
                slot_probs[slot] = rounded
        image_probs_raw[fp] = slot_probs

    return {
        "meta": {
            "split": split_name,
            "smoke": bool(smoke),
            "seed": int(seed),
            "limit_images": int(limit_images) if limit_images is not None else None,
            "slot_vocab": {slot: list(SLOT_VOCAB[slot]) for slot in SLOT_NAMES},
            "num_images": len(records),
            "num_captions": len(text_slots_raw),
        },
        "text_slots": dict(sorted(text_slots_raw.items())),
        "image_probs": dict(sorted(image_probs_raw.items())),
    }


def write_readability_csv(path: Path, readability: dict) -> None:
    fieldnames = [
        "split",
        "reference_only",
        "view",
        "slot",
        "n_labeled",
        "n_eval_classes",
        "eval_classes",
        "eval_class_counts",
        "balanced_accuracy",
        "chance_level",
        "diff",
        "diff_pp",
        "ci95_low",
        "ci95_high",
        "meets_15pp",
        "source_only_balanced_accuracy",
        "source_only_diff",
        "source_only_diff_pp",
        "source_only_ci95_low",
        "source_only_ci95_high",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for split_key, split_label, ref_only in (
            ("dev_tune", "dev_tune", False),
            ("fit_oof_reference", "fit_oof", True),
        ):
            block = readability[split_key]
            for view_name in ("aerial", "ground", "all"):
                for slot in PROBE_SLOTS:
                    m = block[view_name][slot]
                    writer.writerow(
                        {
                            "split": split_label,
                            "reference_only": str(ref_only).lower(),
                            "view": view_name,
                            "slot": slot,
                            "n_labeled": m["n_labeled"],
                            "n_eval_classes": m["n_eval_classes"],
                            "eval_classes": "|".join(m["eval_classes"]),
                            "eval_class_counts": json.dumps(
                                m["eval_class_counts"], sort_keys=True
                            ),
                            "balanced_accuracy": "" if m["balanced_accuracy"] is None else f"{m['balanced_accuracy']:.6f}",
                            "chance_level": "" if m["chance_level"] is None else f"{m['chance_level']:.6f}",
                            "diff": "" if m["diff"] is None else f"{m['diff']:.6f}",
                            "diff_pp": "" if m["diff_pp"] is None else f"{m['diff_pp']:.4f}",
                            "ci95_low": "" if m["ci95_low"] is None else f"{m['ci95_low']:.6f}",
                            "ci95_high": "" if m["ci95_high"] is None else f"{m['ci95_high']:.6f}",
                            "meets_15pp": str(m["meets_15pp"]).lower(),
                            "source_only_balanced_accuracy": (
                                "" if m["source_only_balanced_accuracy"] is None else f"{m['source_only_balanced_accuracy']:.6f}"
                            ),
                            "source_only_diff": (
                                "" if m["source_only_diff"] is None else f"{m['source_only_diff']:.6f}"
                            ),
                            "source_only_diff_pp": (
                                "" if m["source_only_diff_pp"] is None else f"{m['source_only_diff_pp']:.4f}"
                            ),
                            "source_only_ci95_low": (
                                "" if m["source_only_ci95_low"] is None else f"{m['source_only_ci95_low']:.6f}"
                            ),
                            "source_only_ci95_high": (
                                "" if m["source_only_ci95_high"] is None else f"{m['source_only_ci95_high']:.6f}"
                            ),
                        }
                    )


def run_probe_pipeline(
    *,
    fit_records: Sequence[dict],
    dev_records: Sequence[dict],
    X_fit: np.ndarray,
    X_dev: np.ndarray,
    out_dir: Path,
    seed: int,
    smoke: bool,
    limit_images: Optional[int],
    command: Sequence[str],
    input_sha256: Dict[str, str],
    clip_parity: Optional[dict],
    n_bootstrap: int = N_BOOTSTRAP,
    min_eval_class_count: int = MIN_AERIAL_EVAL_CLASS_COUNT,
) -> dict:
    """Core probe training, evaluation, and deterministic artifact writing."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is non-empty (refusing to overwrite): {out_dir}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    person_to_fold, fold_summary = assign_person_grouped_stratified_folds(
        fit_records, n_folds=N_FOLDS, seed=seed
    )
    fold_ids_fit = np.array([person_to_fold[int(r["id"])] for r in fit_records], dtype=np.int64)
    person_ids_fit = np.array([int(r["id"]) for r in fit_records], dtype=np.int64)

    X_fit_src, X_dev_src, source_vocab = build_source_onehot_features(fit_records, dev_records)

    clip_oof_probs: Dict[str, np.ndarray] = {}
    clip_dev_probs: Dict[str, np.ndarray] = {}
    clip_selected_l2: Dict[str, float] = {}
    clip_l2_losses: Dict[str, Dict[str, float]] = {}
    clip_fold_audits: Dict[str, List[dict]] = {}

    src_oof_probs: Dict[str, np.ndarray] = {}
    src_dev_probs: Dict[str, np.ndarray] = {}
    src_selected_l2: Dict[str, float] = {}
    src_l2_losses: Dict[str, Dict[str, float]] = {}

    X_fit64 = np.asarray(X_fit, dtype=np.float64)
    X_dev64 = np.asarray(X_dev, dtype=np.float64)

    for slot in PROBE_SLOTS:
        vocab = SLOT_VOCAB[slot]
        num_cls = len(vocab)
        y_fit = np.array(
            [vocab.index(r["labels"][slot]) if r["labels"][slot] is not None else -1 for r in fit_records],
            dtype=np.int64,
        )
        oof_p, dev_p, best_l2, l2_map, f_audit = train_oof_and_full_slot_probe(
            X_fit64,
            y_fit,
            fold_ids_fit,
            person_ids_fit,
            X_dev64,
            num_classes=num_cls,
            l2_grid=L2_GRID,
            val_fold=L2_VAL_FOLD,
            n_folds=N_FOLDS,
        )
        clip_oof_probs[slot] = oof_p
        clip_dev_probs[slot] = dev_p
        clip_selected_l2[slot] = best_l2
        clip_l2_losses[slot] = l2_map
        clip_fold_audits[slot] = f_audit

        s_oof, s_dev, s_l2, s_l2_map, _ = train_oof_and_full_slot_probe(
            X_fit_src,
            y_fit,
            fold_ids_fit,
            person_ids_fit,
            X_dev_src,
            num_classes=num_cls,
            l2_grid=L2_GRID,
            val_fold=L2_VAL_FOLD,
            n_folds=N_FOLDS,
        )
        src_oof_probs[slot] = s_oof
        src_dev_probs[slot] = s_dev
        src_selected_l2[slot] = s_l2
        src_l2_losses[slot] = s_l2_map

    eval_classes = select_aerial_eval_classes(dev_records, min_count=min_eval_class_count)
    dev_eval = _evaluate_split_all_views(
        dev_records,
        clip_dev_probs,
        src_dev_probs,
        eval_classes,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    fit_oof_eval = _evaluate_split_all_views(
        fit_records,
        clip_oof_probs,
        src_oof_probs,
        eval_classes,
        n_bootstrap=n_bootstrap,
        seed=seed + 100003,
    )
    verdict, n_pass_slots = determine_readability_verdict(dev_eval["aerial"])

    # Write attribute tables and immediately verify via AttributeLookupTable.from_file + validate_coverage
    fit_table_path = out_dir / "attr_table_fit.json"
    dev_table_path = out_dir / "attr_table_dev_tune.json"

    fit_payload = build_attribute_table_payload(
        fit_records,
        clip_oof_probs,
        split_name="fit",
        smoke=smoke,
        seed=seed,
        limit_images=limit_images,
    )
    dev_payload = build_attribute_table_payload(
        dev_records,
        clip_dev_probs,
        split_name="dev_tune",
        smoke=smoke,
        seed=seed,
        limit_images=limit_images,
    )
    fit_table_path.write_text(
        json.dumps(fit_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    dev_table_path.write_text(
        json.dumps(dev_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    loaded_fit = AttributeLookupTable.from_file(fit_table_path)
    loaded_fit.validate_coverage([r["file_path"] for r in fit_records])
    loaded_dev = AttributeLookupTable.from_file(dev_table_path)
    loaded_dev.validate_coverage([r["file_path"] for r in dev_records])

    readability = {
        "smoke": bool(smoke),
        "limit_images": int(limit_images) if limit_images is not None else None,
        "seed": int(seed),
        "verdict_scope": "dev_tune.aerial",
        "verdict": verdict,
        "n_slots_meeting_15pp": n_pass_slots,
        "verdict_rule": {
            "diff_threshold": READABILITY_DIFF_THRESHOLD,
            "pass_min_slots": 3,
            "borderline_slots": 2,
            "fail_max_slots": 1,
        },
        "eval_classes_min_aerial_count": int(min_eval_class_count),
        "eval_classes": eval_classes,
        "source_vocab": source_vocab,
        "label_counts": {
            "fit": summarize_label_counts(fit_records),
            "dev_tune": summarize_label_counts(dev_records),
        },
        "dev_tune": dev_eval,
        "fit_oof_reference": {
            "reference_only": True,
            "aerial": fit_oof_eval["aerial"],
            "ground": fit_oof_eval["ground"],
            "all": fit_oof_eval["all"],
        },
    }
    readability_json_path = out_dir / "readability.json"
    readability_csv_path = out_dir / "readability.csv"
    readability_json_path.write_text(
        json.dumps(readability, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_readability_csv(readability_csv_path, readability)

    output_sha256 = {
        "attr_table_fit.json": sha256_file(fit_table_path),
        "attr_table_dev_tune.json": sha256_file(dev_table_path),
        "readability.json": sha256_file(readability_json_path),
        "readability.csv": sha256_file(readability_csv_path),
    }

    run_info = {
        "script": "scripts/build_attribute_probe.py",
        "command": list(command),
        "git_commit": _git_commit(),
        "seed": int(seed),
        "smoke": bool(smoke),
        "limit_images": int(limit_images) if limit_images is not None else None,
        "input_sha256": dict(sorted(input_sha256.items())),
        "software_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scipy": importlib.metadata.version("scipy"),
            "pillow": PIL.__version__,
        },
        "feature_spec": {
            "backbone": "CLIP ViT-B/16 (frozen float32 minimal state_dict forward)",
            "resize": [CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE],
            "interpolation": "bicubic",
            "segments": ["cls_proj_512", "ln_post_rows_0_4_768", "ln_post_rows_5_9_768", "ln_post_rows_10_13_768"],
            "segment_l2_normalized": True,
            "feature_dim": FEATURE_DIM,
        },
        "clip_parity": clip_parity,
        "probe_spec": {
            "slots": list(PROBE_SLOTS),
            "solver": "torch.optim.LBFGS(float64, strong_wolfe)",
            "class_weight": "inverse_frequency_balanced",
            "l2_grid": list(L2_GRID),
            "l2_selection_split": f"fit_fold_{L2_VAL_FOLD}_20pct_person_grouped",
            "n_folds": N_FOLDS,
            "n_bootstrap": int(n_bootstrap),
        },
        "selected_l2": {
            "clip_probe": clip_selected_l2,
            "clip_probe_inner_val_balanced_logloss": clip_l2_losses,
            "source_only_probe": src_selected_l2,
            "source_only_inner_val_balanced_logloss": src_l2_losses,
        },
        "fold_person_counts": fold_summary,
        "oof_fold_audits": clip_fold_audits,
        "output_sha256": output_sha256,
    }
    run_info_path = out_dir / "run_info.json"
    run_info_path.write_text(
        json.dumps(run_info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "readability": readability,
        "run_info": run_info,
        "output_paths": {
            "attr_table_fit": str(fit_table_path),
            "attr_table_dev_tune": str(dev_table_path),
            "readability_json": str(readability_json_path),
            "readability_csv": str(readability_csv_path),
            "run_info_json": str(run_info_path),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build frozen CLIP ViT-B/16 linear attribute probes on fit and evaluate on dev-tune."
    )
    parser.add_argument("--fit_anno", type=Path, required=True, help="Path to fit annotation JSON.")
    parser.add_argument("--dev_tune_anno", type=Path, required=True, help="Path to dev-tune annotation JSON.")
    parser.add_argument("--image_dir", type=Path, required=True, help="Root directory containing dataset images.")
    parser.add_argument("--clip_checkpoint", type=Path, required=True, help="Path to OpenAI CLIP ViT-B-16.pt.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory (must not be non-empty).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for folds, sampling, and bootstrap.")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for CLIP image feature extraction.")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers for image loading.")
    parser.add_argument(
        "--limit_images",
        type=int,
        default=None,
        help="Smoke-test only: cap images per split; marks smoke=true in outputs.",
    )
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

    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Guard: strictly reject official test and dev-decide (as well as cross-split ID contamination)
    fit_sha, _ = check_annotation_file(
        args.fit_anno,
        role="train",
        eval_only=False,
        allow_test_sanity=False,
        allow_dev_decide=False,
        final_full_train=False,
        split_ids_path=args.split_ids,
    )
    dev_tune_sha, _ = check_annotation_file(
        args.dev_tune_anno,
        role="dev_tune",
        eval_only=False,
        allow_test_sanity=False,
        allow_dev_decide=False,
        final_full_train=False,
        split_ids_path=args.split_ids,
    )

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is non-empty (refusing to overwrite): {args.out_dir}"
        )

    split_ids_resolved = (
        Path(args.split_ids).expanduser().resolve()
        if args.split_ids is not None
        else DEFAULT_SPLIT_IDS_PATH.resolve()
    )
    clip_sha = sha256_file(args.clip_checkpoint)

    # Load minimal ViT-B/16 and run mandatory CPU float32 parity verification
    minimal_vit, clip_parity = load_minimal_vit_and_verify_parity(
        args.clip_checkpoint, seed=args.seed, min_cosine=CLIP_PARITY_MIN_COSINE
    )
    print(
        f"[CHECK] CLIP ViT-B/16 parity OK: min_cosine={clip_parity['min_cosine']:.8f} "
        f"mean_cosine={clip_parity['mean_cosine']:.8f} (>= {CLIP_PARITY_MIN_COSINE})"
    )

    smoke = args.limit_images is not None
    fit_records = load_annotation_records(
        args.fit_anno, limit_images=args.limit_images, seed=args.seed
    )
    dev_records = load_annotation_records(
        args.dev_tune_anno, limit_images=args.limit_images, seed=args.seed + 1
    )
    print(
        f"[DATA] fit_images={len(fit_records)}, dev_tune_images={len(dev_records)}, smoke={smoke}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[FEAT] Extracting 2816-d frozen float32 features on device={device}...")
    X_fit = extract_clip_features(
        minimal_vit,
        args.image_dir,
        [r["file_path"] for r in fit_records],
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    X_dev = extract_clip_features(
        minimal_vit,
        args.image_dir,
        [r["file_path"] for r in dev_records],
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )

    cmd_list = [sys.executable, str(Path(__file__).name)] + (
        list(argv) if argv is not None else sys.argv[1:]
    )
    result = run_probe_pipeline(
        fit_records=fit_records,
        dev_records=dev_records,
        X_fit=X_fit,
        X_dev=X_dev,
        out_dir=args.out_dir,
        seed=args.seed,
        smoke=smoke,
        limit_images=args.limit_images,
        command=cmd_list,
        input_sha256={
            "fit_anno": fit_sha,
            "dev_tune_anno": dev_tune_sha,
            "clip_checkpoint": clip_sha,
            "split_ids": sha256_file(split_ids_resolved),
        },
        clip_parity=clip_parity,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[DONE] Saved outputs to {args.out_dir} "
        f"(smoke={smoke}, verdict={result['readability']['verdict']}, elapsed={elapsed:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
