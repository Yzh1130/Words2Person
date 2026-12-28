import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from experiment import (
    ExperimentArchive,
    ExperimentDirectoryConflict,
    METRICS_HEADER,
    add_file_handler,
    prepare_experiment_directory,
    resolve_experiment_directory,
)
from misc.utils import get_rank, get_world_size
from misc.build import load_checkpoint, cosine_scheduler, build_optimizer
from misc.data import build_pedes_data
from misc.eval import evaluate_and_export, metric_eval, similarity_dump_context, test_tse, test
from misc.pair_margin import (
    AttributeLookupTable,
    AttributeTableValidationError,
    IMAGE_PROB_MARGIN_MODES,
    VALID_MARGIN_MODES,
)
from misc.split_guard import (
    DEV_DECIDE_ANNO_SHA256,
    OFFICIAL_TEST_ANNO_SHA256,
    DevDecideGuardError,
    SplitIDGuardError,
    annotation_has_dev_decide_ids,
    current_git_commit,
    extract_checkpoint_locked_metadata,
    load_split_ids,
    sha256_file,
    validate_locked_config,
)
from misc.utils import parse_config, init_distributed_mode, set_seed, is_master, is_using_distributed, \
    AverageMeter
from options import get_args
# from eva_clip import create_model_and_transforms
from text_utils.logger import setup_logger


CSLS_CONFIG_DEFAULTS = {
    "csls": False,
    "csls_k": 10,
    "csls_mode": "query",
}

REVISION_CONFIG_DEFAULTS = {
    "itc_block_size": 0,
    "allow_unverified_multiproc": False,
    "eval_router_mode": "gumbel",
    "eval_seed": None,
    "save_last": False,
    "debug_max_iters": 0,
}

DIAG_CONFIG_DEFAULTS = {
    "margin_mode": "A0",
    "margin_strength": 0.0,
    "margin_max": 0.0,
    "margin_attr_table": None,
    "margin_shuffle_seed": 0,
    "eval_save_sim": True,
    "save_best": True,
}


def build_parser():
    parser = argparse.ArgumentParser(description="TAG-PR training")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="configuration file path (default: config/config.yaml)",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="experiment name (default: None)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="experiment output root (default: config model.saved_path)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="override data.batch_size (default: config value)",
    )
    parser.add_argument(
        "--test_batch_size",
        type=int,
        default=None,
        help="override data.test_batch_size (default: config value)",
    )
    parser.add_argument(
        "--input_resolution",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=None,
        help="override experiment.input_resolution as height width (default: config value)",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        choices=("ViT-B/16", "ViT-L/14"),
        default=None,
        help="override model.backbone (default: config value)",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="override schedule.epoch (default: config value)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="override misc.seed (default: config value)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="override schedule.lr (default: config value)",
    )
    parser.add_argument(
        "--grad_checkpoint",
        action="store_true",
        help="enable activation checkpointing (default: config value)",
    )
    parser.add_argument(
        "--no_grad_checkpoint",
        action="store_true",
        help="disable activation checkpointing (overrides config and --grad_checkpoint)",
    )
    parser.add_argument(
        "--use_bridge",
        action="store_true",
        help="enable cross-view bridge image loading (default: config value)",
    )
    parser.add_argument(
        "--no_use_bridge",
        action="store_true",
        help="disable cross-view bridge image loading (overrides config and --use_bridge)",
    )
    parser.add_argument(
        "--bridge_cv_ratio",
        type=float,
        default=None,
        help="override experiment.bridge_cv_ratio (default: config value)",
    )
    parser.add_argument(
        "--bridge_tg_ratio",
        type=float,
        default=None,
        help="override experiment.bridge_tg_ratio (default: config value)",
    )
    parser.add_argument(
        "--dhn_margin",
        type=float,
        default=None,
        help="override experiment.dhn_margin (default: config value)",
    )
    parser.add_argument(
        "--sdm_ratio",
        type=float,
        default=None,
        help="override experiment.sdm_ratio (default: config value)",
    )
    parser.add_argument(
        "--tal_ratio",
        type=float,
        default=None,
        help="override experiment.tal_ratio (default: config value)",
    )
    parser.add_argument(
        "--tal_margin",
        type=float,
        default=None,
        help="override experiment.tal_margin (default: config value)",
    )
    parser.add_argument(
        "--tal_tau",
        type=float,
        default=None,
        help="override experiment.tal_tau (default: config value)",
    )
    parser.add_argument(
        "--nrw_mode",
        choices=("off", "view_norm", "global_norm", "fixed"),
        default=None,
        help="override experiment.nrw_mode (default: config value)",
    )
    parser.add_argument(
        "--nrw_alpha",
        type=float,
        default=None,
        help="override experiment.nrw_alpha (default: config value)",
    )
    parser.add_argument(
        "--nrw_min_weight",
        type=float,
        default=None,
        help="override experiment.nrw_min_weight (default: config value)",
    )
    parser.add_argument(
        "--nrw_warmup_epochs",
        type=int,
        default=None,
        help="override experiment.nrw_warmup_epochs (default: config value)",
    )
    parser.add_argument(
        "--nrw_ema",
        type=float,
        default=None,
        help="override experiment.nrw_ema (default: config value)",
    )
    parser.add_argument(
        "--nrw_fixed_aerial",
        type=float,
        default=None,
        help="override experiment.nrw_fixed_aerial (default: config value)",
    )
    parser.add_argument(
        "--view_ratio",
        type=float,
        default=None,
        help="override experiment.view_ratio (default: config value)",
    )
    parser.add_argument(
        "--ortho_ratio",
        type=float,
        default=None,
        help="override experiment.ortho_ratio (default: config value)",
    )
    parser.add_argument(
        "--disable_moe",
        action="store_true",
        help="replace expert blocks with standard ViT blocks (default: config value)",
    )
    parser.add_argument(
        "--no_disable_moe",
        action="store_true",
        help="enable MoE blocks (overrides config and --disable_moe)",
    )
    parser.add_argument(
        "--max_words",
        type=int,
        default=None,
        help="override experiment.max_words (default: config value)",
    )
    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="enable model exponential moving average (default: config value)",
    )
    parser.add_argument(
        "--no_use_ema",
        action="store_true",
        help="disable model EMA (overrides config and --use_ema)",
    )
    parser.add_argument(
        "--ema_decay",
        type=float,
        default=None,
        help="override experiment.ema_decay (default: config value)",
    )
    parser.add_argument(
        "--view_prompt",
        action="store_true",
        help="enable view-conditioned text prompts (default: config value)",
    )
    parser.add_argument(
        "--no_view_prompt",
        action="store_true",
        help="disable view-conditioned prompts (overrides config and --view_prompt)",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="enable k-reciprocal evaluation re-ranking (default: config value)",
    )
    parser.add_argument(
        "--no_rerank",
        action="store_true",
        help="disable re-ranking (overrides config and --rerank)",
    )
    parser.add_argument(
        "--rerank_k1",
        type=int,
        default=None,
        help="override experiment.rerank_k1 (default: config value)",
    )
    parser.add_argument(
        "--rerank_k2",
        type=int,
        default=None,
        help="override experiment.rerank_k2 (default: config value)",
    )
    parser.add_argument(
        "--rerank_lambda",
        type=float,
        default=None,
        help="override experiment.rerank_lambda (default: config value)",
    )
    parser.add_argument(
        "--csls",
        action="store_true",
        help="enable CSLS hubness correction (default: config value)",
    )
    parser.add_argument(
        "--no_csls",
        action="store_true",
        help="disable CSLS correction (overrides config and --csls)",
    )
    parser.add_argument(
        "--csls_k",
        type=int,
        default=None,
        help="override experiment.csls_k (default: config value)",
    )
    parser.add_argument(
        "--csls_mode",
        choices=("query", "gallery"),
        default=None,
        help="override experiment.csls_mode (default: config value)",
    )
    parser.add_argument(
        "--dump_sim",
        action="store_true",
        help="dump raw query-gallery and gallery-gallery similarities",
    )
    parser.add_argument(
        "--dump_sim_dtype",
        choices=("float16", "float32"),
        default="float16",
        help="similarity dump dtype (default: float16)",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="load --resume and run one evaluation without training",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="checkpoint path for --eval_only (default: None)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="resolve configuration and write pre-run archives without training",
    )
    parser.add_argument(
        "--external_split",
        choices=("val", "test"),
        default=None,
        help="external-dataset evaluation split override (default: config value)",
    )
    parser.add_argument(
        "--smoke",
        type=int,
        nargs="?",
        const=200,
        default=None,
        metavar="N",
        help="external-dataset engineering smoke run; optional N defaults to 200 steps",
    )
    parser.add_argument(
        "--smoke_save_checkpoint",
        action="store_true",
        help=(
            "save checkpoint_smoke.pth after an external smoke run "
            "(default: False)"
        ),
    )
    parser.add_argument(
        "--quiet_metrics",
        action="store_true",
        help=(
            "suppress external evaluation metric values on stdout while "
            "retaining metric files (default: False)"
        ),
    )
    parser.add_argument("--itc_block_size", type=int, default=None,
                        help="contiguous contrastive candidate block size (default: 0, disabled)")
    parser.add_argument("--allow_unverified_multiproc", action="store_true",
                        help="explicitly permit unverified multiprocess ITC blocks (default: False)")
    parser.add_argument("--eval_router_mode", choices=("gumbel", "argmax"), default=None,
                        help="evaluation image router mode (default: gumbel)")
    parser.add_argument("--eval_seed", type=int, default=None,
                        help="reset RNG after loading only in eval_only (default: None)")
    parser.add_argument("--save_last", action="store_true",
                        help="also save completed last-epoch weights (default: False)")
    parser.add_argument("--no_save_best", action="store_true",
                        help="do not save checkpoint_best.pth (recommended for last-epoch protocol)")
    parser.add_argument("--debug_max_iters", type=int, default=None,
                        help="stop cleanly after N successful optimizer updates (default: 0)")
    parser.add_argument("--anno_dir", type=str, default=None,
                        help="override annotation root directory (default: config value)")
    parser.add_argument("--image_dir", type=str, default=None,
                        help="override image root directory (default: config value)")
    parser.add_argument("--clip_checkpoint", type=str, default=None,
                        help="override pretrained CLIP checkpoint path model.checkpoint (default: config value)")
    parser.add_argument("--train_anno_file", type=str, default=None,
                        help="explicit training annotation JSON path")
    parser.add_argument("--dev_tune_anno_file", type=str, default=None,
                        help="explicit dev-tune annotation JSON path")
    parser.add_argument("--dev_decide_anno_file", type=str, default=None,
                        help="explicit dev-decide annotation JSON path (ONLY allowed with --eval_only and --locked_config)")
    parser.add_argument("--locked_config", type=str, default=None,
                        help="locked evaluation config JSON/YAML required for standalone dev-decide evaluation")
    parser.add_argument("--split_ids_file", type=str, default=None,
                        help="path to split_ids.json for ID-level split guards (default: <repo>/splits/split_ids.json)")
    parser.add_argument("--final_full_train", action="store_true",
                        help="reserved post-lock flag for training on official train_reid.json (forbids dev-tune/dev-decide)")
    parser.add_argument("--eval_anno_file", type=str, default=None,
                        help="explicit evaluation annotation JSON path for --eval_only")
    parser.add_argument("--allow_test_sanity", action="store_true",
                        help="allow official TAG-PEDES test_reid.json ONLY together with --eval_only")
    parser.add_argument("--margin_mode", choices=VALID_MARGIN_MODES, default=None,
                        help="pairwise margin control switch A0-A8 (default: A0)")
    parser.add_argument("--margin_strength", type=float, default=None,
                        help="pairwise margin strength / alpha (0.0 == A0)")
    parser.add_argument("--margin_max", type=float, default=None,
                        help="pairwise margin upper cap m_max (0.0 == uncapped)")
    parser.add_argument("--margin_attr_table", type=str, default=None,
                        help="precomputed text/image attribute lookup table path (.npz/.pt/.json)")
    parser.add_argument("--margin_shuffle_seed", type=int, default=None,
                        help="deterministic permutation seed for A7 shuffled margin")
    parser.add_argument("--no_eval_save_sim", action="store_true",
                        help="skip writing sim_dev_tune.npy / sim_dev_decide.npy at final evaluation")
    # Retain the previously accepted option even though the baseline does not use it.
    parser.add_argument("--simplified", action="store_true", help=argparse.SUPPRESS)
    return parser


def apply_cli_overrides(config, args):
    for key, default_value in CSLS_CONFIG_DEFAULTS.items():
        if key not in config.experiment:
            config.experiment[key] = default_value
    for key, default_value in REVISION_CONFIG_DEFAULTS.items():
        if key not in config.experiment:
            config.experiment[key] = default_value
    for key, default_value in DIAG_CONFIG_DEFAULTS.items():
        if key not in config.experiment:
            config.experiment[key] = default_value
    for top_key in (
        "train_anno_file",
        "dev_tune_anno_file",
        "dev_decide_anno_file",
        "eval_anno_file",
        "split_ids_file",
    ):
        if top_key not in config:
            config[top_key] = None
    overrides = []
    override_specs = [
        (args.anno_dir, config, "anno_dir", "anno_dir"),
        (args.image_dir, config, "image_dir", "image_dir"),
        (args.clip_checkpoint, config.model, "checkpoint", "model.checkpoint"),
        (args.train_anno_file, config, "train_anno_file", "train_anno_file"),
        (args.dev_tune_anno_file, config, "dev_tune_anno_file", "dev_tune_anno_file"),
        (args.dev_decide_anno_file, config, "dev_decide_anno_file", "dev_decide_anno_file"),
        (args.eval_anno_file, config, "eval_anno_file", "eval_anno_file"),
        (args.split_ids_file, config, "split_ids_file", "split_ids_file"),
        (args.margin_mode, config.experiment, "margin_mode", "experiment.margin_mode"),
        (args.margin_strength, config.experiment, "margin_strength", "experiment.margin_strength"),
        (args.margin_max, config.experiment, "margin_max", "experiment.margin_max"),
        (args.margin_attr_table, config.experiment, "margin_attr_table", "experiment.margin_attr_table"),
        (args.margin_shuffle_seed, config.experiment, "margin_shuffle_seed", "experiment.margin_shuffle_seed"),
        (args.itc_block_size, config.experiment, "itc_block_size", "experiment.itc_block_size"),
        (args.eval_router_mode, config.experiment, "eval_router_mode", "experiment.eval_router_mode"),
        (args.eval_seed, config.experiment, "eval_seed", "experiment.eval_seed"),
        (args.debug_max_iters, config.experiment, "debug_max_iters", "experiment.debug_max_iters"),
        (args.backbone, config.model, "backbone", "model.backbone"),
        (args.batch_size, config.data, "batch_size", "data.batch_size"),
        (
            args.test_batch_size,
            config.data,
            "test_batch_size",
            "data.test_batch_size",
        ),
        (
            args.input_resolution,
            config.experiment,
            "input_resolution",
            "experiment.input_resolution",
        ),
        (args.epoch, config.schedule, "epoch", "schedule.epoch"),
        (args.seed, config.misc, "seed", "misc.seed"),
        (args.lr, config.schedule, "lr", "schedule.lr"),
        (
            args.bridge_cv_ratio,
            config.experiment,
            "bridge_cv_ratio",
            "experiment.bridge_cv_ratio",
        ),
        (
            args.bridge_tg_ratio,
            config.experiment,
            "bridge_tg_ratio",
            "experiment.bridge_tg_ratio",
        ),
        (
            args.dhn_margin,
            config.experiment,
            "dhn_margin",
            "experiment.dhn_margin",
        ),
        (
            args.sdm_ratio,
            config.experiment,
            "sdm_ratio",
            "experiment.sdm_ratio",
        ),
        (
            args.tal_ratio,
            config.experiment,
            "tal_ratio",
            "experiment.tal_ratio",
        ),
        (
            args.tal_margin,
            config.experiment,
            "tal_margin",
            "experiment.tal_margin",
        ),
        (
            args.tal_tau,
            config.experiment,
            "tal_tau",
            "experiment.tal_tau",
        ),
        (
            args.nrw_mode,
            config.experiment,
            "nrw_mode",
            "experiment.nrw_mode",
        ),
        (
            args.nrw_alpha,
            config.experiment,
            "nrw_alpha",
            "experiment.nrw_alpha",
        ),
        (
            args.nrw_min_weight,
            config.experiment,
            "nrw_min_weight",
            "experiment.nrw_min_weight",
        ),
        (
            args.nrw_warmup_epochs,
            config.experiment,
            "nrw_warmup_epochs",
            "experiment.nrw_warmup_epochs",
        ),
        (
            args.nrw_ema,
            config.experiment,
            "nrw_ema",
            "experiment.nrw_ema",
        ),
        (
            args.nrw_fixed_aerial,
            config.experiment,
            "nrw_fixed_aerial",
            "experiment.nrw_fixed_aerial",
        ),
        (
            args.view_ratio,
            config.experiment,
            "view_ratio",
            "experiment.view_ratio",
        ),
        (
            args.ortho_ratio,
            config.experiment,
            "ortho_ratio",
            "experiment.ortho_ratio",
        ),
        (
            args.max_words,
            config.experiment,
            "max_words",
            "experiment.max_words",
        ),
        (
            args.ema_decay,
            config.experiment,
            "ema_decay",
            "experiment.ema_decay",
        ),
        (
            args.rerank_k1,
            config.experiment,
            "rerank_k1",
            "experiment.rerank_k1",
        ),
        (
            args.rerank_k2,
            config.experiment,
            "rerank_k2",
            "experiment.rerank_k2",
        ),
        (
            args.rerank_lambda,
            config.experiment,
            "rerank_lambda",
            "experiment.rerank_lambda",
        ),
        (
            args.csls_k,
            config.experiment,
            "csls_k",
            "experiment.csls_k",
        ),
        (
            args.csls_mode,
            config.experiment,
            "csls_mode",
            "experiment.csls_mode",
        ),
    ]
    for new_value, section, key, dotted_key in override_specs:
        if new_value is None:
            continue
        old_value = section[key]
        section[key] = new_value
        overrides.append((dotted_key, old_value, new_value))
    if args.no_grad_checkpoint or args.grad_checkpoint:
        old_value = config.experiment.grad_checkpoint
        new_value = not args.no_grad_checkpoint
        config.experiment.grad_checkpoint = new_value
        overrides.append(
            ("experiment.grad_checkpoint", old_value, new_value)
        )
    if args.no_use_bridge or args.use_bridge:
        old_value = config.experiment.use_bridge
        new_value = not args.no_use_bridge
        config.experiment.use_bridge = new_value
        overrides.append(("experiment.use_bridge", old_value, new_value))
    if args.no_disable_moe or args.disable_moe:
        old_value = config.experiment.disable_moe
        new_value = not args.no_disable_moe
        config.experiment.disable_moe = new_value
        overrides.append(("experiment.disable_moe", old_value, new_value))
    if args.no_use_ema or args.use_ema:
        old_value = config.experiment.use_ema
        new_value = not args.no_use_ema
        config.experiment.use_ema = new_value
        overrides.append(("experiment.use_ema", old_value, new_value))
    if args.no_view_prompt or args.view_prompt:
        old_value = config.experiment.view_prompt
        new_value = not args.no_view_prompt
        config.experiment.view_prompt = new_value
        overrides.append(("experiment.view_prompt", old_value, new_value))
    if args.no_rerank or args.rerank:
        old_value = config.experiment.rerank
        new_value = not args.no_rerank
        config.experiment.rerank = new_value
        overrides.append(("experiment.rerank", old_value, new_value))
    if args.no_csls or args.csls:
        old_value = config.experiment.csls
        new_value = not args.no_csls
        config.experiment.csls = new_value
        overrides.append(("experiment.csls", old_value, new_value))
    for key in ("save_last", "allow_unverified_multiproc"):
        if getattr(args, key):
            old_value = config.experiment[key]
            config.experiment[key] = True
            overrides.append(("experiment." + key, old_value, True))
    if getattr(args, "no_save_best", False):
        old_value = config.experiment["save_best"]
        config.experiment["save_best"] = False
        overrides.append(("experiment.save_best", old_value, False))
    if getattr(args, "no_eval_save_sim", False):
        old_value = config.experiment["eval_save_sim"]
        config.experiment["eval_save_sim"] = False
        overrides.append(("experiment.eval_save_sim", old_value, False))
    return overrides


def resolve_runtime_config(args):
    config = parse_config(args.config)
    overrides = apply_cli_overrides(config, args)
    return config, overrides


def configure_experiment(config, args):
    revision_eval_archive = args.eval_only and (
        config.experiment.eval_seed is not None
        or config.experiment.eval_router_mode != "gumbel"
    )
    effective_exp_name = args.exp_name
    if revision_eval_archive and args.output_dir is None and args.exp_name is None:
        effective_exp_name = "eval_revision_" + datetime.now().strftime("%H%M%S_%f")
    directory = resolve_experiment_directory(
        config.model.saved_path,
        output_dir=args.output_dir,
        exp_name=effective_exp_name,
    )

    if args.output_dir is not None or effective_exp_name is not None:
        old_saved_path = config.model.saved_path
        config.model.saved_path = str(directory)
        path_override = ("model.saved_path", old_saved_path, str(directory))
    else:
        path_override = None

    # Preserve the pure no-argument baseline while protecting every explicitly
    # managed run from overwriting a completed experiment.
    protect_checkpoint = any(
        value is not None
        for value in (
            args.exp_name,
            args.output_dir,
            args.batch_size,
            args.test_batch_size,
            args.input_resolution,
            args.backbone,
            args.epoch,
            args.seed,
            args.lr,
            args.bridge_cv_ratio,
            args.bridge_tg_ratio,
            args.dhn_margin,
            args.sdm_ratio,
            args.tal_ratio,
            args.tal_margin,
            args.tal_tau,
            args.nrw_mode,
            args.nrw_alpha,
            args.nrw_min_weight,
            args.nrw_warmup_epochs,
            args.nrw_ema,
            args.nrw_fixed_aerial,
            args.view_ratio,
            args.ortho_ratio,
            args.max_words,
            args.ema_decay,
            args.rerank_k1,
            args.rerank_k2,
            args.rerank_lambda,
            args.csls_k,
            args.csls_mode,
            args.itc_block_size,
            args.eval_router_mode,
            args.eval_seed,
            args.debug_max_iters,
            args.train_anno_file,
            args.dev_tune_anno_file,
            args.dev_decide_anno_file,
            args.locked_config,
            args.eval_anno_file,
            args.margin_mode,
            args.margin_strength,
            args.margin_max,
            args.margin_attr_table,
            args.margin_shuffle_seed,
        )
    ) or any(
        (
            args.grad_checkpoint,
            args.no_grad_checkpoint,
            args.use_bridge,
            args.no_use_bridge,
            args.disable_moe,
            args.no_disable_moe,
            args.use_ema,
            args.no_use_ema,
            args.view_prompt,
            args.no_view_prompt,
            args.rerank,
            args.no_rerank,
            args.csls,
            args.no_csls,
            args.dump_sim,
            args.dry_run,
            args.save_last,
            args.no_save_best,
            args.allow_unverified_multiproc,
            args.allow_test_sanity,
            args.no_eval_save_sim,
        )
    ) or args.config != "config/config.yaml"
    if (
        args.eval_only
        and args.output_dir is None
        and args.exp_name is None
    ):
        # Evaluation never writes a checkpoint, so it may safely read one from
        # an otherwise protected experiment directory.
        protect_checkpoint = False
    directory = prepare_experiment_directory(directory, protect_checkpoint)
    return directory, path_override


def log_cli_overrides(logger, overrides, config=None):
    logger.info("OVERRIDE SUMMARY")
    if not overrides:
        logger.info("no overrides")
    else:
        for key, old_value, new_value in overrides:
            logger.info("%s: %r -> %r", key, old_value, new_value)
    if config is None:
        logger.info("END OVERRIDE SUMMARY")
        return
    logger.info(
        "experiment.grad_checkpoint effective: %r",
        config.experiment.grad_checkpoint,
    )
    logger.info(
        "experiment.use_bridge effective: %r",
        config.experiment.use_bridge,
    )
    logger.info(
        "experiment.bridge_cv_ratio effective: %r",
        config.experiment.bridge_cv_ratio,
    )
    logger.info(
        "experiment.bridge_tg_ratio effective: %r",
        config.experiment.bridge_tg_ratio,
    )
    logger.info("experiment.dhn_margin effective: %r", config.experiment.dhn_margin)
    logger.info("experiment.sdm_ratio effective: %r", config.experiment.sdm_ratio)
    logger.info("experiment.tal_ratio effective: %r", config.experiment.tal_ratio)
    logger.info("experiment.tal_margin effective: %r", config.experiment.tal_margin)
    logger.info("experiment.tal_tau effective: %r", config.experiment.tal_tau)
    logger.info("experiment.nrw_mode effective: %r", config.experiment.nrw_mode)
    logger.info("experiment.nrw_alpha effective: %r", config.experiment.nrw_alpha)
    logger.info(
        "experiment.nrw_min_weight effective: %r",
        config.experiment.nrw_min_weight,
    )
    logger.info(
        "experiment.nrw_warmup_epochs effective: %r",
        config.experiment.nrw_warmup_epochs,
    )
    logger.info("experiment.nrw_ema effective: %r", config.experiment.nrw_ema)
    logger.info(
        "experiment.nrw_fixed_aerial effective: %r",
        config.experiment.nrw_fixed_aerial,
    )
    logger.info("experiment.view_ratio effective: %r", config.experiment.view_ratio)
    logger.info("experiment.ortho_ratio effective: %r", config.experiment.ortho_ratio)
    logger.info("experiment.disable_moe effective: %r", config.experiment.disable_moe)
    logger.info("experiment.max_words effective: %r", config.experiment.max_words)
    logger.info("experiment.use_ema effective: %r", config.experiment.use_ema)
    logger.info("experiment.ema_decay effective: %r", config.experiment.ema_decay)
    logger.info("experiment.view_prompt effective: %r", config.experiment.view_prompt)
    logger.info("experiment.rerank effective: %r", config.experiment.rerank)
    logger.info("experiment.rerank_k1 effective: %r", config.experiment.rerank_k1)
    logger.info("experiment.rerank_k2 effective: %r", config.experiment.rerank_k2)
    logger.info(
        "experiment.rerank_lambda effective: %r",
        config.experiment.rerank_lambda,
    )
    logger.info("experiment.csls effective: %r", config.experiment.csls)
    logger.info("experiment.csls_k effective: %r", config.experiment.csls_k)
    logger.info("experiment.csls_mode effective: %r", config.experiment.csls_mode)
    for key, default_value in REVISION_CONFIG_DEFAULTS.items():
        logger.info("experiment.%s effective: %r", key,
                    getattr(config.experiment, key, default_value))
    for key, default_value in DIAG_CONFIG_DEFAULTS.items():
        logger.info("experiment.%s effective: %r", key,
                    getattr(config.experiment, key, default_value))
    for top_key in ("train_anno_file", "dev_tune_anno_file", "eval_anno_file"):
        logger.info("%s effective: %r", top_key, getattr(config, top_key, None))
    if getattr(config, "dev_decide_anno_file", None) is not None:
        logger.info("dev_decide_anno_file effective: %r", getattr(config, "dev_decide_anno_file", None))
    logger.info("model.backbone effective: %r", config.model.backbone)
    logger.info(
        "model.expert_blocks_auto effective: %r",
        config.model.expert_blocks_auto,
    )
    logger.info("END OVERRIDE SUMMARY")

    if 'vision_width' in config.model:
        logger.info("BACKBONE STRUCTURE SUMMARY")
        logger.info("  source: %s", config.model.architecture_source)
        logger.info("  patch_size: %s", config.model.patch_size)
        logger.info("  vision_width: %s", config.model.vision_width)
        logger.info("  vision_layers: %s", config.model.vision_layers)
        logger.info("  vision_heads: %s", config.model.vision_heads)
        logger.info("  embed_dim: %s", config.model.embed_dim)
        logger.info("  text_width: %s", config.model.text_width)
        logger.info("  text_layers: %s", config.model.text_layers)
        logger.info("  text_heads: %s", config.model.text_heads)
        logger.info(
            "  pretrained_grid_size: %s",
            list(config.model.pretrained_grid_size),
        )
        patch_rows = (
            config.experiment.input_resolution[0] // config.model.patch_size
        )
        patch_columns = (
            config.experiment.input_resolution[1] // config.model.patch_size
        )
        logger.info("  actual_patch_count: %s", patch_rows * patch_columns)
        logger.info(
            "  expert_blocks: %s -> %s (auto=%s)",
            list(config.model.expert_blocks_source),
            list(config.expert_blocks),
            config.model.expert_blocks_auto,
        )
        logger.info("END BACKBONE STRUCTURE SUMMARY")


def assert_training_batch_size(config, train_loader):
    expected = config.data.batch_size
    actual = train_loader.batch_size
    if actual != expected:
        raise RuntimeError(
            "DataLoader batch_size mismatch: "
            f"config.data.batch_size={expected}, "
            f"train_loader.batch_size={actual}"
        )


def _rebuild_loader_with_batch_size(loader, batch_size):
    kwargs = {
        "dataset": loader.dataset,
        "batch_size": batch_size,
        "sampler": loader.sampler,
        "num_workers": loader.num_workers,
        "collate_fn": loader.collate_fn,
        "pin_memory": loader.pin_memory,
        "drop_last": loader.drop_last,
        "timeout": loader.timeout,
        "worker_init_fn": loader.worker_init_fn,
        "multiprocessing_context": loader.multiprocessing_context,
        "generator": loader.generator,
    }
    if loader.num_workers > 0:
        kwargs["prefetch_factor"] = loader.prefetch_factor
        kwargs["persistent_workers"] = loader.persistent_workers
    pin_memory_device = getattr(loader, "pin_memory_device", "")
    if pin_memory_device:
        kwargs["pin_memory_device"] = pin_memory_device
    return torch.utils.data.DataLoader(**kwargs)


def apply_test_loader_override(config, dataloader, cli_overrides):
    if not any(key == "data.test_batch_size" for key, _, _ in cli_overrides):
        return
    test_loader = dataloader.get("test_loader")
    if test_loader is None:
        return
    expected = config.data.test_batch_size
    if test_loader.batch_size != expected:
        test_loader = _rebuild_loader_with_batch_size(test_loader, expected)
        dataloader["test_loader"] = test_loader
    if test_loader.batch_size != expected:
        raise RuntimeError(
            "DataLoader test batch_size mismatch: "
            f"config.data.test_batch_size={expected}, "
            f"test_loader.batch_size={test_loader.batch_size}"
        )


class ModelEMA:
    """Parameter EMA with direct-copy semantics for model buffers."""

    def __init__(self, model, decay):
        if not 0.0 <= decay < 1.0:
            raise ValueError("experiment.ema_decay must be in [0, 1)")
        self.decay = decay
        self.parameter_names = set(dict(model.named_parameters()))
        self.shadow = OrderedDict(
            (name, value.detach().clone())
            for name, value in model.state_dict().items()
        )

    @torch.no_grad()
    def update(self, model, update_parameters=True):
        current = model.state_dict()
        if current.keys() != self.shadow.keys():
            raise RuntimeError("model state changed after EMA initialization")
        for name, average in self.shadow.items():
            value = current[name].detach()
            if name in self.parameter_names:
                if update_parameters:
                    average.mul_(self.decay).add_(value, alpha=1.0 - self.decay)
            else:
                average.copy_(value)

    def state_dict(self):
        return OrderedDict(
            (name, value.detach().clone())
            for name, value in self.shadow.items()
        )

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        if state_dict.keys() != self.shadow.keys():
            raise RuntimeError("checkpoint EMA keys do not match the model")
        for name, average in self.shadow.items():
            saved = state_dict[name]
            if saved.shape != average.shape or saved.dtype != average.dtype:
                raise RuntimeError(f"checkpoint EMA tensor mismatch for {name}")
        for name, average in self.shadow.items():
            average.copy_(state_dict[name].to(device=average.device))

    @torch.no_grad()
    def _swap(self, model):
        live_state = model.state_dict()
        if live_state.keys() != self.shadow.keys():
            raise RuntimeError("model state does not match the EMA state")
        for name, value in live_state.items():
            average = self.shadow[name]
            if (
                value.shape != average.shape
                or value.dtype != average.dtype
                or value.device != average.device
            ):
                raise RuntimeError(f"EMA tensor mismatch for {name}")
        for name, value in live_state.items():
            temporary = value.detach().clone()
            value.copy_(self.shadow[name])
            self.shadow[name].copy_(temporary)

    @contextmanager
    def average_parameters(self, model):
        """Swap EMA values in place and restore the exact live state on exit."""
        was_training = model.training
        self._swap(model)
        try:
            yield
        finally:
            self._swap(model)
            model.train(was_training)


@torch.no_grad()
def test_tse_view_prompt(
    model,
    data_loader,
    max_length,
    device,
    output_dir=None,
):
    """Evaluate text twice and select scores using each gallery image's view."""
    from text_utils.tokenizer import tokenize

    model.eval()
    dataset = data_loader.dataset
    if not hasattr(dataset, "img_cam_ids"):
        raise RuntimeError("view-prompt evaluation requires gallery img_cam_ids")

    texts = dataset.text
    text_features_by_view = {}
    text_tse_features_by_view = {}
    text_batch_size = 256
    for view in (0, 1):
        text_features = []
        text_tse_features = []
        for start in range(0, len(texts), text_batch_size):
            batch_texts = texts[start: min(len(texts), start + text_batch_size)]
            tokens = tokenize(
                batch_texts,
                context_length=max_length - 1,
            ).to(device)
            cam_ids = torch.full(
                (tokens.shape[0],),
                view,
                dtype=torch.long,
                device=device,
            )
            text_feature, text_dense, text_attention = (
                model.encode_text_with_view_prompt(
                    tokens,
                    cam_ids,
                    return_dense=True,
                )
            )
            prompted_tokens = model.view_prompt_token_ids(tokens)
            text_features.append(F.normalize(text_feature, dim=-1))
            text_tse_features.append(
                F.normalize(
                    model.textual_emb_layer(
                        text_attention,
                        prompted_tokens,
                        text_dense,
                        training=False,
                    ),
                    dim=-1,
                )
            )
        text_features_by_view[view] = torch.cat(text_features, dim=0)
        text_tse_features_by_view[view] = torch.cat(text_tse_features, dim=0)

    image_features = []
    image_tse_features = []
    for images in data_loader:
        images = images.to(device)
        image_feature, image_dense, image_attention = model.encode_image(
            images,
            return_dense=True,
        )
        image_features.append(F.normalize(image_feature, dim=-1))
        image_tse_features.append(
            F.normalize(
                model.visual_emb_layer(
                    image_attention,
                    image_dense,
                    training=False,
                ),
                dim=-1,
            )
        )
    image_features = torch.cat(image_features, dim=0)
    image_tse_features = torch.cat(image_tse_features, dim=0)

    gallery_cam_ids = dataset.img_cam_ids.to(device)
    if gallery_cam_ids.shape[0] != image_features.shape[0]:
        raise RuntimeError("gallery cam_id count does not match gallery image count")
    if torch.any((gallery_cam_ids < 0) | (gallery_cam_ids > 1)):
        raise ValueError("view prompt requires gallery cam_id values in {0, 1}")

    similarities = image_features.new_empty(len(texts), image_features.shape[0])
    for view in (0, 1):
        image_mask = gallery_cam_ids == view
        if not image_mask.any():
            continue
        similarities[:, image_mask] = (
            text_features_by_view[view] @ image_features[image_mask].t()
            + text_tse_features_by_view[view] @ image_tse_features[image_mask].t()
        ) / 2

    return metric_eval(
        similarities,
        dataset.img2person,
        dataset.txt2person,
        output_dir=output_dir,
    )


def _fused_retrieval_features(*features):
    return torch.cat(features, dim=-1).float() / (len(features) ** 0.5)


@torch.no_grad()
def test_tse_with_rerank(
    model,
    data_loader,
    config,
    logger,
    output_dir=None,
):
    """Evaluate raw scores and their label-free k-reciprocal re-ranking."""
    from text_utils.tokenizer import tokenize
    from misc.rerank import (
        ENCODING_BLOCK_SIZE,
        JACCARD_QUERY_BLOCK_SIZE,
        QUERY_EXPANSION_BLOCK_SIZE,
        RANK_BLOCK_SIZE,
        k_reciprocal_rerank,
        self_cosine_distance,
    )

    if not torch.cuda.is_available() or not str(config.device).startswith('cuda'):
        raise RuntimeError(
            "k-reciprocal re-ranking requires CUDA; CPU fallback is disabled"
        )
    model.eval()
    dataset = data_loader.dataset
    texts = dataset.text
    text_batch_size = 256
    max_length = config.experiment.text_length
    device = config.device

    if config.experiment.view_prompt:
        text_features_by_view = {}
        text_tse_features_by_view = {}
        for view in (0, 1):
            text_features = []
            text_tse_features = []
            for start in range(0, len(texts), text_batch_size):
                batch_texts = texts[start: min(len(texts), start + text_batch_size)]
                tokens = tokenize(
                    batch_texts,
                    context_length=max_length - 1,
                ).to(device)
                cam_ids = torch.full(
                    (tokens.shape[0],),
                    view,
                    dtype=torch.long,
                    device=device,
                )
                text_feature, text_dense, text_attention = (
                    model.encode_text_with_view_prompt(
                        tokens,
                        cam_ids,
                        return_dense=True,
                    )
                )
                prompted_tokens = model.view_prompt_token_ids(tokens)
                text_features.append(F.normalize(text_feature, dim=-1))
                text_tse_features.append(
                    F.normalize(
                        model.textual_emb_layer(
                            text_attention,
                            prompted_tokens,
                            text_dense,
                            training=False,
                        ),
                        dim=-1,
                    )
                )
            text_features_by_view[view] = torch.cat(text_features, dim=0)
            text_tse_features_by_view[view] = torch.cat(
                text_tse_features,
                dim=0,
            )
        # Average both prompt-conditioned text graphs into one QQ relation.
        query_relation_features = _fused_retrieval_features(
            text_features_by_view[0],
            text_tse_features_by_view[0],
            text_features_by_view[1],
            text_tse_features_by_view[1],
        )
    else:
        text_features = []
        text_tse_features = []
        for start in range(0, len(texts), text_batch_size):
            batch_texts = texts[start: min(len(texts), start + text_batch_size)]
            tokens = tokenize(batch_texts, context_length=max_length).to(device)
            text_feature, text_dense, text_attention = model.encode_text(
                tokens,
                return_dense=True,
            )
            text_features.append(F.normalize(text_feature, dim=-1))
            text_tse_features.append(
                F.normalize(
                    model.textual_emb_layer(
                        text_attention,
                        tokens,
                        text_dense,
                        training=False,
                    ),
                    dim=-1,
                )
            )
        text_features = torch.cat(text_features, dim=0)
        text_tse_features = torch.cat(text_tse_features, dim=0)
        query_relation_features = _fused_retrieval_features(
            text_features,
            text_tse_features,
        )

    image_features = []
    image_tse_features = []
    for images in data_loader:
        images = images.to(device)
        image_feature, image_dense, image_attention = model.encode_image(
            images,
            return_dense=True,
        )
        image_features.append(F.normalize(image_feature, dim=-1))
        image_tse_features.append(
            F.normalize(
                model.visual_emb_layer(
                    image_attention,
                    image_dense,
                    training=False,
                ),
                dim=-1,
            )
        )
    image_features = torch.cat(image_features, dim=0)
    image_tse_features = torch.cat(image_tse_features, dim=0)
    gallery_relation_features = _fused_retrieval_features(
        image_features,
        image_tse_features,
    )

    if config.experiment.view_prompt:
        if not hasattr(dataset, "img_cam_ids"):
            raise RuntimeError("view-prompt re-ranking requires gallery img_cam_ids")
        gallery_cam_ids = dataset.img_cam_ids.to(device)
        if gallery_cam_ids.shape[0] != image_features.shape[0]:
            raise RuntimeError("gallery cam_id count does not match gallery images")
        if torch.any((gallery_cam_ids < 0) | (gallery_cam_ids > 1)):
            raise ValueError("view prompt requires cam_id values in {0, 1}")
        similarities = image_features.new_empty(
            len(texts),
            image_features.shape[0],
        )
        for view in (0, 1):
            image_mask = gallery_cam_ids == view
            if not image_mask.any():
                continue
            similarities[:, image_mask] = (
                text_features_by_view[view] @ image_features[image_mask].t()
                + text_tse_features_by_view[view]
                @ image_tse_features[image_mask].t()
            ) / 2
    else:
        similarities = (
            text_features @ image_features.t()
            + text_tse_features @ image_tse_features.t()
        ) / 2

    raw_result = metric_eval(
        similarities,
        dataset.img2person,
        dataset.txt2person,
        output_dir=output_dir,
    )
    # The normalized cosine distance is symmetric, non-negative, and bounded.
    query_gallery_distance = (
        1.0 - similarities.float()
    ).mul_(0.5).clamp_(0.0, 1.0)
    csls_result = None
    if config.experiment.csls:
        from misc.hubness import evaluate_csls_scores

        csls_result = evaluate_csls_scores(
            similarities,
            dataset,
            config.experiment.csls_k,
            logger,
            mode=config.experiment.csls_mode,
            gallery_global_features=image_features,
            gallery_tse_features=image_tse_features,
            output_dir=output_dir,
        )
    del similarities
    if config.experiment.view_prompt:
        del text_features_by_view, text_tse_features_by_view
    else:
        del text_features, text_tse_features
    del image_features, image_tse_features
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    torch.cuda.synchronize()
    rerank_start = time.time()
    logger.info(
        "RERANK BLOCKS rank=%s encoding=%s query_expansion=%s jaccard_query=%s",
        RANK_BLOCK_SIZE,
        ENCODING_BLOCK_SIZE,
        QUERY_EXPANSION_BLOCK_SIZE,
        JACCARD_QUERY_BLOCK_SIZE,
    )
    try:
        query_query_distance = self_cosine_distance(query_relation_features)
        gallery_gallery_distance = self_cosine_distance(
            gallery_relation_features
        )
        del query_relation_features, gallery_relation_features
        reranked_distance = k_reciprocal_rerank(
            query_gallery_distance,
            query_query_distance,
            gallery_gallery_distance,
            k1=config.experiment.rerank_k1,
            k2=config.experiment.rerank_k2,
            lambda_value=config.experiment.rerank_lambda,
        )
        del (
            query_gallery_distance,
            query_query_distance,
            gallery_gallery_distance,
        )
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "CUDA out of memory during k-reciprocal re-ranking; lower "
            "--test_batch_size for feature extraction, free model/EMA memory, "
            "or reduce the internal re-ranking block sizes"
        ) from exc
    torch.cuda.synchronize()
    rerank_time_sec = time.time() - rerank_start
    logger.info("K-reciprocal re-ranking completed in %.3f seconds", rerank_time_sec)
    reranked_result = metric_eval(
        reranked_distance.neg_(),
        dataset.img2person,
        dataset.txt2person,
        output_dir=output_dir,
    )
    return raw_result, reranked_result, csls_result


def evaluate_model(
    model,
    data_loader,
    config,
    logger,
    output_dir=None,
    dump_sim=False,
    dump_sim_dtype="float16",
    dump_checkpoint_path=None,
    dump_exp_name=None,
):
    if dump_sim:
        if config.experiment.view_prompt:
            score_description = (
                "sim_qg = 0.5 * cosine(view-conditioned text_global, "
                "image_global) + 0.5 * cosine(view-conditioned text_TSE, "
                "image_TSE); each gallery column uses the text encoding for "
                "that gallery image's cam_id and all features are "
                "L2-normalized."
            )
        else:
            score_description = (
                "sim_qg = 0.5 * cosine(text_global, image_global) + "
                "0.5 * cosine(text_TSE, image_TSE); all features are "
                "L2-normalized."
            )
        with similarity_dump_context(
            model,
            output_dir,
            dump_sim_dtype,
            score_description,
            checkpoint_path=dump_checkpoint_path,
            exp_name=dump_exp_name,
            logger=logger,
        ):
            return evaluate_model(
                model,
                data_loader,
                config,
                logger,
                output_dir=output_dir,
            )
    if config.experiment.rerank:
        return test_tse_with_rerank(
            model,
            data_loader,
            config,
            logger,
            output_dir=output_dir,
        )
    if config.experiment.csls:
        from misc.hubness import test_tse_with_csls

        result, csls_result = test_tse_with_csls(
            model,
            data_loader,
            config,
            logger,
            output_dir=output_dir,
        )
        return result, None, csls_result
    if config.experiment.view_prompt:
        result = test_tse_view_prompt(
            model,
            data_loader,
            config.experiment.text_length,
            config.device,
            output_dir=output_dir,
        )
    else:
        result = test_tse(
            model,
            data_loader,
            config.experiment.text_length,
            config.device,
            output_dir=output_dir,
        )
    return result, None, None


def log_evaluation_results(
    logger,
    result,
    reranked_result=None,
    csls_result=None,
):
    logger.info(
        'Acc@1 {top1:.5f} Acc@5 {top5:.5f} Acc@10 {top10:.5f} mAP {mAP:.5f}'.format(
            top1=result['r1'],
            top5=result['r5'],
            top10=result['r10'],
            mAP=result['mAP'],
        )
    )
    if reranked_result is not None:
        logger.info(
            'RERANK Acc@1 {top1:.5f} Acc@5 {top5:.5f} '
            'Acc@10 {top10:.5f} mAP {mAP:.5f}'.format(
                top1=reranked_result['r1'],
                top5=reranked_result['r5'],
                top10=reranked_result['r10'],
                mAP=reranked_result['mAP'],
            )
        )
    if csls_result is not None:
        logger.info(
            'CSLS Acc@1 {top1:.5f} Acc@5 {top5:.5f} '
            'Acc@10 {top10:.5f} mAP {mAP:.5f}'.format(
                top1=csls_result['r1'],
                top5=csls_result['r5'],
                top10=csls_result['r10'],
                mAP=csls_result['mAP'],
            )
        )


RERANK_METRICS_HEADER = METRICS_HEADER + [
    "R1_rr",
    "R5_rr",
    "R10_rr",
    "mAP_rr",
]

CSLS_METRICS_COLUMNS = [
    "R1_csls",
    "R5_csls",
    "R10_csls",
    "mAP_csls",
]


def initialize_metrics(experiment, rerank, csls=False):
    if not rerank and not csls:
        experiment.initialize_metrics()
        return
    if not experiment.enabled:
        return
    metrics_path = experiment.directory / "metrics_by_epoch.csv"
    header = list(RERANK_METRICS_HEADER if rerank else METRICS_HEADER)
    if csls:
        header.extend(CSLS_METRICS_COLUMNS)
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow(header)
        handle.flush()
        os.fsync(handle.fileno())


def append_metrics(
    experiment,
    epoch,
    result,
    train_loss,
    epoch_time_sec,
    peak_mem_alloc_gb,
    peak_mem_reserved_gb,
    reranked_result=None,
    csls_result=None,
):
    if reranked_result is None and csls_result is None:
        experiment.append_metrics(
            epoch,
            result['r1'],
            result['r5'],
            result['r10'],
            result['mAP'],
            train_loss,
            epoch_time_sec,
            peak_mem_alloc_gb,
            peak_mem_reserved_gb,
        )
        return
    if not experiment.enabled:
        return
    metrics_path = experiment.directory / "metrics_by_epoch.csv"
    row = [
        epoch,
        result['r1'],
        result['r5'],
        result['r10'],
        result['mAP'],
        train_loss,
        epoch_time_sec,
        peak_mem_alloc_gb,
        peak_mem_reserved_gb,
    ]
    if reranked_result is not None:
        row.extend(
            [
                reranked_result['r1'],
                reranked_result['r5'],
                reranked_result['r10'],
                reranked_result['mAP'],
            ]
        )
    if csls_result is not None:
        row.extend(
            [
                csls_result['r1'],
                csls_result['r5'],
                csls_result['r10'],
                csls_result['mAP'],
            ]
        )
    with metrics_path.open("a", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def load_resume_weights(model, resume_path, use_ema, logger):
    checkpoint_path = Path(resume_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"resume checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path,
        map_location='cpu',
        weights_only=False,
    )
    if not isinstance(checkpoint, dict) or 'model' not in checkpoint:
        raise RuntimeError("resume checkpoint must contain a 'model' state dict")
    state_name = 'model'
    if use_ema:
        if 'model_ema' in checkpoint:
            state_name = 'model_ema'
        else:
            logger.warning(
                "Resume checkpoint has no model_ema; evaluating model weights"
            )
    load_result = model.load_state_dict(checkpoint[state_name], strict=True)
    logger.info(
        "Loaded %s weights from %s (missing=%s unexpected=%s)",
        state_name,
        checkpoint_path,
        len(load_result.missing_keys),
        len(load_result.unexpected_keys),
    )
    return load_result


def validate_checkpoint_mapping(load_result, config):
    if load_result is None:
        return
    unexpected = list(load_result.unexpected_keys)
    if unexpected:
        raise RuntimeError(
            "Checkpoint contains keys that cannot be mapped:\n  "
            + "\n  ".join(unexpected)
        )
    if config.model.ckpt_type != 'original_clip':
        if load_result.missing_keys:
            raise RuntimeError(
                "Saved checkpoint is missing model keys:\n  "
                + "\n  ".join(load_result.missing_keys)
            )
        return
    allowed_visual_missing = (
        'visual.view_token',
        '.router.',
        '.img_router.',
        '.fea_router.',
    )
    missing_backbone = [
        key
        for key in load_result.missing_keys
        if (
            key.startswith('visual.') or key.startswith('encode_text.')
        ) and not any(marker in key for marker in allowed_visual_missing)
    ]
    if missing_backbone:
        raise RuntimeError(
            "Checkpoint did not initialize required backbone keys:\n  "
            + "\n  ".join(missing_backbone)
        )


def _cuda_peak_memory_gb():
    if not torch.cuda.is_available():
        return 0.0, 0.0
    gib = 1024 ** 3
    return (
        torch.cuda.max_memory_allocated() / gib,
        torch.cuda.max_memory_reserved() / gib,
    )


def environment_rank():
    try:
        return int(os.environ.get("RANK", "0"))
    except ValueError:
        return 0


def set_evaluation_seed(eval_only, seed, logger=None):
    """An explicit eval-only reset; the default and training paths are no-ops."""
    if not eval_only or seed is None:
        return False
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if logger is not None:
        logger.info("EVAL RNG: Python random, NumPy, torch CPU/CUDA, DataLoader "
                    "worker/base_seed, image-router Gumbel; eval_seed=%s", seed)
    return True


def validate_itc_multiprocess(config):
    if (config.experiment.itc_block_size > 0 and get_world_size() > 1
            and not config.experiment.allow_unverified_multiproc):
        raise ValueError("ITC blocks: 多进程路径未验证; explicitly pass "
                         "--allow_unverified_multiproc only for verification")


def _resume_num_classes(resume_path, config):
    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    if not config.experiment.id:
        return 1
    if "classifier.weight" not in state:
        raise ValueError("eval_seed requires classifier.weight to infer the "
                         "training identity head before creating data loaders")
    return int(state["classifier.weight"].shape[0])


def _debug_iteration_trace(config, optimizer, ret, loss, update, it, epoch, alpha):
    gradients = [p.grad.detach().float() for group in optimizer.param_groups
                 for p in group["params"] if p.grad is not None]
    grad_norm = (torch.stack([g.norm() for g in gradients]).norm().item()
                 if gradients else 0.0)
    finite = bool(torch.isfinite(loss.detach()).all()) and all(
        bool(torch.isfinite(g).all()) for g in gradients)
    return {
        "update": update, "it": it, "epoch": epoch,
        "lr": [float(group["lr"]) for group in optimizer.param_groups],
        "alpha": float(alpha), "niter_per_ep": config.schedule.niter_per_ep,
        "itc_block_size": config.experiment.itc_block_size,
        "loss_weights": {key: config.experiment[key] for key in
                         ("nitc_ratio", "ritc_ratio", "id_ratio", "view_ratio",
                          "ortho_ratio", "sdm_ratio", "tal_ratio",
                          "bridge_cv_ratio", "bridge_tg_ratio")},
        "losses": {k: float(v.detach().item() if torch.is_tensor(v) else v)
                   for k, v in ret.items() if "loss" in k},
        "total_loss": float(loss.detach().item()), "grad_norm": grad_norm,
        "finite": finite,
    }


def _append_revision_completion(experiment, debug_max_iters, updates, last_path):
    if experiment is None or not experiment.enabled:
        return
    if not debug_max_iters and last_path is None:
        return
    with (experiment.directory / "final_results.txt").open("a", encoding="utf-8") as handle:
        if debug_max_iters:
            handle.write(f"debug_max_iters: {debug_max_iters}\noptimizer_updates: {updates}\n")
        if last_path is not None:
            digest = hashlib.sha256()
            with last_path.open("rb") as checkpoint_file:
                for block in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                    digest.update(block)
            handle.write(f"last_checkpoint_path: {last_path.resolve()}\n")
            handle.write(f"last_checkpoint_sha256: {digest.hexdigest()}\n")


def _safe_current_git_commit():
    try:
        return current_git_commit(Path(__file__).resolve().parent)
    except Exception:
        return None


def run(
    config,
    experiment=None,
    cli_overrides=(),
    config_path=None,
    eval_only=False,
    resume_path=None,
    dump_sim=False,
    dump_sim_dtype="float16",
    exp_name=None,
    allow_test_sanity=False,
    locked_config_path=None,
    final_full_train=False,
    split_ids_file=None,
):
    logger = setup_logger('TAG', distributed_rank=get_rank())
    logger.propagate = False
    if experiment is not None:
        experiment.write_pre_run(config, config_path)
    if experiment is not None and experiment.enabled:
        add_file_handler(logger, experiment.directory)
    log_cli_overrides(logger, cli_overrides, config)
    logger.info(f'\n{config}')
    if experiment is not None:
        initialize_metrics(
            experiment,
            config.experiment.rerank,
            config.experiment.csls,
        )
    if experiment is not None and experiment.enabled:
        evaluation_output_dir = experiment.directory
    elif eval_only and resume_path is not None:
        # An unmanaged eval-only run still identifies its experiment through
        # the checkpoint, whose sibling metrics file belongs in this folder.
        evaluation_output_dir = Path(resume_path).expanduser().resolve().parent
    else:
        evaluation_output_dir = None
    if dump_sim:
        logger.info(
            "Similarity matrix dumping enabled: dtype=%s output_dir=%s",
            dump_sim_dtype,
            evaluation_output_dir,
        )

    training_start_time = time.time()
    train_loader = None
    completed_epochs = 0
    full_peak_alloc_gb = 0.0
    full_peak_reserved_gb = 0.0
    best_rank_1 = 0.0
    best_epoch = 0
    best_metrics = None
    best_metrics_epoch = None
    debug_max_iters = getattr(config.experiment, "debug_max_iters", 0)
    debug_updates = 0
    debug_stopped = False
    last_checkpoint_path = None
    last_checkpoint_sha256 = None
    split_hashes = {}
    margin_stats_by_epoch = []
    attr_table_verification = None
    final_dev_results = {}
    validated_locked_payload = None
    validated_ckpt_meta = None
    allow_dev_decide = False

    effective_split_ids = split_ids_file or getattr(config, "split_ids_file", None)
    split_ids_info = load_split_ids(effective_split_ids)
    logger.info(
        "SPLIT_IDS_FILE: path=%s custom=%s sha256=%s",
        split_ids_info["path"],
        split_ids_info["is_custom"],
        split_ids_info["sha256"],
    )

    margin_mode_cfg = getattr(config.experiment, "margin_mode", "A0")
    margin_strength_cfg = float(getattr(config.experiment, "margin_strength", 0.0))
    needs_attr_table = (
        not eval_only
        and margin_mode_cfg in IMAGE_PROB_MARGIN_MODES
        and margin_strength_cfg > 0.0
    )

    if not eval_only and getattr(config, "dev_decide_anno_file", None):
        raise DevDecideGuardError(
            "BLOCKED: dev_decide_anno_file is strictly forbidden during training."
        )
    if final_full_train:
        if eval_only:
            raise DevDecideGuardError("--final_full_train is only valid during training, not --eval_only.")
        if getattr(config, "dev_tune_anno_file", None) or getattr(config, "dev_decide_anno_file", None):
            raise DevDecideGuardError(
                "BLOCKED: --final_full_train forbids passing dev_tune_anno_file or dev_decide_anno_file."
            )
        logger.warning(
            "FINAL FULL TRAIN MODE ENABLED (--final_full_train): dev_tune/dev_decide disabled."
        )
    if needs_attr_table and not getattr(config.experiment, "margin_attr_table", None):
        raise AttributeTableValidationError(
            f"BLOCKED: margin_mode={margin_mode_cfg} with margin_strength={margin_strength_cfg} "
            "requires --margin_attr_table PATH before training starts."
        )

    if eval_only:
        eval_candidates = []
        for role_name, cfg_key in (
            ("eval", "eval_anno_file"),
            ("dev_decide", "dev_decide_anno_file"),
            ("dev_tune", "dev_tune_anno_file"),
        ):
            p = getattr(config, cfg_key, None)
            if p:
                eval_candidates.append((role_name, p))
        decide_candidate_path = None
        decide_hit_ids = set()
        for role_name, cand_path in eval_candidates:
            resolved_cand = Path(cand_path).expanduser().resolve()
            if not resolved_cand.is_file():
                if role_name == "dev_decide":
                    raise FileNotFoundError(f"Annotation file does not exist (dev_decide): {resolved_cand}")
                continue
            cand_sha = sha256_file(resolved_cand)
            if cand_sha.lower() == OFFICIAL_TEST_ANNO_SHA256.lower():
                continue
            hit_ids = annotation_has_dev_decide_ids(resolved_cand, split_ids_info)
            is_decide_file = (
                role_name == "dev_decide"
                or cand_sha.lower() in (
                    DEV_DECIDE_ANNO_SHA256.lower(),
                    split_ids_info["expected_split_sha256"]["dev_decide"].lower(),
                )
                or bool(hit_ids)
            )
            if is_decide_file:
                decide_candidate_path = resolved_cand
                decide_hit_ids = hit_ids
                break
        if decide_candidate_path is not None:
            decide_sha = sha256_file(decide_candidate_path)
            if not locked_config_path:
                raise DevDecideGuardError(
                    f"BLOCKED: evaluation annotation '{decide_candidate_path}' contains "
                    f"{len(decide_hit_ids)} dev-decide person ID(s) or matches dev-decide. "
                    "Must pass --locked_config PATH."
                )
            validated_ckpt_meta = extract_checkpoint_locked_metadata(resume_path)
            fit_path = getattr(config, "train_anno_file", None)
            tune_path = getattr(config, "dev_tune_anno_file", None)
            fit_sha_arg = (
                sha256_file(fit_path)
                if (fit_path and Path(fit_path).is_file())
                else None
            )
            tune_sha_arg = (
                sha256_file(tune_path)
                if (
                    tune_path
                    and Path(tune_path).is_file()
                    and Path(tune_path).expanduser().resolve() != decide_candidate_path
                )
                else None
            )
            validated_locked_payload = validate_locked_config(
                locked_config_path,
                dev_decide_sha256=decide_sha,
                checkpoint_sha256=validated_ckpt_meta["checkpoint_sha256"],
                margin_mode=validated_ckpt_meta["control"],
                seed=validated_ckpt_meta["seed"],
                margin_strength=validated_ckpt_meta["margin_strength"],
                margin_max=validated_ckpt_meta["margin_max"],
                train_epochs=validated_ckpt_meta["train_epochs"],
                train_git_commit=validated_ckpt_meta["train_git_commit"],
                repo_root=Path(__file__).resolve().parent,
                fit_sha256=fit_sha_arg,
                dev_tune_sha256=tune_sha_arg,
            )
            allow_dev_decide = True
            logger.info(
                "LOCKED CONFIG VERIFIED for dev-decide: file=%s control=%s seed=%s "
                "strength=%s m_max=%s ckpt_sha256=%s",
                locked_config_path,
                validated_ckpt_meta["control"],
                validated_ckpt_meta["seed"],
                validated_ckpt_meta["margin_strength"],
                validated_ckpt_meta["margin_max"],
                validated_ckpt_meta["checkpoint_sha256"],
            )

    try:
        # Keep training-only dependencies out of import/help/dry-run code paths.
        from model.tbps_model_MoE import clip_vitb

        preloaded_eval_model = None
        if eval_only and config.experiment.eval_seed is not None:
            if not is_master():
                return None
            preloaded_eval_model = clip_vitb(
                config, _resume_num_classes(resume_path, config))
            load_resume_weights(preloaded_eval_model, resume_path,
                                config.experiment.use_ema, logger)
            preloaded_eval_model.to(config.device)
            # Explicit opt-in only: load -> reset -> create loaders. The
            # baseline construction order below is retained when seed is None.
            set_evaluation_seed(True, config.experiment.eval_seed, logger)
        config._runtime_eval_only = eval_only
        config._runtime_allow_test_sanity = allow_test_sanity
        config._runtime_allow_dev_decide = allow_dev_decide
        config._runtime_final_full_train = final_full_train
        config._runtime_split_ids_path = effective_split_ids
        config._runtime_split_ids_info = split_ids_info
        config._runtime_logger = logger
        try:
            dataloader = build_pedes_data(config)
        finally:
            for attr in (
                "_runtime_eval_only",
                "_runtime_allow_test_sanity",
                "_runtime_allow_dev_decide",
                "_runtime_final_full_train",
                "_runtime_split_ids_path",
                "_runtime_split_ids_info",
                "_runtime_logger",
            ):
                if hasattr(config, attr):
                    delattr(config, attr)
        split_hashes = dataloader.get("split_hashes", {})
        if experiment is not None and split_hashes:
            experiment.write_split_hashes(split_hashes)
            logger.info("SPLIT SHA256: %s", json.dumps(split_hashes, ensure_ascii=False))
        apply_test_loader_override(config, dataloader, cli_overrides)
        train_loader = dataloader['train_loader']
        assert_training_batch_size(config, train_loader)
        logger.info(
            "DataLoader batch_size verified: expected=%s, actual=%s",
            config.data.batch_size,
            train_loader.batch_size,
        )
        if dataloader.get('test_loader') is not None:
            logger.info(
                "Evaluation DataLoader batch_size: config=%s, actual=%s",
                config.data.test_batch_size,
                dataloader['test_loader'].batch_size,
            )
        if needs_attr_table:
            attr_table_obj = AttributeLookupTable.from_file(config.experiment.margin_attr_table)
            train_ann_disk_path = split_hashes["train"]["path"]
            train_ann_records = json.loads(Path(train_ann_disk_path).read_text(encoding="utf-8"))
            train_image_paths = [entry["file_path"] for entry in train_ann_records]
            attr_table_verification = attr_table_obj.validate_coverage(train_image_paths)
            logger.info(
                "ATTRIBUTE TABLE VERIFIED: path=%s sha256=%s coverage=%d/%d (%.2f%%)",
                attr_table_verification["path"],
                attr_table_verification["sha256"],
                attr_table_verification["covered_images"],
                attr_table_verification["total_train_images"],
                attr_table_verification["coverage_rate"] * 100.0,
            )
        if eval_only and resume_path is not None:
            try:
                num_classes = _resume_num_classes(resume_path, config)
            except ValueError:
                num_classes = len(train_loader.dataset.person2text)
        else:
            num_classes = len(train_loader.dataset.person2text)
        config.num_classes = num_classes

        meters = {
            "loss": AverageMeter(),
            "itc_loss": AverageMeter(),
            "itc_tse_loss": AverageMeter(),
            "view_loss": AverageMeter(),
            "view_acc": AverageMeter(),
            "sdm_loss": AverageMeter(),
            "tal_loss": AverageMeter(),
            "ortho_loss": AverageMeter(),
            "ritc_loss": AverageMeter(),
            "ritc_tse_loss": AverageMeter(),
            "balance_loss": AverageMeter(),
            "router_z_loss": AverageMeter(),
            "id_loss": AverageMeter(),
            "bridge_cv_loss": AverageMeter(),
            "bridge_tg_loss": AverageMeter(),
        }
        if config.experiment.dhn_margin > 0:
            meters["dhn_hard_ratio"] = AverageMeter()
        margin_active = (
            getattr(config.experiment, "margin_mode", "A0") != "A0"
            and float(getattr(config.experiment, "margin_strength", 0.0)) > 0.0
        )
        margin_diag_keys = (
            "margin_nonzero_ratio",
            "margin_nonzero_mean",
            "margin_max",
            "margin_sum",
            "margin_at_cap_ratio",
            "margin_at_cap_of_nonzero_ratio",
            "margin_top10_sim_share",
            "margin_top10_sim_share_i2t",
            "margin_top10_sim_share_t2i",
            "margin_top10_sim_share_tse",
            "top_neg_disagree_a4_a5",
            "top_neg_disagree_a4_a6",
            "top_neg_disagree_a5_a6",
            "top_neg_disagree_any",
            "top_neg_disagree_a4_a5_i2t",
            "top_neg_disagree_a4_a5_t2i",
            "top_neg_disagree_a4_a6_i2t",
            "top_neg_disagree_a4_a6_t2i",
            "top_neg_disagree_a5_a6_i2t",
            "top_neg_disagree_a5_a6_t2i",
            "top_neg_disagree_set_a4_a5",
            "top_neg_disagree_set_a4_a6",
            "top_neg_disagree_set_a5_a6",
            "a8_c_mean_global",
            "a8_c_mean_tse",
        )
        if margin_active:
            for mkey in margin_diag_keys:
                meters[mkey] = AverageMeter()
        if config.experiment.nrw_mode != 'off':
            meters.update({
                "nrw_w_mean_aerial": AverageMeter(),
                "nrw_w_mean_ground": AverageMeter(),
                "nrw_mu_aerial": AverageMeter(),
                "nrw_mu_ground": AverageMeter(),
            })

        # model
        model = (clip_vitb(config, num_classes) if preloaded_eval_model is None
                 else preloaded_eval_model)
        if eval_only:
            if not is_master():
                return None
            if preloaded_eval_model is None:
                load_resume_weights(
                    model,
                    resume_path,
                    config.experiment.use_ema,
                    logger,
                )
                model.to(config.device)
            if config.experiment.eval_seed is None:
                logger.info("EVAL RNG: Python random, NumPy, torch CPU/CUDA, "
                            "DataLoader worker/base_seed; image router=%s; "
                            "startup misc.seed=%s (no eval-only reset)",
                            config.experiment.eval_router_mode, config.misc.seed)
            if allow_dev_decide:
                save_sim_flag = bool(getattr(config.experiment, "eval_save_sim", True))
                eval_result = evaluate_and_export(
                    model,
                    dataloader['test_loader'],
                    config.experiment.text_length,
                    config.device,
                    output_dir=evaluation_output_dir,
                    split_name="dev_decide",
                    save_sim=save_sim_flag,
                    sim_dtype=dump_sim_dtype,
                    logger=logger,
                )
                reranked_result, csls_result = None, None
            else:
                eval_result, reranked_result, csls_result = evaluate_model(
                    model,
                    dataloader['test_loader'],
                    config,
                    logger,
                    output_dir=evaluation_output_dir,
                    dump_sim=dump_sim,
                    dump_sim_dtype=dump_sim_dtype,
                    dump_checkpoint_path=resume_path,
                    dump_exp_name=exp_name,
                )
            log_evaluation_results(
                logger,
                eval_result,
                reranked_result,
                csls_result,
            )
            torch.cuda.empty_cache()
            if experiment is not None and experiment.enabled:
                if (config.experiment.eval_seed is not None
                        or config.experiment.eval_router_mode != "gumbel"):
                    with (experiment.directory / "evaluation_revision.json").open("w", encoding="utf-8") as handle:
                        json.dump({"eval_seed": config.experiment.eval_seed,
                                   "eval_router_mode": config.experiment.eval_router_mode,
                                   "original": eval_result, "reranked": reranked_result,
                                   "csls": csls_result}, handle, indent=2)
                eval_metrics_payload = {
                    "mode": "eval_only",
                    "exp_name": exp_name,
                    "seed": config.misc.seed,
                    "resume_path": str(Path(resume_path).expanduser().resolve()) if resume_path else None,
                    "allow_test_sanity": bool(allow_test_sanity),
                    "allow_dev_decide": bool(allow_dev_decide),
                    "locked_config_path": str(Path(locked_config_path).expanduser().resolve()) if locked_config_path else None,
                    "locked_config_verified": validated_locked_payload is not None,
                    "locked_checkpoint_meta": validated_ckpt_meta,
                    "split_ids_file": split_ids_info["path"],
                    "split_ids_sha256": split_ids_info["sha256"],
                    "split_ids_is_custom": split_ids_info["is_custom"],
                    "split_hashes": split_hashes,
                    "original": eval_result,
                    "reranked": reranked_result,
                    "csls": csls_result,
                }
                if allow_dev_decide:
                    eval_metrics_payload["dev_decide"] = eval_result
                experiment.write_metrics_json(eval_metrics_payload)
            return {
                'original': eval_result,
                'reranked': reranked_result,
                'csls': csls_result,
            }

        model.to(config.device)
        model, load_result = load_checkpoint(model, config)
        validate_checkpoint_mapping(load_result, config)

        if is_using_distributed():
            ddp_kwargs = {"find_unused_parameters": True}
            if str(config.device).startswith("cuda"):
                ddp_kwargs["device_ids"] = [config.device]
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                **ddp_kwargs,
            )

        model_without_ddp = model.module if hasattr(model, "module") else model
        model_ema = None
        if config.experiment.use_ema and is_master():
            model_ema = ModelEMA(
                model_without_ddp,
                config.experiment.ema_decay,
            )
            if config.model.ckpt_type == 'saved':
                saved_checkpoint = torch.load(
                    os.path.join(
                        config.model.saved_path,
                        'checkpoint_best.pth',
                    ),
                    map_location='cpu',
                    weights_only=False,
                )
                if 'model_ema' in saved_checkpoint:
                    model_ema.load_state_dict(saved_checkpoint['model_ema'])
                    logger.info("Restored model EMA from saved checkpoint")
                else:
                    logger.warning(
                        "Saved checkpoint has no model_ema; initialized EMA "
                        "from the restored model weights"
                    )
                del saved_checkpoint

        config.schedule.niter_per_ep = len(train_loader)
        validate_itc_multiprocess(config)
        if config.experiment.itc_block_size > 0:
            global_batch_size = train_loader.batch_size * get_world_size()
            block_size = config.experiment.itc_block_size
            logger.info("ITC block size=%s, blocks per global batch=%s", block_size,
                        (global_batch_size + block_size - 1) // block_size)
        lr_schedule = cosine_scheduler(config)
        optimizer = build_optimizer(config, model)

        it = 0
        use_cuda_amp = str(config.device).startswith("cuda") and torch.cuda.is_available()
        scaler = torch.cuda.amp.GradScaler()
        for epoch in range(config.schedule.epoch):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            if is_using_distributed():
                dataloader['train_sampler'].set_epoch(epoch)

            start_time = time.time()
            for meter in meters.values():
                meter.reset()
            model.train()

            for i, batch in enumerate(train_loader):
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr_schedule[it] * param_group['ratio']

                if epoch == 0:
                    alpha = config.model.softlabel_ratio * min(1.0, i / len(train_loader))
                else:
                    alpha = config.model.softlabel_ratio

                autocast_ctx = (
                    torch.autocast(device_type='cuda')
                    if use_cuda_amp
                    else nullcontext()
                )
                with autocast_ctx:
                    if config.experiment.nrw_mode == 'off':
                        ret = model(batch, alpha, training=True)
                    else:
                        ret = model(batch, alpha, training=True, epoch=epoch)
                    loss = sum([v for k, v in ret.items() if "loss" in k])

                batch_size = batch['image'].shape[0]
                meters['loss'].update(loss.item(), batch_size)
                meters['itc_loss'].update(ret.get('itc_loss', 0), batch_size)
                meters['itc_tse_loss'].update(ret.get('itc_tse_loss', 0), batch_size)
                meters['sdm_loss'].update(
                    ret['sdm_loss'].item() if 'sdm_loss' in ret else 0,
                    batch_size,
                )
                meters['tal_loss'].update(
                    ret['tal_loss'].item() if 'tal_loss' in ret else 0,
                    batch_size,
                )
                meters['view_loss'].update(ret.get('view_loss', 0), batch_size)
                meters['ortho_loss'].update(ret.get('ortho_loss', 0), batch_size)
                meters['view_acc'].update(ret.get('view_acc', 0), batch_size)
                meters['ritc_loss'].update(ret.get('ritc_loss', 0), batch_size)
                meters['ritc_tse_loss'].update(ret.get('ritc_tse_loss', 0), batch_size)
                meters['balance_loss'].update(ret.get('balance_loss', 0), batch_size)
                meters['router_z_loss'].update(ret.get('router_z_loss', 0), batch_size)
                meters['id_loss'].update(ret.get('id_loss', 0), batch_size)
                meters['bridge_cv_loss'].update(ret.get('bridge_cv_loss', 0), batch_size)
                meters['bridge_tg_loss'].update(ret.get('bridge_tg_loss', 0), batch_size)
                if config.experiment.dhn_margin > 0:
                    meters['dhn_hard_ratio'].update(
                        ret['dhn_hard_ratio'].item(),
                        batch_size,
                    )
                if margin_active:
                    for mkey in margin_diag_keys:
                        if mkey in ret:
                            meters[mkey].update(ret[mkey], 1)
                if config.experiment.nrw_mode != 'off':
                    meters['nrw_w_mean_aerial'].update(ret['nrw_w_mean_aerial'], batch_size)
                    meters['nrw_w_mean_ground'].update(ret['nrw_w_mean_ground'], batch_size)
                    meters['nrw_mu_aerial'].update(ret['nrw_mu_aerial'], batch_size)
                    meters['nrw_mu_ground'].update(ret['nrw_mu_ground'], batch_size)

                scaler.scale(loss).backward()
                if debug_max_iters:
                    # Debug-only observation of unscaled gradients; the formal
                    # scheduler and alpha ramp above are never rebuilt from N.
                    scaler.unscale_(optimizer)
                    debug_scale_before = scaler.get_scale()
                    debug_trace = _debug_iteration_trace(
                        config, optimizer, ret, loss, debug_updates + 1, it, epoch, alpha)
                if model_ema is None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    scale_before_step = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer_step_succeeded = (
                        scaler.get_scale() >= scale_before_step
                    )
                    model_ema.update(
                        model_without_ddp,
                        update_parameters=optimizer_step_succeeded,
                    )
                model.zero_grad()
                optimizer.zero_grad()
                it += 1
                if debug_max_iters:
                    if scaler.get_scale() >= debug_scale_before:
                        debug_updates += 1
                        logger.info("DEBUG ITER %s", json.dumps(debug_trace, sort_keys=True))
                    else:
                        logger.info("DEBUG SKIPPED overflow at iteration=%s", it)
                    if debug_updates >= debug_max_iters:
                        debug_stopped = True
                        break

                if (i + 1) % config.log.print_period == 0:
                    info_str = f"Epoch[{epoch + 1}] Iteration[{i + 1}/{len(train_loader)}]"
                    for key, meter in meters.items():
                        if meter.val != 0:
                            info_str += f", {key}: {meter.val:.4f}"
                    info_str += f", Base Lr: {param_group['lr']:.2e}"
                    logger.info(info_str)

            if debug_stopped:
                epoch_peak_alloc_gb, epoch_peak_reserved_gb = _cuda_peak_memory_gb()
                full_peak_alloc_gb = max(full_peak_alloc_gb, epoch_peak_alloc_gb)
                full_peak_reserved_gb = max(full_peak_reserved_gb, epoch_peak_reserved_gb)
                logger.info("DEBUG STOPPED after %s optimizer updates; skipping "
                            "partial-epoch evaluation and normal checkpoint saves", debug_updates)
                break

            if is_master():
                end_time = time.time()
                time_per_batch = (end_time - start_time) / (i + 1)
                logger.info(
                    "Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]".format(
                        epoch + 1,
                        time_per_batch,
                        train_loader.batch_size / max(time_per_batch, 1e-9),
                    )
                )

                eval_result = None
                reranked_result = None
                csls_result = None
                rank_1 = 0.0
                if dataloader.get('test_loader') is not None:
                    ema_context = (
                        model_ema.average_parameters(model_without_ddp)
                        if model_ema is not None
                        else nullcontext()
                    )
                    with ema_context:
                        eval_result, reranked_result, csls_result = evaluate_model(
                            model_without_ddp,
                            dataloader['test_loader'],
                            config,
                            logger,
                            output_dir=evaluation_output_dir,
                            dump_sim=dump_sim,
                            dump_sim_dtype=dump_sim_dtype,
                            dump_exp_name=exp_name,
                        )
                    rank_1, rank_5, rank_10, map = (
                        eval_result['r1'],
                        eval_result['r5'],
                        eval_result['r10'],
                        eval_result['mAP'],
                    )
                    log_evaluation_results(
                        logger,
                        eval_result,
                        reranked_result,
                        csls_result,
                    )
                    torch.cuda.empty_cache()

            epoch_peak_alloc_gb, epoch_peak_reserved_gb = _cuda_peak_memory_gb()
            full_peak_alloc_gb = max(full_peak_alloc_gb, epoch_peak_alloc_gb)
            full_peak_reserved_gb = max(
                full_peak_reserved_gb,
                epoch_peak_reserved_gb,
            )
            completed_epochs = epoch + 1
            logger.info(
                "Epoch %s peak CUDA memory: allocated=%.3f GiB, reserved=%.3f GiB",
                epoch + 1,
                epoch_peak_alloc_gb,
                epoch_peak_reserved_gb,
            )

            if is_master():
                epoch_time_sec = time.time() - start_time
                if experiment is not None and eval_result is not None:
                    append_metrics(
                        experiment,
                        epoch + 1,
                        eval_result,
                        meters['loss'].avg,
                        epoch_time_sec,
                        epoch_peak_alloc_gb,
                        epoch_peak_reserved_gb,
                        reranked_result,
                        csls_result,
                    )
                if eval_result is not None and (best_metrics is None or best_metrics['r1'] < rank_1):
                    best_metrics = {
                        'r1': rank_1,
                        'r5': rank_5,
                        'r10': rank_10,
                        'mAP': map,
                    }
                    best_metrics_epoch = epoch
                if margin_active:
                    ep_margin_stat = {
                        "epoch": epoch + 1,
                        "nonzero_ratio_mean": meters["margin_nonzero_ratio"].avg,
                        "nonzero_mean_avg": meters["margin_nonzero_mean"].avg,
                        "margin_max_avg": meters["margin_max"].avg,
                        "margin_sum_total": meters["margin_sum"].sum,
                        "margin_sum_per_batch": meters["margin_sum"].avg,
                        "at_cap_ratio_mean": meters["margin_at_cap_ratio"].avg,
                        "at_cap_of_nonzero_ratio_mean": meters["margin_at_cap_of_nonzero_ratio"].avg,
                    }
                    for extra_k in (
                        "margin_top10_sim_share",
                        "margin_top10_sim_share_i2t",
                        "margin_top10_sim_share_t2i",
                        "margin_top10_sim_share_tse",
                        "top_neg_disagree_a4_a5",
                        "top_neg_disagree_a4_a6",
                        "top_neg_disagree_a5_a6",
                        "top_neg_disagree_any",
                        "top_neg_disagree_a4_a5_i2t",
                        "top_neg_disagree_a4_a5_t2i",
                        "top_neg_disagree_a4_a6_i2t",
                        "top_neg_disagree_a4_a6_t2i",
                        "top_neg_disagree_a5_a6_i2t",
                        "top_neg_disagree_a5_a6_t2i",
                        "top_neg_disagree_set_a4_a5",
                        "top_neg_disagree_set_a4_a6",
                        "top_neg_disagree_set_a5_a6",
                        "a8_c_mean_global",
                        "a8_c_mean_tse",
                    ):
                        if meters[extra_k].count > 0:
                            ep_margin_stat[extra_k] = meters[extra_k].avg
                    margin_stats_by_epoch.append(ep_margin_stat)
                    extra_summary = ""
                    if "margin_top10_sim_share" in ep_margin_stat:
                        extra_summary += (
                            f" top10_share={ep_margin_stat['margin_top10_sim_share']:.4f}"
                        )
                    if "top_neg_disagree_any" in ep_margin_stat:
                        extra_summary += (
                            f" disagree(45/46/56/any)="
                            f"{ep_margin_stat['top_neg_disagree_a4_a5']:.3f}/"
                            f"{ep_margin_stat['top_neg_disagree_a4_a6']:.3f}/"
                            f"{ep_margin_stat['top_neg_disagree_a5_a6']:.3f}/"
                            f"{ep_margin_stat['top_neg_disagree_any']:.3f}"
                        )
                    if "a8_c_mean_global" in ep_margin_stat:
                        extra_summary += (
                            f" a8_c(g/tse)={ep_margin_stat['a8_c_mean_global']:.4f}/"
                            f"{ep_margin_stat.get('a8_c_mean_tse', 0.0):.4f}"
                        )
                    logger.info(
                        "Epoch %s margin stats (%s): nonzero_ratio=%.4f at_cap=%.4f "
                        "nonzero_mean=%.5f max=%.5f sum_total=%.2f%s",
                        epoch + 1,
                        config.experiment.margin_mode,
                        ep_margin_stat["nonzero_ratio_mean"],
                        ep_margin_stat["at_cap_ratio_mean"],
                        ep_margin_stat["nonzero_mean_avg"],
                        ep_margin_stat["margin_max_avg"],
                        ep_margin_stat["margin_sum_total"],
                        extra_summary,
                    )
                if eval_result is not None and best_rank_1 < rank_1:
                    best_rank_1 = rank_1
                    best_epoch = epoch
                    if getattr(config.experiment, "save_best", True):
                        config.misc.train_git_commit = _safe_current_git_commit()
                        save_obj = {
                            'model': model_without_ddp.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'config': config,
                        }
                        if model_ema is not None:
                            save_obj['model_ema'] = model_ema.state_dict()
                        torch.save(
                            save_obj,
                            os.path.join(config.model.saved_path, 'checkpoint_debug_best.pth'
                                         if debug_max_iters else 'checkpoint_best.pth'),
                        )
                        del save_obj

        if (config.experiment.save_last and not debug_max_iters and is_master()
                and completed_epochs == config.schedule.epoch):
            config.misc.train_git_commit = _safe_current_git_commit()
            save_obj = {"model": model_without_ddp.state_dict(),
                        "optimizer": optimizer.state_dict(), "config": config,
                        "epoch": completed_epochs}
            if model_ema is not None:
                save_obj["model_ema"] = model_ema.state_dict()
            last_checkpoint_path = Path(config.model.saved_path) / "checkpoint_last.pth"
            torch.save(save_obj, last_checkpoint_path)
            digest = hashlib.sha256()
            with last_checkpoint_path.open("rb") as ckpt_f:
                for block in iter(lambda: ckpt_f.read(1024 * 1024), b""):
                    digest.update(block)
            last_checkpoint_sha256 = digest.hexdigest()
            logger.info(
                "Saved last-epoch checkpoint: %s (sha256=%s)",
                last_checkpoint_path,
                last_checkpoint_sha256,
            )

        # Post-training evaluation using strictly the LAST-epoch weights on dev-tune ONLY.
        # dev-decide is strictly forbidden during training and must be run via standalone --eval_only --locked_config.
        if not debug_stopped and is_master():
            dev_tune_loader = dataloader.get("dev_tune_loader")
            save_sim_flag = bool(getattr(config.experiment, "eval_save_sim", True))
            if dev_tune_loader is not None:
                ema_context = (
                    model_ema.average_parameters(model_without_ddp)
                    if model_ema is not None
                    else nullcontext()
                )
                with ema_context:
                    final_dev_results["dev_tune"] = evaluate_and_export(
                        model_without_ddp,
                        dev_tune_loader,
                        config.experiment.text_length,
                        config.device,
                        output_dir=evaluation_output_dir,
                        split_name="dev_tune",
                        save_sim=save_sim_flag,
                        sim_dtype=dump_sim_dtype,
                        logger=logger,
                    )
                    torch.cuda.empty_cache()

    except torch.cuda.OutOfMemoryError:
        current_alloc_gb, current_reserved_gb = _cuda_peak_memory_gb()
        full_peak_alloc_gb = max(full_peak_alloc_gb, current_alloc_gb)
        full_peak_reserved_gb = max(full_peak_reserved_gb, current_reserved_gb)
        actual_batch_size = (
            train_loader.batch_size
            if train_loader is not None
            else config.data.batch_size
        )
        logger.exception(
            "CUDA OOM: batch_size=%s, completed_epochs=%s, "
            "peak_mem_alloc_gb=%.3f, peak_mem_reserved_gb=%.3f",
            actual_batch_size,
            completed_epochs,
            full_peak_alloc_gb,
            full_peak_reserved_gb,
        )
        if is_master() and experiment is not None:
            experiment.write_final_results(
                best_metrics_epoch + 1 if best_metrics_epoch is not None else None,
                best_metrics,
                time.time() - training_start_time,
                full_peak_alloc_gb,
                full_peak_reserved_gb,
                completed_epochs,
                run_status="cuda_oom",
            )
        raise

    total_training_time_sec = time.time() - training_start_time
    if is_master() and experiment is not None:
        experiment.write_final_results(
            best_metrics_epoch + 1 if best_metrics_epoch is not None else None,
            best_metrics,
            total_training_time_sec,
            full_peak_alloc_gb,
            full_peak_reserved_gb,
            completed_epochs,
            run_status="debug_stopped" if debug_stopped else "completed",
        )
        _append_revision_completion(experiment, debug_max_iters, debug_updates,
                                    last_checkpoint_path)
        experiment.write_metrics_json({
            "mode": "train",
            "exp_name": exp_name,
            "seed": config.misc.seed,
            "run_status": "debug_stopped" if debug_stopped else "completed",
            "completed_epochs": completed_epochs,
            "total_training_time_sec": total_training_time_sec,
            "peak_mem_alloc_gb": full_peak_alloc_gb,
            "peak_mem_reserved_gb": full_peak_reserved_gb,
            "margin": {
                "mode": getattr(config.experiment, "margin_mode", "A0"),
                "strength": float(getattr(config.experiment, "margin_strength", 0.0)),
                "max": float(getattr(config.experiment, "margin_max", 0.0)),
                "attr_table": getattr(config.experiment, "margin_attr_table", None),
                "attr_table_sha256": (
                    attr_table_verification["sha256"] if attr_table_verification else None
                ),
                "attr_table_coverage": (
                    attr_table_verification["coverage_rate"] if attr_table_verification else None
                ),
                "attr_table_verification": attr_table_verification,
                "shuffle_seed": int(getattr(config.experiment, "margin_shuffle_seed", 0)),
                "stats_by_epoch": margin_stats_by_epoch,
            },
            "split_ids_file": split_ids_info["path"],
            "split_ids_sha256": split_ids_info["sha256"],
            "split_ids_is_custom": split_ids_info["is_custom"],
            "final_full_train": bool(final_full_train),
            "split_hashes": split_hashes,
            "last_checkpoint_path": str(last_checkpoint_path.resolve()) if last_checkpoint_path else None,
            "last_checkpoint_sha256": last_checkpoint_sha256,
            "eval_last_epoch": final_dev_results,
            "best_monitor_epoch": best_metrics_epoch + 1 if best_metrics_epoch is not None else None,
            "best_monitor_metrics": best_metrics,
        })
    if debug_stopped:
        return {"run_status": "debug_stopped", "optimizer_updates": debug_updates}
    print(f"best Acc@1: {best_rank_1} at epoch {best_epoch + 1}")


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.eval_only and args.resume is None:
        parser.error("--eval_only requires --resume PATH")
    if args.resume is not None and not args.eval_only:
        parser.error("--resume is currently supported only with --eval_only")
    if args.allow_test_sanity and not args.eval_only:
        parser.error("--allow_test_sanity is ONLY permitted together with --eval_only")
    if args.locked_config is not None and not args.eval_only:
        parser.error("--locked_config is ONLY permitted together with --eval_only")
    if args.dev_decide_anno_file is not None and not args.eval_only:
        parser.error(
            "--dev_decide_anno_file is strictly forbidden during training; "
            "evaluate dev-decide separately with --eval_only and --locked_config"
        )
    if args.final_full_train:
        if args.eval_only:
            parser.error("--final_full_train cannot be combined with --eval_only")
        if args.dev_tune_anno_file is not None or args.dev_decide_anno_file is not None:
            parser.error(
                "--final_full_train forbids passing --dev_tune_anno_file or --dev_decide_anno_file"
            )
    config, overrides = resolve_runtime_config(args)
    if not args.eval_only and getattr(config, "dev_decide_anno_file", None):
        parser.error(
            "config.dev_decide_anno_file must be unset/null during training; "
            "evaluate dev-decide separately with --eval_only and --locked_config"
        )
    if args.final_full_train and (
        getattr(config, "dev_tune_anno_file", None)
        or getattr(config, "dev_decide_anno_file", None)
    ):
        parser.error(
            "--final_full_train requires config.dev_tune_anno_file and "
            "config.dev_decide_anno_file to be unset/null"
        )
    if (
        not args.eval_only
        and not args.final_full_train
        and not getattr(config, "dev_tune_anno_file", None)
        and (
            ("dev_tune_anno_file" in parse_config(args.config))
            or args.train_anno_file is not None
        )
    ):
        parser.error(
            "normal training requires --dev_tune_anno_file (or config.dev_tune_anno_file); "
            "pass --final_full_train only for post-lock full training on official train_reid.json"
        )
    if (
        not args.eval_only
        and getattr(config.experiment, "margin_mode", "A0") in IMAGE_PROB_MARGIN_MODES
        and float(getattr(config.experiment, "margin_strength", 0.0)) > 0.0
        and not getattr(config.experiment, "margin_attr_table", None)
    ):
        parser.error(
            f"--margin_mode {config.experiment.margin_mode} with "
            f"--margin_strength {config.experiment.margin_strength} > 0 requires --margin_attr_table PATH"
        )
    dataset_name = str(getattr(config, "dataset_name", "TAG-PEDES"))
    if dataset_name.lower().replace("_", "-") not in (
        "tag-pedes",
        "tagpedes",
    ):
        if any(config.experiment[key] != default_value for key, default_value in
               REVISION_CONFIG_DEFAULTS.items()):
            parser.error("Round A switches require a TAG-PEDES config; external runtime is unchanged")
        if args.dry_run:
            parser.error("--dry_run is not supported for external datasets; use --smoke")
        if args.smoke is not None and args.smoke < 1:
            parser.error("--smoke N requires a positive number of training steps")
        if args.smoke_save_checkpoint and args.smoke is None:
            parser.error("--smoke_save_checkpoint requires --smoke [N]")
        from datasets.external.runtime import run_external

        return run_external(
            config,
            cli_overrides=overrides,
            config_path=args.config,
            eval_only=args.eval_only,
            resume_path=args.resume,
            exp_name=args.exp_name,
            external_split=args.external_split,
            smoke=args.smoke,
            smoke_save_checkpoint=args.smoke_save_checkpoint,
            quiet_metrics=args.quiet_metrics,
            output_root=args.output_dir,
            argv=argv,
        )
    if (
        args.external_split is not None
        or args.smoke is not None
        or args.smoke_save_checkpoint
        or args.quiet_metrics
    ):
        parser.error(
            "--external_split, --smoke, --smoke_save_checkpoint, and "
            "--quiet_metrics require an external dataset config"
        )
    if config.experiment.dhn_margin < 0:
        parser.error("dhn_margin must be non-negative")
    if float(getattr(config.experiment, "margin_strength", 0.0)) < 0:
        parser.error("margin_strength must be non-negative")
    if float(getattr(config.experiment, "margin_max", 0.0)) < 0:
        parser.error("margin_max must be non-negative")
    if (
        getattr(config.experiment, "margin_mode", "A0") != "A0"
        and float(getattr(config.experiment, "margin_strength", 0.0)) > 0
        and config.experiment.dhn_margin > 0
    ):
        parser.error("cannot combine --dhn_margin > 0 with non-A0 --margin_mode")
    if config.experiment.itc_block_size < 0:
        parser.error("itc_block_size must be non-negative")
    if config.experiment.debug_max_iters < 0:
        parser.error("debug_max_iters must be non-negative")
    if config.experiment.eval_router_mode not in ("gumbel", "argmax"):
        parser.error("eval_router_mode must be gumbel or argmax")
    if config.experiment.rerank:
        if config.experiment.rerank_k1 < 1:
            parser.error("rerank_k1 must be positive")
        if not 1 <= config.experiment.rerank_k2 <= config.experiment.rerank_k1 + 1:
            parser.error("rerank_k2 must be in [1, rerank_k1 + 1]")
        if not 0.0 <= config.experiment.rerank_lambda <= 1.0:
            parser.error("rerank_lambda must be in [0, 1]")
    if config.experiment.csls and config.experiment.csls_k < 1:
        parser.error("csls_k must be positive")
    if (
        config.experiment.csls
        and config.experiment.csls_mode not in ("query", "gallery")
    ):
        parser.error("csls_mode must be 'query' or 'gallery'")

    try:
        experiment_directory, path_override = configure_experiment(config, args)
    except ExperimentDirectoryConflict as exc:
        parser.error(str(exc))
    if path_override is not None:
        overrides.append(path_override)

    if args.dry_run:
        rank = environment_rank()
        logger = setup_logger('TAG', distributed_rank=rank)
        logger.propagate = False
        experiment = ExperimentArchive(
            experiment_directory,
            enabled=rank == 0,
        )
        experiment.write_pre_run(config, args.config)
        if experiment.enabled:
            add_file_handler(logger, experiment.directory)
        log_cli_overrides(logger, overrides, config)
        logger.info(f'\n{config}')
        logger.info("Dry run complete; training was not started.")
        return 0

    # Match the baseline import-before-seeding order for actual training runs.
    import model.tbps_model_MoE as tbps_model_module

    init_distributed_mode(config)
    validate_itc_multiprocess(config)
    configure_backbone = getattr(
        tbps_model_module,
        'configure_backbone_from_checkpoint',
        None,
    )
    if configure_backbone is not None:
        configure_backbone(
            config,
            checkpoint_path=args.resume if args.eval_only else None,
        )
    set_seed(config)
    archive_eval_only = (
        args.output_dir is not None or args.exp_name is not None
        or config.experiment.eval_seed is not None
        or config.experiment.eval_router_mode != "gumbel"
    )
    experiment = ExperimentArchive(
        experiment_directory,
        enabled=is_master() and (not args.eval_only or archive_eval_only),
    )
    run(
        config,
        experiment=experiment,
        cli_overrides=overrides,
        config_path=args.config,
        eval_only=args.eval_only,
        resume_path=args.resume,
        dump_sim=args.dump_sim,
        dump_sim_dtype=args.dump_sim_dtype,
        exp_name=args.exp_name,
        allow_test_sanity=args.allow_test_sanity,
        locked_config_path=args.locked_config,
        final_full_train=args.final_full_train,
        split_ids_file=args.split_ids_file,
    )
    return 0


if __name__ == '__main__':
    main()
