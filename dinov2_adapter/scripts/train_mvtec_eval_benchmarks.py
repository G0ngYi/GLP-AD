#!/usr/bin/env python3
"""
DINOv2 | Stage-1: Train Glocal Refiner on MVTec-AD, evaluate on industrial + medical benchmarks.

Industrial (6):  VisA, BTAD, SDD(KSDD), DAGM, DTD-Synthetic  → pixel + sample
Medical   (4):  BUSI (pixel+sample), OCT17 (sample), HIS (sample), ISBI (pixel)

Edit CONFIG below (paths, hyperparameters).  All hyperparameters mirror the CLIP
Stage-1 MVTec benchmark.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# ============================================================================
#  CONFIG
# ============================================================================

# --- Run ---
BATCH_SIZE = 8
GPU = "cuda:0"
BACKBONE = "dinov2_vitl14"
IMAGE_SIZE = 518

# --- Glocal Refiner ---
GLOCAL_LAYERS = ["6", "12", "18", "24"]
GLOCAL_DIMS = ["1024", "512", "256", "128"]

# --- PrototypeUpdate ---
UPDATE_PROJECTION = True
UPDATE_EPS_GLOBAL = True
UPDATE_EPS_LOCAL = True
UPDATE_EPS_GLOBAL_INIT = 0.08
UPDATE_EPS_LOCAL_INIT = 0.08
# Length must equal EPOCHS
UPDATE_LRS = ["8e-5", "8e-4", "3.0e-4"]

# --- Layer fusion ---
USE_LAYER_FUSION = True
LAYER_FUSION_FREEZE_EPOCHS = 1
LAYER_FUSION_LRS = ["0.0", "4.5e-3", "2e-4"]
LAYER_FUSION_LEGACY_SEG_WHILE_FROZEN = True

# --- Training (MVTec-AD) ---
MVTEC_LR = "6e-5"
MVTEC_PATH = "/root/autodl-tmp/mvtec"
TRAIN_DATASET = "mvtec"
EPOCHS = len(LAYER_FUSION_LRS)

# --- Test benchmarks --------------------------------------------------------
# Each tuple: (display_name, test_dataset, data_path, eval_metrics_str)
# eval_metrics_str: "pixel sample" | "sample" | "pixel"
TEST_BENCHMARKS: list[tuple[str, str, str, str]] = [
    # ---- Industrial (full pixel+sample) ----
    ("VisA",          "visa",              "/root/autodl-tmp/visa",                "pixel sample"),
    ("BTAD",          "btad",              "/root/autodl-tmp/btad",                "pixel sample"),
    ("SDD",           "SDD",               "/root/autodl-tmp/sdd",                 "pixel sample"),
    ("DAGM",          "DAGM_KaggleUpload", "/root/autodl-tmp/dagm",                "pixel sample"),
    ("DTD-Synthetic", "DTD",               "/root/autodl-tmp/dtd",                 "pixel sample"),
    # ---- Medical ----
    ("BUSI",          "BUSI",              "/root/autodl-tmp/Dataset_BUSI_with_GT",  "pixel sample"),
    ("OCT17",         "OCT17",             "/root/autodl-tmp/Retina_OCT2017_AD",       "sample"),
    ("Histopathology_AD", "Histopathology_AD", "/root/autodl-tmp/Histopathology_AD",   "sample"),
    ("ISBI",          "ISBI",              "/root/autodl-tmp/ISBI",                    "pixel"),
]

# --- Output layout ---
EXP_NAME = "dinov2_mvtec_train_multi_benchmark"
EXP_DIR = Path("experiments") / EXP_NAME

SKIP_TRAIN = True
CHECKPOINT_PATH: str | None = str(
    Path(__file__).resolve().parent.parent.parent / "weights" / "dinov2" / "mvtec_stage1.pth"
)

# 1 = compute Pixel-AUPRO on CPU; 0 = skip PRO (faster tests)
USE_PIXEL_PRO = True

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent


# ============================================================================
#  Helpers
# ============================================================================

def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def run_cmd(cmd: list[str], cwd: Path) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd).returncode


def update_args() -> list[str]:
    args = []
    if UPDATE_PROJECTION:
        args.append("--update_use_projection")
    else:
        args.append("--update_no_projection")
    if UPDATE_EPS_GLOBAL:
        args.extend(["--update_use_eps_global", "--update_eps_global_init", str(UPDATE_EPS_GLOBAL_INIT)])
    else:
        args.append("--update_no_eps_global")
    if UPDATE_EPS_LOCAL:
        args.extend(["--update_use_eps_local", "--update_eps_local_init", str(UPDATE_EPS_LOCAL_INIT)])
    else:
        args.append("--update_no_eps_local")
    args.extend(["--update_lrs", *UPDATE_LRS])
    return args


def fusion_args() -> list[str]:
    if not USE_LAYER_FUSION:
        return []
    args = [
        "--use_learnable_layer_fusion",
        "--layer_fusion_freeze_epochs", str(LAYER_FUSION_FREEZE_EPOCHS),
        "--layer_fusion_lrs", *LAYER_FUSION_LRS,
    ]
    if LAYER_FUSION_LEGACY_SEG_WHILE_FROZEN:
        args.append("--layer_fusion_legacy_seg_while_frozen")
    return args


def build_train_cmd(checkpoint_dir: Path) -> list[str]:
    return [
        sys.executable, "train.py",
        "--train_data_path", MVTEC_PATH,
        "--save_path", str(checkpoint_dir),
        "--train_dataset", TRAIN_DATASET,
        "--backbone", BACKBONE,
        "--image_size", str(IMAGE_SIZE),
        "--glocal_layers", *GLOCAL_LAYERS,
        "--glocal_dims", *GLOCAL_DIMS,
        *update_args(),
        *fusion_args(),
        "--epoch", str(EPOCHS),
        "--learning_rate", MVTEC_LR,
        "--batch_size", str(BATCH_SIZE),
        "--save_freq", str(EPOCHS),
        "--print_freq", "1",
        "--device", GPU,
    ]


def build_test_cmd(
    test_data_path: str,
    test_dataset: str,
    checkpoint_path: Path,
    result_dir: Path,
    eval_metrics_str: str,
) -> list[str]:
    cmd = [
        sys.executable, "test.py",
        "--test_data_path", test_data_path,
        "--checkpoint_path", str(checkpoint_path),
        "--test_dataset", test_dataset,
        "--save_path", str(result_dir),
        "--device", GPU,
    ]
    if not USE_PIXEL_PRO:
        cmd.append("--no_pixel_pro")
    if eval_metrics_str:
        cmd.extend(["--eval_metrics"] + eval_metrics_str.split())
    return cmd


def resolve_checkpoint_path(checkpoint_dir: Path) -> Path:
    if CHECKPOINT_PATH:
        return Path(CHECKPOINT_PATH).expanduser().resolve()
    return checkpoint_dir / f"epoch_{EPOCHS}.pth"


# ============================================================================
#  Main
# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DINOv2 Stage-1: Train Glocal Refiner on MVTec-AD, test on industrial + medical."
    )
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training; load existing checkpoint and run tests only")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint .pth path (default: experiments/.../epoch_N.pth)")
    return parser.parse_args()


def print_banner(skip_train: bool, checkpoint_path: Path) -> None:
    print("=" * 72)
    print("DINOv2 | Stage-1: MVTec-AD → industrial + medical benchmarks")
    print("=" * 72)
    print(f"Skip training: {skip_train}")
    print(f"Checkpoint:   {checkpoint_path}")
    print(f"Backbone:     {BACKBONE}  (image_size={IMAGE_SIZE})")
    print(f"Batch: {BATCH_SIZE}  GPU: {GPU}")
    print(f"Train: {TRAIN_DATASET} @ {MVTEC_PATH}  LR={MVTEC_LR}  Epochs={EPOCHS}")
    print(f"Glocal Refiner layers:   {' '.join(GLOCAL_LAYERS)}")
    print(f"Glocal Refiner dims:     {' '.join(GLOCAL_DIMS)}")
    print(f"PrototypeUpdate:     W={int(UPDATE_PROJECTION)}  eps_g={UPDATE_EPS_GLOBAL_INIT}  eps_l={UPDATE_EPS_LOCAL_INIT}  lrs={' '.join(UPDATE_LRS)}")
    print(f"Layer fusion: {'ON' if USE_LAYER_FUSION else 'OFF'}  freeze={LAYER_FUSION_FREEZE_EPOCHS}  lrs={' '.join(LAYER_FUSION_LRS)}")
    print(f"Pixel-AUPRO:  {int(USE_PIXEL_PRO)}")
    print(f"Test benchmarks ({len(TEST_BENCHMARKS)}):")
    for label, ds, path, metrics in TEST_BENCHMARKS:
        print(f"  {label:<20}  test_dataset={ds!r:<22}  metrics={metrics}")
    print("=" * 72)
    print()


def main() -> int:
    global CHECKPOINT_PATH
    cli = parse_args()
    skip_train = SKIP_TRAIN or cli.skip_train
    if cli.checkpoint is not None:
        CHECKPOINT_PATH = cli.checkpoint

    # Validations
    if len(UPDATE_LRS) != EPOCHS:
        print(f"ERROR: len(UPDATE_LRS)={len(UPDATE_LRS)} must equal EPOCHS={EPOCHS}", file=sys.stderr)
        return 1
    if USE_LAYER_FUSION and len(LAYER_FUSION_LRS) != EPOCHS:
        print(f"ERROR: len(LAYER_FUSION_LRS)={len(LAYER_FUSION_LRS)} must equal EPOCHS={EPOCHS}", file=sys.stderr)
        return 1

    checkpoint_dir = PROJECT_DIR / EXP_DIR / "checkpoints"
    results_root = PROJECT_DIR / EXP_DIR / "results"
    checkpoint_path = resolve_checkpoint_path(checkpoint_dir)

    print_banner(skip_train, checkpoint_path)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    # ---- Train ---------------------------------------------------------------
    if skip_train:
        if not checkpoint_path.is_file():
            log(f"SKIP_TRAIN set but checkpoint not found: {checkpoint_path}")
            return 1
        log(f"Skipping training; using checkpoint: {checkpoint_path}")
    else:
        log("Training Glocal Refiner on MVTec-AD...")
        if run_cmd(build_train_cmd(checkpoint_dir), PROJECT_DIR) != 0:
            log("Training failed.")
            return 1
        log("Training completed.")
        if not checkpoint_path.is_file():
            log(f"Checkpoint missing after training: {checkpoint_path}")
            return 1

    # ---- Test ----------------------------------------------------------------
    exit_code = 0
    for label, test_dataset, test_path, eval_metrics in TEST_BENCHMARKS:
        print()
        print("#" * 72)
        print(f"# Test: {label}  ({test_dataset})  metrics={eval_metrics}")
        print("#" * 72)
        result_dir = results_root / test_dataset / f"epoch_{EPOCHS}"
        result_dir.mkdir(parents=True, exist_ok=True)

        log(f"Testing on {label}...")
        rc = run_cmd(
            build_test_cmd(test_path, test_dataset, checkpoint_path, result_dir, eval_metrics),
            PROJECT_DIR,
        )
        if rc != 0:
            log(f"Test FAILED on {label} (exit {rc})")
            exit_code = rc
        else:
            log(f"Test completed. Logs: {result_dir}")

    print()
    print("=" * 72)
    print("All runs finished.")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Results:    {results_root}")
    print("=" * 72)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
