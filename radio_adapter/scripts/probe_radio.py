#!/usr/bin/env python3
"""
Probe the official RADIO-v2.5-l model before wiring it into GLP-AD.

Prints the model type, block count, token-layout attributes, and the output
shapes for a dummy 768x768 input.  It then instantiates :class:`RADIOWrapper`
and reports the auto-detected layout plus a multi-layer ``encode_image`` smoke
test, so any token-layout mismatch is surfaced immediately.

Usage (from the GLP-AD project root):
    python radio_adapter/scripts/probe_radio.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def _block_container_info(model):
    for attr in ("blocks",):
        cand = getattr(model, attr, None)
        if cand is not None:
            print(f"  {attr}: type={type(cand).__name__} len={len(cand)}")
            if len(cand) > 0:
                print(f"    first child: {type(list(cand.children())[0]).__name__}")
            return
    print("  blocks: NOT FOUND directly; scanning named_modules ...")
    for name, module in model.named_modules():
        if type(module).__name__ in ("ModuleList", "Sequential") and len(module) >= 12:
            print(f"    candidate container: {name!r} len={len(module)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=str, default="radio_v2.5-l")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--image-size", type=int, default=768)
    args = parser.parse_args()

    # Make the package importable when run from the project root.
    project_root = Path(__file__).resolve().parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    print("=" * 72)
    print(f"Probing RADIO  version={args.version}  device={args.device}")
    print("=" * 72)

    print("Loading model ...")
    from radio_adapter.radio_wrapper import load_radio_model

    model = load_radio_model(args.version)
    model.to(args.device)
    model.eval()
    print(f"type(model) = {type(model)}")

    attrs = [
        "blocks",
        "norm",
        "fc_norm",
        "summary_idxs",
        "num_registers",
        "register_tokens",
        "num_prefix_tokens",
        "patch_size",
    ]
    print("Attributes:")
    for a in attrs:
        v = getattr(model, a, None)
        if v is None:
            print(f"  {a}: None")
        elif hasattr(v, "shape"):
            print(f"  {a}: shape={tuple(v.shape)}")
        elif isinstance(v, (list, tuple)):
            print(f"  {a}: len={len(v)} value={v}")
        else:
            print(f"  {a}: {type(v).__name__} = {v}")

    _block_container_info(model)

    img = torch.rand(1, 3, args.image_size, args.image_size, device=args.device)
    with torch.no_grad():
        out = model(img)
    print(f"output type: {type(out)}")
    for a in ("summary", "features"):
        v = getattr(out, a, None)
        print(f"  output.{a}: {None if v is None else tuple(v.shape)}")

    print("-" * 72)
    print("Instantiating RADIOWrapper ...")
    from radio_adapter import RADIOWrapper

    wrapper = RADIOWrapper(
        model_name_or_path=args.version,
        device=args.device,
        image_size=args.image_size,
    )
    with torch.no_grad():
        d = wrapper.encode_image(img, [6, 12, 18, 24])
    print(f"layout: {wrapper._layout}")
    for lid in [6, 12, 18, 24]:
        print(
            f"  layer {lid}: "
            f"patch={tuple(d['patch_tokens_by_layer'][lid].shape)} "
            f"cls={tuple(d['cls_tokens_by_layer'][lid].shape)}"
        )

    print("=" * 72)
    print("Probe finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
