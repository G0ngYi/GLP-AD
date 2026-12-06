"""
Loads the model entirely from local cache (~/.cache/torch/hub/...).
No network access needed — bypasses torch.hub.load entirely.

Usage:
    from dinov2_adapter import DINOv2Wrapper
    model = DINOv2Wrapper(device='cuda')
    out = model.encode_image(image, [6, 12, 18, 24])
"""

from __future__ import annotations

import os
import sys
import torch
import torch.nn as nn


class _VisualProxy:
    """Minimal proxy so that ``model.visual.embed_dim`` works in train.py / test.py."""

    def __init__(self, embed_dim: int, input_resolution: int):
        self.embed_dim = embed_dim
        self.input_resolution = input_resolution


def _load_dinov2_vitl14(device: str | torch.device) -> nn.Module:
    """Load DINOv2 ViT-L/14 from local cache — zero network access."""
    hub_dir = os.path.expanduser(
        "~/.cache/torch/hub/facebookresearch_dinov2_main"
    )
    ckpt_path = os.path.expanduser(
        "~/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth"
    )

    if not os.path.isdir(hub_dir):
        raise FileNotFoundError(
            f"DINOv2 code not found at {hub_dir}. "
            "Clone it first: git clone https://github.com/facebookresearch/dinov2.git "
            + hub_dir
        )
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"DINOv2 weights not found at {ckpt_path}. "
            "Download dinov2_vitl14_pretrain.pth first."
        )

    # Make the hub's 'dinov2' package importable
    if hub_dir not in sys.path:
        sys.path.insert(0, hub_dir)

    from dinov2.hub.backbones import dinov2_vitl14

    # Build architecture (pretrained=False → no download)
    model = dinov2_vitl14(pretrained=False)
    # Load local weights
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()
    return model


class DINOv2Wrapper(nn.Module):
    """Wraps DINOv2 ViT-L/14 and exposes a CLIP-compatible ``encode_image``."""

    def __init__(
        self,
        model_name_or_path: str = "dinov2_vitl14",
        device: str | torch.device = "cuda",
    ):
        super().__init__()

        # ------------------------------------------------------------------
        # Load backbone from local cache (no network)
        # ------------------------------------------------------------------
        if model_name_or_path.endswith(".pth"):
            # User-supplied weights file — use local hub code + custom weights
            hub_dir = os.path.expanduser(
                "~/.cache/torch/hub/facebookresearch_dinov2_main"
            )
            if hub_dir not in sys.path:
                sys.path.insert(0, hub_dir)
            from dinov2.hub.backbones import dinov2_vitl14
            backbone = dinov2_vitl14(pretrained=False)
            state_dict = torch.load(model_name_or_path, map_location="cpu")
            backbone.load_state_dict(state_dict, strict=True)
        else:
            backbone = _load_dinov2_vitl14(device)

        self.backbone = backbone
        self.backbone.to(device)
        self.backbone.eval()

        # Freeze all backbone parameters
        for p in self.backbone.parameters():
            p.requires_grad = False

        # ------------------------------------------------------------------
        self.embed_dim = 1024  # ViT-L/14
        self.visual = _VisualProxy(embed_dim=1024, input_resolution=518)

        # ------------------------------------------------------------------
        # Register forward hooks on every transformer block
        # ------------------------------------------------------------------
        _reg = getattr(self.backbone, "register_tokens", None)
        self._num_registers = 0 if _reg is None else _reg.shape[1]

        self._hook_outputs: dict[int, torch.Tensor] = {}
        for i, block in enumerate(self.backbone.blocks):
            layer_id = i + 1  # 1-indexed (CLIP convention)
            block.register_forward_hook(
                lambda _module, _input, output, lid=layer_id: self._hook_outputs.update(
                    {lid: output}
                )
            )

    # ------------------------------------------------------------------
    #  Core interface
    # ------------------------------------------------------------------

    def encode_image(
        self,
        image: torch.Tensor,
        feature_list: list[int] | None = None,
    ) -> dict:
        """Extract multi-layer patch and CLS tokens.

        Parameters
        ----------
        image : Tensor [B, 3, 518, 518]  DINOv2-normalized.
        feature_list : list[int]  ViT layer indices, e.g. [6, 12, 18, 24].

        Returns
        -------
        dict with keys 'patch_tokens_by_layer' and 'cls_tokens_by_layer'.
        """
        if feature_list is None:
            feature_list = []

        self._hook_outputs.clear()

        with torch.no_grad():
            _ = self.backbone.forward_features(image)

        norm = self.backbone.norm

        patch_tokens_by_layer: dict[int, torch.Tensor] = {}
        cls_tokens_by_layer: dict[int, torch.Tensor] = {}

        for lid in feature_list:
            hidden = norm(self._hook_outputs[lid])
            cls_tokens_by_layer[lid] = hidden[:, 0, :]
            patch_tokens_by_layer[lid] = hidden[:, 1 + self._num_registers:, :]

        return {
            "patch_tokens_by_layer": patch_tokens_by_layer,
            "cls_tokens_by_layer": cls_tokens_by_layer,
        }
