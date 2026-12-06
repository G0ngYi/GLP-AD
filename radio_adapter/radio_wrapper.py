"""
RADIO-v2.5-l wrapper -- provides the exact same interface as CLIP ``GLPAD_lib.load``
and ``dinov2_adapter.DINOv2Wrapper``.

Loads the official NVlabs RADIO model and exposes
``encode_image(image, [6, 12, 18, 24])`` returning multi-layer patch and summary
tokens.  Register tokens are stripped and the summary token(s) are used as the
CLS analog required by the Glocal Refiner and the Global Voter.

The summary/patch/register token layout is auto-calibrated on the first forward
pass by matching the hooked final-block features against the model's own
``output.summary`` / ``output.features``, so the wrapper does not hard-code the
exact RADIO token ordering.

Usage:
    from radio_adapter import RADIOWrapper
    model = RADIOWrapper(model_name_or_path="radio_v2.5-l", device="cuda")
    out = model.encode_image(image, [6, 12, 18, 24])
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn


class _VisualProxy:
    """Minimal proxy so ``model.visual.embed_dim`` works in train.py / test.py."""

    def __init__(self, embed_dim: int, input_resolution: int):
        self.embed_dim = embed_dim
        self.input_resolution = input_resolution


def _corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-token correlation (shift/scale invariant, exact under LayerNorm)."""
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    denom = a.norm(dim=-1) * b.norm(dim=-1)
    return (a * b).sum(dim=-1) / (denom + 1e-8)


RADIO_HUB_DIR = os.path.expanduser("~/.cache/torch/hub/NVlabs_RADIO_main")


def resolve_radio_repo() -> str:
    """Return a local cached copy of the RADIO repo when available.

    torch.hub.load("NVlabs/RADIO", ...) contacts github.com to resolve the
    branch, which fails on machines without github access.  Loading the already
    cached directory bypasses that network call.
    """
    if os.path.isdir(RADIO_HUB_DIR):
        return RADIO_HUB_DIR
    return "NVlabs/RADIO"


def load_radio_model(version: str = "radio_v2.5-l"):
    repo = resolve_radio_repo()
    if os.path.isdir(repo):
        # Local cached copy: bypass the github "owner/repo" resolution entirely.
        return torch.hub.load(
            repo,
            "radio_model",
            source="local",
            version=version,
            skip_validation=True,
        )
    return torch.hub.load(
        repo,
        "radio_model",
        version=version,
        skip_validation=True,
    )


class RADIOWrapper(nn.Module):
    """Wraps NVlabs RADIO and exposes a CLIP-compatible ``encode_image``."""

    def __init__(
        self,
        model_name_or_path: str = "radio_v2.5-l",
        device: str | torch.device = "cuda",
        image_size: int = 768,
    ):
        super().__init__()
        self.version = model_name_or_path
        self.image_size = image_size
        self.embed_dim = 1024  # ViT-L
        self.visual = _VisualProxy(embed_dim=1024, input_resolution=image_size)

        # Load the official RADIO model.  Network is needed on first use; after
        # that it is cached under ~/.cache/torch/hub/NVlabs_RADIO_main.
        self.backbone = load_radio_model(self.version)
        self.backbone.to(device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Locate the transformer blocks and the post-block normalization.
        self._blocks = self._find_blocks()
        self._norm = self._find_norm()

        # Register forward hooks on every block (1-indexed, CLIP convention).
        self._hook_outputs: dict[int, torch.Tensor] = {}
        for i, block in enumerate(self._blocks):
            layer_id = i + 1
            block.register_forward_hook(
                lambda _m, _in, out, lid=layer_id: self._hook_outputs.__setitem__(lid, out)
            )

        self._layout: dict | None = None

    # ------------------------------------------------------------------
    #  Structure detection
    # ------------------------------------------------------------------

    def _find_blocks(self) -> nn.Module | list:
        cand = getattr(self.backbone, "blocks", None)
        if isinstance(cand, (nn.ModuleList, nn.Sequential)):
            return cand

        # Fallback: scan for a ModuleList/Sequential of identical submodules.
        for _name, module in self.backbone.named_modules():
            if isinstance(module, (nn.ModuleList, nn.Sequential)) and len(module) >= 12:
                children = list(module.children())
                if len({type(c).__name__ for c in children}) == 1:
                    return module
        raise AttributeError(
            "Could not locate RADIO transformer blocks. "
            "Run radio_adapter/scripts/probe_radio.py and report its output."
        )

    def _find_norm(self) -> nn.Module | None:
        cand = getattr(self.backbone, "norm", None)
        if isinstance(cand, nn.Module):
            return cand
        return None

    # ------------------------------------------------------------------
    #  Token-layout calibration
    # ------------------------------------------------------------------

    def _calibrate_layout(self, out) -> dict:
        summary = out.summary
        if summary.dim() == 3:
            summary = summary.mean(dim=1)  # [B, D]
        if summary.dim() != 2:
            raise RuntimeError(f"Unexpected RADIO summary shape: {tuple(summary.shape)}")

        feat = out.features
        if feat.dim() == 4:
            B, H, W, D = feat.shape
            num_patches = H * W
            F_flat = feat.reshape(B, num_patches, D)
        elif feat.dim() == 3:
            B, num_patches, D = feat.shape
            F_flat = feat
        else:
            raise RuntimeError(f"Unexpected RADIO features shape: {tuple(feat.shape)}")

        last_id = len(self._blocks)
        hidden_last = self._hook_outputs.get(last_id)
        if hidden_last is None:
            raise RuntimeError("Hook for the final RADIO block is missing.")

        seq = hidden_last.shape[1]
        if seq < num_patches + 1:
            raise RuntimeError(
                f"Sequence length {seq} < num_patches {num_patches}; "
                "image_size may be incompatible with RADIO patch size."
            )

        # Locate the contiguous patch slice by maximizing correlation with the
        # model's own (already-normalized) output.features.
        best_start, best_score = None, -float("inf")
        for s in range(0, seq - num_patches + 1):
            score = _corr(
                hidden_last[:, s : s + num_patches, :], F_flat
            ).sum().item()
            if score > best_score:
                best_start, best_score = s, score
        if best_start is None or best_score < 0.5 * num_patches:
            raise RuntimeError(
                "RADIO token-layout calibration failed (low patch correlation). "
                "Run radio_adapter/scripts/probe_radio.py and report its output."
            )
        patch_start = best_start

        # Summary token indices: prefer the model's own summary_idxs, otherwise
        # match the single non-patch position whose feature best matches summary.
        non_patch = [
            p
            for p in range(seq)
            if p < patch_start or p >= patch_start + num_patches
        ]
        summary_idxs = None
        raw = getattr(self.backbone, "summary_idxs", None)
        if raw is not None:
            summary_idxs = [int(i) for i in raw if int(i) in non_patch]
        if not summary_idxs:
            best_p, best_c = None, -float("inf")
            for p in non_patch:
                c = _corr(hidden_last[:, p : p + 1, :], summary.unsqueeze(1)).sum().item()
                if c > best_c:
                    best_p, best_c = p, c
            summary_idxs = [best_p] if best_p is not None else []
        if not summary_idxs:
            raise RuntimeError("Could not locate RADIO summary token(s).")

        return {
            "summary_idxs": summary_idxs,
            "patch_start": patch_start,
            "patch_len": num_patches,
        }

    # ------------------------------------------------------------------
    #  Core interface
    # ------------------------------------------------------------------

    def encode_image(
        self,
        image: torch.Tensor,
        feature_list: list[int] | None = None,
    ) -> dict:
        """Extract multi-layer patch and summary tokens.

        Parameters
        ----------
        image : Tensor [B, 3, H, W] in [0, 1] (RADIO normalizes internally).
        feature_list : list[int]  ViT layer indices, e.g. [6, 12, 18, 24].

        Returns
        -------
        dict with keys 'patch_tokens_by_layer' and 'cls_tokens_by_layer'.
        """
        if feature_list is None:
            feature_list = []

        self._hook_outputs.clear()
        with torch.no_grad():
            out = self.backbone(image)

        if self._layout is None:
            self._layout = self._calibrate_layout(out)

        summary_idxs = self._layout["summary_idxs"]
        patch_start = self._layout["patch_start"]
        patch_len = self._layout["patch_len"]

        patch_tokens_by_layer: dict[int, torch.Tensor] = {}
        cls_tokens_by_layer: dict[int, torch.Tensor] = {}

        for lid in feature_list:
            hidden = self._hook_outputs[lid]
            if self._norm is not None:
                hidden = self._norm(hidden)
            # Cast to float32: RADIO weights are half-precision, while the
            # Glocal Refiner / Global Voter modules run in float32.
            cls_tokens_by_layer[lid] = hidden[:, summary_idxs, :].mean(dim=1).float()
            patch_tokens_by_layer[lid] = hidden[
                :, patch_start : patch_start + patch_len, :
            ].float()

        return {
            "patch_tokens_by_layer": patch_tokens_by_layer,
            "cls_tokens_by_layer": cls_tokens_by_layer,
        }
