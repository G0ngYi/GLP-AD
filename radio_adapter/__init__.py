"""RADIO-v2.5-l backbone integration for GLP-AD.

Parallel to ``GLPAD_lib`` (CLIP) and ``dinov2_adapter`` (DINOv2).  Exposes a
single :class:`RADIOWrapper` whose ``encode_image`` interface matches the CLIP /
DINOv2 backbones, so it can be dropped into ``train.py`` / ``test.py`` unchanged.
"""

from .radio_wrapper import RADIOWrapper

__all__ = ["RADIOWrapper"]
