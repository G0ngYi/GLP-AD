"""RADIO-v2.5-l preprocessing constants.

Unlike CLIP and DINOv2, the official NVlabs RADIO model applies its own
input normalization internally (``input_conditioner``).  Therefore no external
mean/std normalization is applied; only the input resolution matters.
"""

RADIO_IMAGE_SIZE = 768

# RADIO-v2.5-l is a ViT-L/16 backbone: 24 transformer blocks, 1024-dim features,
# 16x16 patches.  At 768x768 input this yields a 48x48 patch grid.
RADIO_EMBED_DIM = 1024
RADIO_NUM_BLOCKS = 24
RADIO_PATCH_SIZE = 16
