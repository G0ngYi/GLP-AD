# Don't Lose It, Reuse It: Your ViT Is Secretly a Zero-Shot Visual Anomaly Detector

Official implementation of the AAAI 2027 paper:

> **Don't Lose It, Reuse It: Your ViT Is Secretly a Zero-Shot Visual Anomaly Detector**

GLP-AD is a language-free zero-shot visual anomaly detection framework built on frozen Vision Transformers. 

## Overview

<p align="center">
  <img src="assets/framework.png"
       alt="Overview of GLP-AD: frozen visual encoder, Glocal Refiner, and Global Voter"
       width="95%">
</p>

<p align="center">
  <em>Overview of GLP-AD.</em>
</p>

## Results across Backbones

<p align="center">
  <img src="assets/backbone-results.png"
       alt="Comparison of GLP-AD with CLIP, DINOv2, and RADIO backbones"
       width="95%">
</p>

<p align="center">
  <em>GLP-AD results with CLIP, DINOv2, and RADIO visual backbones.</em>
</p>

## Repository Structure

```text
.
├── scripts/                    # CLIP benchmark scripts
├── dinov2_adapter/             # DINOv2 backbone and benchmark scripts
├── radio_adapter/              # RADIO backbone and benchmark scripts
├── GLPAD_lib/                  # CLIP backbone implementation
├── utils/                      # Model, loss, and evaluation utilities
├── generate_dataset_json/      # Dataset preparation scripts
├── weights/                    # Released GLP-AD checkpoints
├── train.py                    # Training entry point
├── test.py                     # Evaluation entry point
└── requirements.txt
```

## Environment

Recommended environment:

- Ubuntu 22.04
- Python 3.10
- CUDA 11.8
- PyTorch 2.1.2

## Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run evaluation

The scripts load the released checkpoints and skip training by default.

CLIP:

```bash
python scripts/train_mvtec_eval_benchmarks.py
python scripts/train_mvtec_voter_benchmarks.py
python scripts/train_visa_eval_benchmarks.py
python scripts/train_visa_voter_benchmarks.py
```

DINOv2:

```bash
python dinov2_adapter/scripts/train_mvtec_eval_benchmarks.py
python dinov2_adapter/scripts/train_mvtec_voter_benchmarks.py
python dinov2_adapter/scripts/train_visa_eval_benchmarks.py
python dinov2_adapter/scripts/train_visa_voter_benchmarks.py
```

RADIO:

```bash
python radio_adapter/scripts/train_mvtec_eval_benchmarks.py
python radio_adapter/scripts/train_mvtec_voter_benchmarks.py
python radio_adapter/scripts/train_visa_eval_benchmarks.py
python radio_adapter/scripts/train_visa_voter_benchmarks.py
```

## Datasets

The benchmark scripts expect datasets under the following directories:

```text
/root/autodl-tmp/
├── mvtec/
├── visa/
├── btad/
├── sdd/
├── dagm/
├── dtd/
├── Dataset_BUSI_with_GT/
├── Retina_OCT2017_AD/
├── Histopathology_AD/
└── ISBI/
```

Dataset paths can be modified in the configuration section of each benchmark script.

Generate the required metadata files with the scripts under `generate_dataset_json/`.

## Pre-trained Checkpoints

The released GLP-AD checkpoints are stored as follows:

```text
weights/
├── clip/
│   ├── mvtec_stage1.pth
│   ├── mvtec_stage2.pth
│   ├── visa_stage1.pth
│   └── visa_stage2.pth
├── dinov2/
│   ├── mvtec_stage1.pth
│   ├── mvtec_stage2.pth
│   ├── visa_stage1.pth
│   └── visa_stage2.pth
└── radio/
    ├── mvtec_stage1.pth
    ├── mvtec_stage2.pth
    ├── visa_stage1.pth
    └── visa_stage2.pth
```

See [weights/README.md](weights/README.md) for checkpoint details.

The CLIP, DINOv2, and RADIO backbone weights are not included in this repository
and must be downloaded separately.

### Backbone weights (CLIP / DINOv2 / RADIO)

`--backbone` selects the visual encoder: a CLIP name (`ViT-L/14@336px`),
`dinov2_vitl14`, or a RADIO version (`radio_v2.5-l`).

* **CLIP** — downloaded automatically by `GLPAD_lib.load` into `~/.cache/clip`.
* **DINOv2** — loaded from the local `torch.hub` cache, prepare it once:

  ```bash
  git clone https://github.com/facebookresearch/dinov2.git \
      ~/.cache/torch/hub/facebookresearch_dinov2_main
  mkdir -p ~/.cache/torch/hub/checkpoints
  wget -P ~/.cache/torch/hub/checkpoints \
      https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth
  ```

* **RADIO** — the code is loaded from the local `torch.hub` cache (the RADIO
  weights themselves are fetched from `torch.hub` on first use):

  ```bash
  git clone https://github.com/NVlabs/RADIO.git ~/.cache/torch/hub/NVlabs_RADIO_main
  ```

  Verify the installation (prints the token layout used by the Glocal Refiner):

  ```bash
  python radio_adapter/scripts/probe_radio.py
  ```

RADIO benchmarks run at 768x768. Their pixel metrics are reported at 518x518 via
`test.py --pixel_eval_size 518` (the anomaly map is resampled bilinearly, the GT
mask with nearest neighbour; sample-level scores keep using the full-resolution map).


## Citation

```bibtex
@inproceedings{gong2027glpad,
  title     = {Don't Lose It, Reuse It: Your ViT Is Secretly a Zero-Shot Visual Anomaly Detector},
  author    = {Gong, Yi and Kong, Weijia and Zhang, Jiameng and Cai, Yuxuan and He, Xinwei and Bai, Xiang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

This project builds upon VisualAD, CLIP, DINOv2, and RADIO. We thank the authors
of these open-source projects.
