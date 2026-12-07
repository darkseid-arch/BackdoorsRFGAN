# RFGAN: Robust Feature-Guided Generative Adversarial Network

Official PyTorch implementation of **RFGAN** for aerial image semantic segmentation against backdoor attacks.

> Zhen Wang, Buhong Wang, Chuanlei Zhang, Yaohui Liu and Jianxin Guo. **Robust Feature-Guided Generative Adversarial Network for Aerial Image Semantic Segmentation against Backdoor Attacks**. Remote Sensing, 15, 2580, 2023.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Reported Results](#reported-results) | [Citation](#citation) | [License](#license)

## Overview

RFGAN uses robust global and edge features to guide image restoration and semantic segmentation.

### Interactive demo

Run a synthetic demonstration without datasets or pretrained weights:

```bash
python demo.py
```

Open `outputs/demo/index.html` for interactive controls. See [DEMO.md](DEMO.md) for installation, configuration and output details. A ready-made [offline report](demo.html) can be downloaded and opened locally.

![RFGAN synthetic demo preview](demo_preview.png)

This example runs the repository model with synthetic demo settings; it does not report real-data accuracy or robustness.

## Method

- `RobGF`: second-order channel descriptor, spatial attention and pooled embedded-Gaussian nonlocal attention.
- `RobEF`: six attention blocks with encoder/decoder skip paths and four hierarchical boundary heads.
- `Generator`: gated-convolution bridge with a three-stage encoder/decoder, outputs a 3-channel reconstructed image.
- `LFUNet`: light two-level segmentation U-Net, ASPP rates 12/24/36 and ECA decoder attention.
- Loss: class cross entropy, L1 (weight 0.4), gradient similarity (weight 0.6), boundary supervision (default 0.1).

See [IMPLEMENTATION.md](IMPLEMENTATION.md) for module behavior and release configuration.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

Python 3.10+ and PyTorch 2.x recommended. Use a PyTorch build appropriate for your hardware.

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Data Preparation

Provide separate train/validation/test JSON manifests. Image and mask paths are relative to the manifest. Images are RGB. Masks must be aligned single-channel **class IDs** 0..C-1; 255 means ignore. Convert palette/RGB masks using the official dataset class map first. `group` is the original acquisition or geographic area and must not overlap between splits.

```json
[{"image":"images/001.png","mask":"masks/001.png","group":"area_001"}]
```

## Training

```bash
python run.py train --train data/train.json --val data/val.json --output runs/rfgan --classes 8 --size 256 --device cuda
```

## Evaluation

```bash
python run.py evaluate --manifest data/test.json --checkpoint runs/rfgan/best.pt --output runs/rfgan/test.json --classes 8 --size 256 --device cuda
```

## Inference

```bash
python run.py predict --image data/images/001.png --checkpoint runs/rfgan/best.pt --output predictions/001 --classes 8 --size 256 --device cuda
```

## Repository Structure

| Path | Purpose |
| --- | --- |
| `model.py` | RobGF, RobEF, generator and segmentation model |
| `losses.py` | Training objectives |
| `data.py` | Dataset manifests and loaders |
| `metrics.py` | Segmentation metrics |
| `run.py` | Training, evaluation and prediction |
| `test_rfgan.py` | Software tests |
| `IMPLEMENTATION.md`, `VALIDATION.md` | Technical details and validation record |

## Validation

Run `python -m pytest -q`. See [VALIDATION.md](VALIDATION.md) for the recorded checks and their scope.

## Reported Results

No new benchmark experiments were run for this documentation update. See the paper for reported experimental results.

## Citation

```bibtex
@article{wang2023rfgan,
  title={Robust Feature-Guided Generative Adversarial Network for Aerial Image Semantic Segmentation against Backdoor Attacks},
  author={Wang, Zhen and Wang, Buhong and Zhang, Chuanlei and Liu, Yaohui and Guo, Jianxin},
  journal={Remote Sensing},
  volume={15},
  pages={2580},
  year={2023},
  doi={10.3390/rs15102580}
}
```

## License

A code license is not included in this release.
