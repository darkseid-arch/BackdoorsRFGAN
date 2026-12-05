# RFGAN: code accompanying the aerial segmentation paper

PyTorch code accompanying *Robust Feature-Guided Generative Adversarial Network for Aerial Image Semantic Segmentation against Backdoor Attacks*, Remote Sensing 15 (2023) 2580.

## Modules

- `RobGF`: second-order channel descriptor, spatial attention and pooled embedded-Gaussian nonlocal attention.
- `RobEF`: six attention blocks with encoder/decoder skip paths and four hierarchical boundary heads.
- `Generator`: gated-convolution bridge with a three-stage encoder/decoder, outputs a 3-channel reconstructed image.
- `LFUNet`: light two-level segmentation U-Net, ASPP rates 12/24/36 and ECA decoder attention.
- Loss: class cross entropy, L1 (weight 0.4), gradient similarity (weight 0.6), boundary supervision (default 0.1).

## Install and test

Python 3.10+ and PyTorch 2.x recommended. Use a PyTorch build appropriate for your hardware.

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Data contract

Provide separate train/validation/test JSON manifests. Image and mask paths are relative to the manifest. Images are RGB. Masks must be aligned single-channel **class IDs** 0..C-1; 255 means ignore. Convert palette/RGB masks using the official dataset class map first. `group` is the original acquisition or geographic area and must not overlap between splits.

```json
[{"image":"images/001.png","mask":"masks/001.png","group":"area_001"}]
```

Example training/evaluation:

```bash
python run.py train --train data/train.json --val data/val.json --output runs/rfgan --classes 8 --size 256 --device cuda
python run.py evaluate --manifest data/test.json --checkpoint runs/rfgan/best.pt --output runs/rfgan/test.json --classes 8 --size 256 --device cuda
python run.py predict --image data/images/001.png --checkpoint runs/rfgan/best.pt --output predictions/001 --classes 8 --size 256 --device cuda
```
