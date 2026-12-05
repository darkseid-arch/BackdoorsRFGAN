# RFGAN: code accompanying the aerial segmentation paper

PyTorch code accompanying *Robust Feature-Guided Generative Adversarial Network for Aerial Image Semantic Segmentation against Backdoor Attacks*, Remote Sensing 15 (2023) 2580. The author has reviewed its alignment with the original code. The public package documents the components and training options it actually contains; its benchmark results have not been checked in this workspace.

## Modules

- `RobGF`: second-order channel descriptor, spatial attention and pooled embedded-Gaussian nonlocal attention.
- `RobEF`: six attention blocks with encoder/decoder skip paths and four hierarchical boundary heads.
- `Generator`: gated-convolution bridge with a three-stage encoder/decoder, outputs a 3-channel reconstructed image.
- `LFUNet`: light two-level segmentation U-Net, ASPP rates 12/24/36 and ECA decoder attention.
- Loss: class cross entropy, L1 (weight 0.4), gradient similarity (weight 0.6), boundary supervision (default 0.1).

The paper's Eq. 44 includes a conditional GAN loss. This package currently trains the image generator and segmentation network with the losses listed above; it does not include a separate real/fake critic or its training schedule. Details of edge routing, T2T/RT2T and covariance normalization are recorded in `IMPLEMENTATION.md` so readers can compare the released code with the paper.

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

Use `--classes 18` for a properly converted 18-class dataset. Confirm exact official class taxonomy and ignore IDs for your release. `--resume runs/rfgan/last.pt` restores model, optimizer and Torch CPU RNG after each epoch. Only load trusted checkpoints. Input images are resized to a square for training; predictions are resized back to original dimensions. Predicted class IDs and reconstructed RGB image are saved. Georeferencing is not preserved.

The paper reports SGD momentum 0.9, weight decay 1e-4, learning rate 0.005, batch 16 and 1000 epochs; these are defaults. It also reports poly LR, random inversion and cropping. Those are not implemented in this compact reference. `--size`, `--channels`, loss edge weight and attention cap are implementation defaults. The 16x16 nonlocal token cap avoids quadratic memory growth but changes the exact full-resolution operation.

Validation/test mIoU and PA use global pixel counts; absent classes are excluded from mIoU. mIoU-A/PA-A require **separate supplied attacked test manifests**. ASR requires attack-specific target and eligible pixel masks; this project does not generate poisoned data or report ASR. Do not use benign labels as an ASR denominator. No benchmark numbers, checkpoints, dataset or attack artifacts are bundled.

No source-code license is assumed; the repository owner should select one before reuse is granted.

