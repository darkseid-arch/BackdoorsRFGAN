# GPU training and validation

This guide targets **BackdoorsRFGAN**. A CUDA launch profile, explicit device checks and repository-specific commands are included. **This update received static source/configuration review only. No model, training job, validation run or GPU probe was executed locally for this update.** Historical CPU checks elsewhere in the repository are separate records.

## Install on the training machine

Use an isolated environment with Python 3.10-3.12 (Python 3.11 is a convenient common choice). Install an NVIDIA driver and a CUDA PyTorch wheel that support your actual GPU. This reproducible baseline uses the official PyTorch 2.5.1 / TorchVision 0.20.1 CUDA 12.1 wheel pair:

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-gpu.txt
python -m pip check
```

The GPU requirements file constrains versions; it does not itself choose a CUDA wheel. Run the CUDA wheel installation first. Do not install the CPU wheel command from a CPU demo section into this environment. If the wheel does not support your GPU architecture/driver, select a compatible pair from the [official installation selector](https://pytorch.org/get-started/locally/) and install `requirements.txt` rather than forcing these baseline pins. A local CUDA toolkit is normally only needed when compiling optional extensions; its version alone does not determine the PyTorch wheel runtime. Refer to the [official version matrix](https://pytorch.org/get-started/previous-versions/).

Linux/container users must expose the GPU to the process (for Docker, NVIDIA Container Toolkit and `--gpus all`). `CUDA_VISIBLE_DEVICES` renumbers visible devices: a single exposed physical GPU is normally `cuda:0` inside the process. The launcher supports `--device cuda:1` etc. This is single-GPU execution; DDP/torchrun is not added by this update.

## Check the target environment

```bash
python gpu.py doctor
python gpu.py doctor --probe
```

`doctor` reports the installed runtime, visible GPU, memory, compute capability and BF16 support. `--probe` explicitly performs a tiny CUDA matrix forward/backward to diagnose driver/wheel compatibility. It does not test this model or establish GPU training readiness. Neither command was run in this update. A CPU-only wheel, missing driver or invalid GPU index gives an actionable error; the GPU launcher does not silently use CPU.

## Prepare data, train, then validate

Follow [README.md](README.md) for the actual dataset layout, masks, bands/priors and annotation conversion. Dataset names/paths below are examples to replace with your own licensed files. Real datasets and trained benchmark weights are not included. Split source scenes/subjects before making patches; use validation data for checkpoint selection and keep the final test set separate.

```bash
python gpu.py train --classes 6 --train data/train.json --val data/val.json --output runs/gpu
python gpu.py validate --classes 6 --checkpoint runs/gpu/best.pt --manifest data/test.json --output outputs/gpu_metrics.json
```

`gpu.py` forwards extra options to the real repository entry point. It selects CUDA explicitly; it does not substitute a different model or a synthetic demo. Use `--dry-run` to print the assembled native command without importing PyTorch, reading a dataset or launching a model. The launcher runs from the repository root, so pass absolute data/config/checkpoint paths when launching it from another working directory. Options supplied after the profile defaults override them through the native argument parser.


Standard training accepts `--precision fp32` (default), `--precision fp16` (with GradScaler), or `--precision bf16` on GPUs that support BF16. Start with FP32. AMP is an explicit option, not an empirically validated setting in this update. Loss reductions are kept in FP32 and new checkpoints include the scaler.

## Starting profile and memory

The starting profile uses batch size **2** and an input/crop size of **256** where applicable. It retains the model's configured architecture. These are engineering starting values, not measured minimum VRAM requirements or claims of matching the original experiment. The original paper configurations remain available.

On CUDA out-of-memory, first reduce batch size in the GPU config or with the native batch option. Then reduce crop/resolution or use tiled validation where available. A smaller image size or different optimization mode changes the experimental protocol; record it. FP16/BF16 may reduce activation memory where supported. Do not assume that clearing the cache fixes an oversized model or that the entire model fits because a tiny probe passed. On Windows start with zero DataLoader workers; increase workers only after confirming the real data loader works.

Use the same `--classes`, `--channels` and `--size` for training, evaluation and prediction. Six classes in the example are illustrative; replace them with your actual mask taxonomy. The startup seed now precedes model initialization, and new checkpoints also preserve CUDA RNG and AMP scaler state.

## Checkpoints and reproducibility

```bash
python gpu.py train --classes 6 --train data/train.json --val data/val.json --output runs/gpu --resume runs/gpu/last.pt
```

Resume with the same data split, architecture, precision, batch size and schedule. Checkpoints are trusted local artifacts; do not load untrusted pickle files.

GPU kernels, random augmentation and BatchNorm behavior can differ with device, library versions and microbatch size. No exact cross-device reproducibility or benchmark result is asserted. Save the resolved configuration, environment report, dataset split identifiers, training logs and evaluation protocol with any reported measurement.

## What was checked in this update

Python source was parsed without importing model modules. Configuration/launcher targets, relative imports and the documented command flags were checked statically. Updated files and their hashes are recorded in the publication report. No local GPU/CPU model execution, synthetic training, dataset validation, performance measurement or CUDA probe was performed for this update.
