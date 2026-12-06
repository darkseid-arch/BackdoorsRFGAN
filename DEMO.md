# RFGAN visual demo

## Quick start

From the repository root:

```bash
python -m pip install -r requirements.txt
python demo.py
```

Open `outputs/demo/index.html` in a browser. Use the opacity slider and prediction visibility button to compare the input and predicted class colors. The report embeds its images and works offline. No dataset or pretrained weights are downloaded by the demo.

For an immediate preview, download [demo.html](demo.html) and open it locally. GitHub's file viewer shows HTML source rather than executing it.

![RFGAN synthetic demo](demo_preview.png)

## Execution settings

Use Python 3.10+ with the repository dependencies installed. CPU is the default; the recorded verification used Python 3.12.16 and PyTorch 2.5.1+cpu on Windows.

```bash
python demo.py --steps 20 --size 64 --output outputs/another_demo
```

The common options are `--steps` (40), `--size` (64), `--seed` (7), `--threads` (2), `--device` (cpu), and `--output` (outputs/demo). For these demos, use a size of at least 64 divisible by 32. Larger sizes increase memory and runtime. A compatible GPU may be selected with `--device cuda`; GPU operation was not tested in this verification.

Model configuration: 8 classes, channels=8, edge_size=8; output-head calibration, no trigger generation or robustness experiment.

The encoder and feature-processing modules are frozen. The actual output convolution is trained on cached synthetic features, with targets resized to its native resolution. Predictions are then produced by a new full-network forward pass on a separately generated scene.

This quick demo does not generate attacks or measure adversarial, patch, backdoor or poisoning robustness. Use the separately documented experimental protocol for those evaluations.

## Outputs

`input.png`, `prediction.png`, `prediction_ids.png`, `synthetic_labels.png`, `overlay.png`, `confidence.npy`, `preview.png`, `summary.json`, and `index.html`.

The summary records the random seed, training steps/losses, model configuration and runtime. Reusing an output folder overwrites matching files. The demo does not modify your datasets or save over an existing model checkpoint.

## Validation and interpretation

The default command completed successfully on 2026-12-06: 40 updates, finite losses, readable image outputs and a self-contained HTML report. Recorded execution time: 2.47 seconds; actual time depends on hardware.

The images are procedurally generated. Output-head calibration and reduced demo settings are separate from the paper's training protocol. These examples do not establish real-data accuracy, calibrated uncertainty, robustness or paper-table performance. Existing training/evaluation entry points remain documented in README.md.
