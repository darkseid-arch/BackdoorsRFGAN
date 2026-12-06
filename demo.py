"""RFGAN visual demo: synthetic inputs, real network, no weight downloads.

Run python demo.py, then open outputs/demo/index.html. The demo calibrates only
the output head on synthetic features (classification trains the small model);
it does not measure real-data accuracy.
"""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

TITLE = "RFGAN"
TASK = "segmentation"
MODE = "brief full-model training" if TASK == "classification" else "output-head calibration"
NAMES = ['Building', 'Road', 'Tree', 'Vegetation', 'Moving car', 'Static car', 'Human', 'Background']
PALETTE = [[128, 0, 0], [128, 64, 128], [0, 128, 0], [128, 128, 0], [64, 0, 128], [192, 0, 192], [64, 64, 0], [0, 0, 0]]
MODEL_SETTINGS = '8 classes, channels=8, edge_size=8; output-head calibration, no trigger generation or robustness experiment'


def build(device):
    from model import RFGAN
    model = RFGAN(8, channels=8, edge_size=8).to(device)
    return model, model.segmenter.out, lambda x: model(x)['logits']



def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def scene(size, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size].astype(np.float32) / size
    k = len(NAMES)
    if k == 2:
        target = (((x - .5) / .24) ** 2 + ((y - .48) / .18) ** 2 < 1).astype(np.uint8)
    else:
        target = ((x * k + .3 * np.sin(y * 9 + rng.uniform(-.2, .2))).astype(int) % k).astype(np.uint8)
        target[((x - .67) ** 2 + (y - .35) ** 2) < .035] = min(2, k - 1)
    if TITLE in ("GFANet", "RFENet", "RFGAN", "RIFENet"):
        colors = np.array(PALETTE, dtype=np.float32)
        image = np.clip(colors[target] * .75 + rng.normal(0, 5, (size, size, 3)) + 25, 0, 255).astype(np.uint8)
    else:
        gray = 25 + target.astype(float) * (200 / max(k - 1, 1)) + 6 * np.sin(y * 70)
        gray = np.clip(gray * rng.normal(1, .06, gray.shape), 0, 255).astype(np.uint8)
        image = np.repeat(gray[..., None], 3, axis=2)
    return image, target


def leaf_scene(size, category, seed):
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (size, size), (34, 39, 28))
    draw = ImageDraw.Draw(image)
    center = size / 2
    width = size * (.18 + category * .018)
    points = []
    for angle in np.linspace(0, 2 * np.pi, 80):
        radius = 1 + .08 * np.cos(angle * (category + 3))
        points.append((center + width * np.sin(angle) * radius, center + size * .37 * np.cos(angle)))
    draw.polygon(points, fill=(40 + category * 13, 120 + category * 13, 40))
    draw.line((center, size * .12, center, size * .91), fill=(170, 185, 100), width=max(1, size // 40))
    for j in range(4):
        yy = size * (.3 + j * .12)
        draw.line((center - width * .75, yy - size * .08, center, yy, center + width * .75, yy - size * .08), fill=(110, 155, 70))
    return np.clip(np.array(image).astype(float) + rng.normal(0, 2, (size, size, 3)), 0, 255).astype(np.uint8)


def as_tensor(images, device):
    return torch.from_numpy(np.stack(images).transpose(0, 3, 1, 2).copy()).float().to(device) / 255


def render_panels(panels, output):
    tile, gap, top = 240, 18, 98
    canvas = Image.new("RGB", (gap + len(panels) * (tile + gap), 410), "#101827")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 14), TITLE + " | " + TASK.title() + " demo", font=font(23), fill="white")
    draw.text((gap, 49), "Synthetic inputs + " + MODE + ". Not a real-data benchmark.", font=font(14), fill="#b9c9df")
    for i, (label, picture) in enumerate(panels):
        x = gap + i * (tile + gap)
        draw.text((x, top - 25), label, fill="#e2edf8", font=font(15))
        canvas.paste(Image.fromarray(picture).resize((tile, tile), Image.Resampling.NEAREST), (x, top))
    draw.text((gap, 363), "Predictions come from the repository network with its demo configuration.", font=font(13), fill="#b9c9df")
    draw.text((gap, 387), "No pretrained weights or datasets are downloaded. See DEMO.md for scope.", font=font(13), fill="#9eb0c8")
    canvas.save(output / "preview.png")


def uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def report(output, summary):
    image = uri(output / "input.png")
    prediction = uri(output / "prediction.png")
    preview = uri(output / "preview.png")
    if TASK == "classification":
        bars = ''.join(f'<div class="bar" data-score="{p}"><b>{name}</b><span style="width:{p * 100}%"></span> {p:.1%}</div>' for name, p in zip(NAMES, summary['probabilities']))
        content = f'<img class="input" src="{image}" alt="Synthetic leaf input"><div>{bars}</div><label>Minimum probability <input id="slider" type="range" min="0" max="100" value="0"><output id="value">0%</output></label>'
        script = "function update(){value.textContent=slider.value+'%';document.querySelectorAll('.bar').forEach(b=>b.style.display=Number(b.dataset.score)*100>=slider.value?'block':'none');}slider.addEventListener('input',update);"
    else:
        content = f'<div class="compare"><img src="{image}" alt="Synthetic input"><img id="mask" src="{prediction}" alt="Model prediction"></div><label>Prediction opacity <input id="slider" type="range" min="0" max="100" value="45"><output id="value">45%</output></label><button id="toggle">Hide prediction</button>'
        script = "let shown=true;const mask=document.getElementById('mask'),button=document.getElementById('toggle');function update(){mask.style.opacity=shown?slider.value/100:0;value.textContent=slider.value+'%';button.textContent=shown?'Hide prediction':'Show prediction';}slider.addEventListener('input',()=>{shown=true;update();});button.addEventListener('click',()=>{shown=!shown;update();});"
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{TITLE} Demo</title><style>body{{background:#101827;color:#e4edf8;font:16px system-ui;margin:0}}main{{max-width:1250px;margin:auto;padding:28px}}p{{color:#b9c9df;line-height:1.5}}.compare{{max-width:520px;aspect-ratio:1;position:relative}}.compare img{{position:absolute;width:100%;height:100%;image-rendering:pixelated}}#mask{{opacity:.45}}label{{display:block;margin:20px 0}}input{{width:220px;vertical-align:middle}}button{{background:#65dbbc;border:0;padding:10px 15px;border-radius:6px}}.preview{{width:100%;margin-top:20px}}.input{{max-width:300px;width:100%}}.bar{{margin:14px 0}}.bar b{{display:inline-block;min-width:180px}}.bar span{{display:inline-block;background:#65dbbc;height:12px;max-width:400px}}</style>
<main><h1>{TITLE} interactive demo</h1><p>Task: {TASK}. Synthetic examples and {MODE} using the actual repository network. These results do not establish real-data accuracy, robustness or the paper's metrics.</p>
{content}<h2>Generated result panels</h2><img class="preview" src="{preview}" alt="Input and model output panels"><p>Model parameters: {summary['parameters']:,}. Runtime: {summary['seconds']:.2f} seconds. Updates: {summary['training_steps']}. Images and controls are embedded; this report works offline.</p><p>Confidence scores are not calibrated uncertainty. Re-run <code>python demo.py</code> to generate a fresh report and <code>summary.json</code>.</p></main>
<script>const slider=document.getElementById('slider'),value=document.getElementById('value');{script}</script></html>'''
    (output / "index.html").write_text(html, encoding="utf-8")


def segmentation(args, output):
    model, head, forward = build(args.device)
    training = [scene(args.size, args.seed + i) for i in range(2)]
    images = as_tensor([row[0] for row in training], args.device)
    targets = torch.from_numpy(np.stack([row[1] for row in training])).long().to(args.device)
    model.eval().requires_grad_(False)
    captured = []
    hook = head.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach()))
    with torch.no_grad():
        forward(images)
    hook.remove()
    features = captured[-1]
    head.requires_grad_(True)
    optimizer = torch.optim.Adam(head.parameters(), lr=.01)
    loss_values = []
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        logits = head(features)
        labels = F.interpolate(targets[:, None].float(), logits.shape[-2:], mode="nearest")[:, 0].long()
        loss = F.binary_cross_entropy_with_logits(logits[:, 0], labels.float()) if logits.shape[1] == 1 else F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite demo loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.)
        optimizer.step()
        loss_values.append(float(loss.detach()))
    image, target = scene(args.size, args.seed + 100)
    with torch.no_grad():
        logits = forward(as_tensor([image], args.device))
        if logits.shape[1] == 1:
            p = logits[:, 0].sigmoid()
            ids = (p >= .5).long()
            confidence = torch.maximum(p, 1 - p)
        else:
            confidence, ids = logits.softmax(1).max(1)
    prediction = ids[0].cpu().numpy().astype(np.uint8)
    colors = np.array(PALETTE, dtype=np.uint8)
    color = colors[prediction]
    reference = colors[target]
    overlay = (.55 * image + .45 * color).astype(np.uint8)
    Image.fromarray(image).save(output / "input.png")
    Image.fromarray(color).save(output / "prediction.png")
    Image.fromarray(prediction).save(output / "prediction_ids.png")
    Image.fromarray(reference).save(output / "synthetic_labels.png")
    Image.fromarray(overlay).save(output / "overlay.png")
    np.save(output / "confidence.npy", confidence[0].cpu().numpy())
    render_panels([("Input", image), ("Synthetic labels", reference), ("Model prediction", color), ("Overlay", overlay)], output)
    return dict(parameters=sum(p.numel() for p in model.parameters()), losses=loss_values, prediction_shape=list(prediction.shape))


def classification(args, output):
    model, head, forward = build(args.device)
    images = [leaf_scene(args.size, i, args.seed + i) for i in range(len(NAMES))]
    tensor = as_tensor(images, args.device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    losses = []
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(forward(tensor), torch.arange(len(NAMES), device=args.device))
        if not torch.isfinite(loss):raise FloatingPointError("Nonfinite demo loss")
        loss.backward();optimizer.step();losses.append(float(loss.detach()))
    model.eval()
    image = leaf_scene(args.size, 2, args.seed + 100)
    with torch.no_grad():
        probabilities = forward(as_tensor([image], args.device)).softmax(1)[0].cpu().numpy()
    chart = Image.new("RGB", (480, 360), "#162238")
    draw = ImageDraw.Draw(chart)
    draw.text((12, 12), "Model class probabilities", font=font(19), fill="white")
    for i, (name, score) in enumerate(zip(NAMES, probabilities)):
        yy = 55 + i * 47
        draw.text((12, yy), name.replace('_', ' '), fill="#d1e3f5", font=font(13))
        draw.rectangle((210, yy, 210 + max(1, int(score * 180)), yy + 16), fill="#65dbbc")
        draw.text((405, yy), f"{score:.1%}", fill="white", font=font(13))
    chart.save(output / "prediction.png")
    Image.fromarray(image).save(output / "input.png")
    gallery = np.concatenate(images[:3], axis=1)
    render_panels([("Synthetic leaf", image), ("Training examples", np.array(Image.fromarray(gallery).resize((args.size, args.size)))), ("Prediction scores", np.array(chart))], output)
    return dict(parameters=sum(p.numel() for p in model.parameters()), losses=losses, probabilities=probabilities.tolist(), predicted_class=NAMES[int(probabilities.argmax())])


def detection(args, output):
    raise ValueError("This repository demo is not a detector")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/demo")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.size < 64 or args.size % 32 or args.steps < 1 or args.threads < 1:
        parser.error("Use size>=64 divisible by 32, steps>=1, threads>=1")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    started = time.perf_counter()
    result = {"segmentation":segmentation,"classification":classification,"detection":detection}[TASK](args, output)
    summary = dict(project=TITLE, task=TASK, mode="synthetic_" + MODE.replace(" ", "_"), seed=args.seed,
                   training_steps=args.steps, seconds=time.perf_counter()-started, model_settings=MODEL_SETTINGS,
                   class_names=NAMES, note="Synthetic demonstration only; no real-data accuracy or robustness claim.", **result)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    report(output, summary)
    print(f"{TITLE}: {args.steps} head updates, {summary['seconds']:.2f}s. Open {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
