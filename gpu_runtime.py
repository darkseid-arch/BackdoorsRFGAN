"""CUDA validation and explicit mixed precision for repository entry points.

No device is selected and no CUDA operation runs merely by importing this file.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch


def require_device(value='auto'):
    value = str(value)
    if value == 'auto':
        value = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(value)
    if device.type == 'cuda':
        if torch.version.cuda is None:
            raise RuntimeError('CPU-only PyTorch is installed. Follow GPU.md to install a CUDA wheel.')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Check the NVIDIA driver, GPU visibility and GPU.md; CPU fallback is disabled.')
        index = torch.cuda.current_device() if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f'CUDA device {index} is not visible; count={torch.cuda.device_count()}')
        torch.cuda.set_device(index)
        device = torch.device('cuda', index)
    return device


def floats(value):
    """Keep reductions/losses in FP32 while preserving nested model output types."""
    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {key: floats(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(floats(item) for item in value)
    if isinstance(value, list):
        return [floats(item) for item in value]
    return value


class Precision:
    def __init__(self, device, mode='fp32'):
        self.device = torch.device(device)
        if mode not in ('fp32', 'fp16', 'bf16'):
            raise ValueError('precision must be fp32, fp16 or bf16')
        if mode != 'fp32' and self.device.type != 'cuda':
            raise ValueError('Mixed precision in these entry points requires CUDA; use fp32 on CPU')
        if mode == 'bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('This GPU/PyTorch build does not support BF16; use fp32 or fp16')
        self.mode = mode
        self.dtype = torch.bfloat16 if mode == 'bf16' else torch.float16
        self.scaler = torch.amp.GradScaler('cuda', enabled=mode == 'fp16')

    def autocast(self):
        return torch.autocast(self.device.type, dtype=self.dtype, enabled=self.mode != 'fp32')

    def backward_step(self, loss, optimizer, parameters, clip=None):
        if not torch.isfinite(loss.detach()).all():
            raise FloatingPointError('Nonfinite loss; retry with fp32 and inspect labels/input normalization')
        self.scaler.scale(loss).backward()
        if clip is not None and clip > 0:
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=not self.scaler.is_enabled())
        self.scaler.step(optimizer)
        self.scaler.update()

    def restore(self, checkpoint):
        saved = checkpoint.get('scaler')
        if saved and self.scaler.is_enabled():
            self.scaler.load_state_dict(saved)

    def state(self):
        return {'precision': self.mode, 'scaler': self.scaler.state_dict()}
