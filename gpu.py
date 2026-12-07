"""Consistent CUDA launcher. Usage: python gpu.py doctor | train | validate.

Repository-native options follow the command. --dry-run prints the command
without importing PyTorch, checking CUDA, reading datasets or running a model.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import shlex
import sys


def doctor(device_name, probe=False):
    import torch
    from gpu_runtime import require_device
    device = require_device(device_name)
    if device.type != 'cuda':
        raise ValueError('The GPU launcher requires an NVIDIA CUDA device')
    info = torch.cuda.get_device_properties(device)
    report = {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
              'device': str(device), 'gpu': info.name, 'memory_gib': round(info.total_memory / 2**30, 2),
              'compute_capability': list(torch.cuda.get_device_capability(device)),
              'bf16_supported': torch.cuda.is_bf16_supported(), 'kernel_probe': 'not_requested'}
    if probe:
        # Explicit opt-in; this is a runtime/kernel diagnostic, not model validation.
        x = torch.randn(32, 32, device=device, requires_grad=True)
        loss = (x @ x.T).square().mean()
        loss.backward()
        torch.cuda.synchronize(device)
        if not torch.isfinite(loss) or not torch.isfinite(x.grad).all():
            raise RuntimeError('CUDA kernel probe produced nonfinite values')
        report['kernel_probe'] = 'forward_backward_passed'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('command', choices=['doctor', 'train', 'validate', 'predict'])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--probe', action='store_true', help='doctor only: run a tiny CUDA forward/backward kernel check')
    args, extra = parser.parse_known_args()
    root = Path(__file__).resolve().parent
    profile = json.loads((root / 'gpu_profile.json').read_text(encoding='utf-8'))
    if args.command == 'doctor':
        if extra:
            parser.error('Unrecognized doctor options: ' + ' '.join(extra))
        if args.dry_run:
            print(json.dumps({'device': args.device, 'probe': args.probe, 'executed': False}))
            return
        print(json.dumps(doctor(args.device, args.probe), indent=2))
        return
    if args.probe:
        parser.error('--probe is only available for doctor')
    template = profile['commands'].get(args.command)
    if not template:
        parser.error(f'{args.command} is not an available native entry point; see GPU.md')
    command = [item.replace('{root}', str(root)) for item in template]
    command += extra + ['--device', args.device]
    script = (root / command[0]).resolve()
    if not script.is_relative_to(root) or not script.is_file():
        raise ValueError('GPU profile points outside this repository or to a missing entry point')
    print('Command:', shlex.join([sys.executable, *command]), flush=True)
    if args.dry_run:
        return
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    report = doctor(args.device)
    print(json.dumps(report, indent=2), flush=True)
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.argv = [str(script), *command[1:]]
    try:
        runpy.run_path(str(script), run_name='__main__')
    except Exception as exc:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            raise SystemExit('CUDA out of memory. Reduce training.batch_size or --batch-size, then crop/tile size. '
                             'See GPU.md; no automatic architecture or precision change was made.') from exc
        raise


if __name__ == '__main__':
    main()
