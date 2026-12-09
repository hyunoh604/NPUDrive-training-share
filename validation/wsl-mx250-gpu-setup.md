# WSL MX250 CUDA PyTorch setup, 2026-12-09

Verified: Windows GPU is GeForce MX250 (2 GiB VRAM), driver 581.80. User's WSL `/usr/lib/wsl/lib/nvidia-smi` sees the same device, but project `.venv` is `torch 2.5.1+cpu` and system `python3` is `torch 1.12.0+cpu`. Therefore previous fold runs used CPU. Windows physical free space at inspection: C: ~6.3 GiB, D: ~20.6 GiB; WSL root `df` reports a large virtual filesystem, which is not physical free space on C:.

Keep `.venv` intact. Use a separate GPU Python environment on D: to avoid filling the C: backed WSL filesystem. Run in the user's Ubuntu terminal:

```bash
df -h /mnt/d
mkdir -p /mnt/d/NPUDrive-venvs/tmp
sudo apt update
sudo dpkg --configure -a
sudo apt install -y python3.10-venv
python3 -m venv --clear --copies /mnt/d/NPUDrive-venvs/dave2-cu121
gpu_python=/mnt/d/NPUDrive-venvs/dave2-cu121/bin/python
TMPDIR=/mnt/d/NPUDrive-venvs/tmp PIP_NO_CACHE_DIR=1 "$gpu_python" -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cu121
TMPDIR=/mnt/d/NPUDrive-venvs/tmp PIP_NO_CACHE_DIR=1 "$gpu_python" -m pip install 'numpy==1.26.4' 'Pillow==11.3.0'
"$gpu_python" - <<'PY'
import torch
print('torch', torch.__version__, 'wheel CUDA', torch.version.cuda)
print('available', torch.cuda.is_available(), 'arch list', torch.cuda.get_arch_list())
assert torch.cuda.is_available()
print('device', torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0))
x = torch.randn(256, 256, device='cuda')
print('CUDA matmul mean', float((x @ x).mean()))
PY
```

The `torch==2.5.1` cu121 index command is listed by PyTorch's official previous versions page. The actual wheel version, MX250 kernel support and performance remain unverified until the last smoke check passes. If `df -h /mnt/d` fails or D: has insufficient space, stop before installing. If `python3 -m venv` on DrvFs fails or executing its Python fails, report the error; preserve the CPU environment.

For future runs, replace `./.venv/bin/python` with `/mnt/d/NPUDrive-venvs/dave2-cu121/bin/python` and add `--device cuda` to **train**. Keep batch size 32 initially for comparable optimization; if CUDA out of memory, use `--batch-size 16` (or 8), which is supported by the current training CLI, and treat that run as a separate experiment. `--amp` is not enabled; MX250 has no Tensor Cores. `evaluate` currently uses CPU deliberately, even from a CUDA wheel, so model evaluation/parity is not GPU accelerated by this setup. Check measured epoch time rather than assuming GPU is faster on this small Dave2 model.
