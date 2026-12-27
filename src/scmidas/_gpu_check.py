"""Import-time check that the installed torch can use the machine's GPU."""
import os
import shutil
import subprocess
import sys
import warnings

import torch

# Oldest NVIDIA driver that can run each CUDA major version.
_MIN_DRIVER = {11: 450, 12: 525, 13: 580}

_USE_CU126 = (
    "To use this GPU, install the CUDA 12.6 build of torch: "
    "pip uninstall -y torch && "
    "pip install torch --index-url https://download.pytorch.org/whl/cu126 "
    "(on a Tesla V100, pip install 'torch<2.11' is the tested choice)"
)


def _query_gpus(nvidia_smi):
    """Return (name, driver version, compute capability or None) of each GPU."""
    def query(fields):
        out = subprocess.run(
            [nvidia_smi, f'--query-gpu={fields}', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        return [line.split(', ') for line in out.strip().splitlines()]

    try:
        gpus = query('driver_version,compute_cap,name')
    except subprocess.CalledProcessError:  # old nvidia-smi without compute_cap
        gpus = [[driver, '', name] for driver, name in query('driver_version,name')]

    def parse(capability):
        try:
            major, minor = capability.split('.')
            return int(major), int(minor)
        except ValueError:
            return None
    return [(name, driver, parse(capability)) for driver, capability, name in gpus]


def _torch_has_kernels():
    """Run one CUDA operation in a separate process and see whether it works."""
    probe = subprocess.run(
        [sys.executable, '-c', "import torch; (torch.zeros(1, device='cuda') + 1).cpu()"],
        capture_output=True, text=True, timeout=120,
    )
    return 'no kernel image is available' not in probe.stderr


def check_gpu_compat():
    """Warn when an NVIDIA GPU is present but the installed torch cannot use it.

    Default torch wheels only support recent hardware: since 2.11 they need
    NVIDIA driver 580+ and a Turing or newer GPU.

    This runs on import, so it must not initialize CUDA in this process. That
    would take memory on the first GPU in every process and break training with
    ``strategy='ddp_notebook'``, which forks. Even ``torch.cuda.get_arch_list()``
    prevents forked processes from using the GPU.
    """
    try:
        if torch.version.cuda is None:  # CPU-only or ROCm build
            return
        if os.environ.get('CUDA_VISIBLE_DEVICES') in ('', '-1'):  # hidden on purpose
            return
        nvidia_smi = shutil.which('nvidia-smi')
        if nvidia_smi is None:
            return
        gpus = _query_gpus(nvidia_smi)
        if not gpus:
            return

        name, driver, capability = gpus[0]
        driver_major = int(driver.split('.')[0])
        needed = _MIN_DRIVER.get(int(torch.version.cuda.split('.')[0]), 0)
        if driver_major < needed:
            problem = f"needs NVIDIA driver {needed} or newer, but this machine has {name}, driver {driver}."
            fix = _USE_CU126 if driver_major >= _MIN_DRIVER[12] else "Update the NVIDIA driver."
        else:
            # Every torch wheel has kernels for Turing to Hopper GPUs. For
            # others it depends on the wheel, so try it.
            if any(c is not None and (7, 5) <= c < (10, 0) for _, _, c in gpus) or _torch_has_kernels():
                return
            problem = f"has no CUDA kernels for your GPU ({name})."
            is_newer = capability is not None and capability >= (10, 0)
            fix = "Install a newer torch: pip install -U torch" if is_newer else _USE_CU126
        warnings.warn(
            f"torch {torch.__version__} (CUDA {torch.version.cuda}) {problem} {fix}",
            UserWarning, stacklevel=3,
        )
    except Exception:
        pass
