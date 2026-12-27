"""Import-time check that the installed torch can use the machine's GPU."""
import os
import shutil
import subprocess
import warnings

import torch

_FIX = (
    "To use this GPU, install the CUDA 12.6 build of torch: "
    "pip uninstall -y torch && "
    "pip install torch --index-url https://download.pytorch.org/whl/cu126 "
    "(on a Tesla V100, pip install 'torch<2.11' is the tested choice)"
)


def check_gpu_compat():
    """Warn when an NVIDIA GPU is present but the installed torch cannot use it.

    Default torch wheels only support recent hardware: since 2.11 they need
    NVIDIA driver 580+ and a Turing or newer GPU. Otherwise torch either fails
    at the first CUDA op with "no kernel image is available", or reports that
    there is no GPU, and training silently runs on the CPU.
    """
    try:
        if torch.version.cuda is None:  # CPU-only or ROCm build
            return
        if torch.cuda.is_available():
            try:
                (torch.zeros(1, device='cuda') + 1).cpu()
                return
            except Exception as e:
                if 'no kernel image is available' not in str(e):
                    return
            major, minor = torch.cuda.get_device_capability()
            problem = (
                f"has no CUDA kernels for your GPU ({torch.cuda.get_device_name(0)}, "
                f"compute capability {major}.{minor})."
            )
        else:
            if os.environ.get('CUDA_VISIBLE_DEVICES') in ('', '-1'):  # hidden on purpose
                return
            nvidia_smi = shutil.which('nvidia-smi')
            if nvidia_smi is None:
                return
            gpus = subprocess.run(
                [nvidia_smi, '--query-gpu=name,driver_version', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=10, check=True,
            ).stdout.strip().splitlines()
            if not gpus:
                return
            name, driver = gpus[0].rsplit(', ', 1)
            problem = (
                f"cannot use your NVIDIA GPU ({name}, driver {driver}), so scmidas will "
                f"run on the CPU. The GPU or its driver is probably too old for this build."
            )
        warnings.warn(
            f"torch {torch.__version__} (CUDA {torch.version.cuda}) {problem} {_FIX}",
            UserWarning, stacklevel=3,
        )
    except Exception:
        pass
