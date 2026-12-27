"""The import-time GPU check must explain an unusable GPU and stay quiet otherwise."""
import subprocess
import warnings

import pytest
import torch

from scmidas import _gpu_check


@pytest.fixture
def old_driver(monkeypatch):
    """A CUDA build of torch on a machine whose NVIDIA driver is too old for it."""
    monkeypatch.setattr(torch.version, 'cuda', '13.2')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr(_gpu_check.shutil, 'which', lambda name: name)
    monkeypatch.setattr(
        _gpu_check.subprocess, 'run',
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout='Tesla V100, 535.54\n'),
    )


def _assert_quiet():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _gpu_check.check_gpu_compat()


def test_warns_when_driver_is_too_old(old_driver):
    with pytest.warns(UserWarning, match=r'Tesla V100, driver 535\.54.*whl/cu126'):
        _gpu_check.check_gpu_compat()


def test_warns_when_gpu_has_no_kernels(old_driver, monkeypatch):
    def no_kernel(*args, **kwargs):
        raise RuntimeError('CUDA error: no kernel image is available for execution on the device')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (6, 1))
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: 'TITAN Xp')
    monkeypatch.setattr(torch, 'zeros', no_kernel)
    with pytest.warns(UserWarning, match=r'TITAN Xp, compute capability 6\.1.*whl/cu126'):
        _gpu_check.check_gpu_compat()


def test_quiet_for_cpu_only_torch(old_driver, monkeypatch):
    monkeypatch.setattr(torch.version, 'cuda', None)
    _assert_quiet()


def test_quiet_without_nvidia_gpu(old_driver, monkeypatch):
    monkeypatch.setattr(_gpu_check.shutil, 'which', lambda name: None)
    _assert_quiet()


def test_quiet_when_gpu_hidden_on_purpose(old_driver, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    _assert_quiet()
