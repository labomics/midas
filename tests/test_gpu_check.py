"""The import-time GPU check must explain an unusable GPU and stay quiet otherwise."""
import subprocess
import sys
import warnings

import pytest
import torch

from scmidas import _gpu_check


@pytest.fixture
def machine(monkeypatch):
    """Pretend to be a machine with the given GPUs, driver and torch build."""
    def setup(gpus, driver, cuda='12.6', has_kernels=None, knows_compute_cap=True):
        def run(cmd, **kwargs):
            if cmd[0] == sys.executable:
                assert has_kernels is not None, 'must not start a process for this GPU'
                error = '' if has_kernels else 'RuntimeError: CUDA error: no kernel image is available'
                return subprocess.CompletedProcess(cmd, 0, stdout='', stderr=error)
            if 'compute_cap' in cmd[1] and not knows_compute_cap:
                raise subprocess.CalledProcessError(2, cmd)
            rows = [f'{driver}, {cap}, {name}' if 'compute_cap' in cmd[1] else f'{driver}, {name}'
                    for name, cap in gpus]
            return subprocess.CompletedProcess(cmd, 0, stdout='\n'.join(rows) + '\n')

        def touches_cuda(*args, **kwargs):
            raise AssertionError('the check must not touch CUDA in this process')

        monkeypatch.setattr(torch.version, 'cuda', cuda)
        for name in ('is_available', 'get_arch_list', 'get_device_capability', '_lazy_init'):
            monkeypatch.setattr(torch.cuda, name, touches_cuda)
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
        monkeypatch.setattr(_gpu_check.shutil, 'which', lambda name: name)
        monkeypatch.setattr(_gpu_check.subprocess, 'run', run)
    return setup


def _messages():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _gpu_check.check_gpu_compat()
    return [str(w.message) for w in caught]


def test_quiet_when_gpu_works(machine):
    machine([('NVIDIA A800 80GB PCIe', '8.0')] * 8, driver='550.144.03')
    assert _messages() == []


def test_warns_when_driver_is_too_old(machine):
    machine([('Tesla V100', '7.0')], driver='535.54', cuda='13.2')
    message, = _messages()
    assert 'needs NVIDIA driver 580 or newer' in message
    assert 'Tesla V100, driver 535.54' in message
    assert 'whl/cu126' in message


def test_old_nvidia_smi_and_driver_too_old_for_every_build(machine):
    machine([('Tesla V100', '7.0')], driver='470.82', cuda='12.6', knows_compute_cap=False)
    message, = _messages()
    assert 'Update the NVIDIA driver' in message
    assert 'whl/cu126' not in message


@pytest.mark.parametrize('name,cap,advice', [
    ('NVIDIA TITAN Xp', '6.1', 'whl/cu126'),
    ('NVIDIA GeForce RTX 5090', '12.0', 'pip install -U torch'),
])
def test_warns_when_torch_has_no_kernels(machine, name, cap, advice):
    machine([(name, cap)], driver='581.10', has_kernels=False)
    message, = _messages()
    assert f'no CUDA kernels for your GPU ({name})' in message
    assert advice in message


def test_quiet_when_old_gpu_is_supported(machine):
    machine([('NVIDIA TITAN Xp', '6.1')], driver='560.94', has_kernels=True)
    assert _messages() == []


def test_quiet_when_a_second_gpu_works(machine):
    machine([('NVIDIA TITAN Xp', '6.1'), ('NVIDIA A800', '8.0')], driver='560.94')
    assert _messages() == []


def test_quiet_for_cpu_only_torch(machine):
    machine([('Tesla V100', '7.0')], driver='470.82', cuda=None)
    assert _messages() == []


def test_quiet_without_nvidia_gpu(machine, monkeypatch):
    machine([], driver='', cuda='13.2')
    monkeypatch.setattr(_gpu_check.shutil, 'which', lambda name: None)
    assert _messages() == []


def test_quiet_when_gpu_hidden_on_purpose(machine, monkeypatch):
    machine([('Tesla V100', '7.0')], driver='470.82', cuda='13.2')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    assert _messages() == []
