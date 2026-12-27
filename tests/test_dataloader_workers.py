"""Datasets built from a MuData must work in spawned DataLoader workers.

Windows and macOS start workers with spawn, and Linux uses forkserver from
Python 3.14. Both pickle the dataset; when that fails the worker dies and
training hangs instead of raising.
"""
import multiprocessing
import pickle

import numpy as np
from torch.utils.data import DataLoader

import scmidas


def _dataset():
    mdata = scmidas.datasets.quickstart()
    scmidas.MIDAS.setup_mudata(mdata)
    return scmidas.MIDAS(mdata).datalist[2]  # a batch with both RNA and ADT


def test_dataset_survives_pickling():
    dataset = _dataset()
    clone = pickle.loads(pickle.dumps(dataset))
    assert len(clone) == len(dataset)
    for modality, x in dataset[5]['x'].items():
        np.testing.assert_array_equal(clone[5]['x'][modality], x)


def test_dataset_loads_in_spawned_worker():
    dataset = _dataset()
    # ``timeout`` turns a dead worker into an error instead of a hang.
    loader = DataLoader(
        dataset, batch_size=8, num_workers=1, multiprocessing_context='spawn', timeout=120,
    )
    batch = next(iter(loader))
    for modality in ('rna', 'adt'):
        expected = np.stack([dataset[i]['x'][modality] for i in range(8)])
        np.testing.assert_array_equal(batch['x'][modality].numpy(), expected)


def test_default_num_workers_matches_start_method():
    # Forked workers are cheap; spawned ones re-import torch and scanpy.
    forks = multiprocessing.get_all_start_methods()[0] == 'fork'
    assert scmidas.load_config()['num_workers'] == (20 if forks else 0)


def test_train_dataloader_without_workers():
    mdata = scmidas.datasets.quickstart()
    scmidas.MIDAS.setup_mudata(mdata)
    configs = dict(scmidas.load_config(), num_workers=0, persistent_workers=True)
    batch = next(iter(scmidas.MIDAS(mdata, configs=configs).train_dataloader()))
    assert batch['x']
