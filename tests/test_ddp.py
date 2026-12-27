"""Tests for multi-GPU (DDP) training.

The rule they check: the number of GPUs must not change the training, only its
speed. They run CPU processes with the gloo backend, so no GPU is needed.
"""
import os
import random
import signal
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from scmidas.data import MultiBatchSampler, MyDistributedSampler
from scmidas.utils import average_gradients, rank_weight, shared_rand, shared_seed

needs_posix = pytest.mark.skipif(sys.platform == 'win32', reason='uses POSIX process groups')


# ---------------------------------------------------------------------------
# Sampler: ranks split the batches of a single-GPU run
# ---------------------------------------------------------------------------
def _mosaic(sizes):
    return ConcatDataset([TensorDataset(torch.zeros(n)) for n in sizes])


@pytest.mark.parametrize('num_replicas', [1, 2, 3, 4])
@pytest.mark.parametrize('sizes', [[17], [40, 61, 50, 33], [100, 7]])
@pytest.mark.parametrize('batch_size', [8, 10])
def test_ranks_split_the_single_gpu_batches(sizes, num_replicas, batch_size):
    data = _mosaic(sizes)
    single = MultiBatchSampler(
        data, batch_size=batch_size,
        generator=torch.Generator().manual_seed(5), rng=random.Random(5),
    )
    single_batches = list(DataLoader(range(len(data)), sampler=single, batch_size=batch_size))

    ranks = [
        MyDistributedSampler(data, num_replicas=num_replicas, rank=r, seed=5, batch_size=batch_size)
        for r in range(num_replicas)
    ]
    loaders = [DataLoader(range(len(data)), sampler=s, batch_size=s.rank_batch_size) for s in ranks]
    assert {len(loader) for loader in loaders} == {len(single_batches)}  # same number of steps

    shares = [list(loader) for loader in loaders]
    for step, batch in enumerate(single_batches):
        assert torch.equal(torch.cat([share[step] for share in shares]), batch)
        sizes_of_shares = [len(share[step]) for share in shares]
        assert max(sizes_of_shares) - min(sizes_of_shares) <= 1


def test_distributed_sampler_depends_on_epoch_and_seed():
    def draw(seed, epoch):
        s = MyDistributedSampler(_mosaic([40, 30]), num_replicas=2, rank=1, seed=seed, batch_size=8)
        s.set_epoch(epoch)
        return list(s)

    assert draw(0, 0) == draw(0, 0)
    assert draw(0, 0) != draw(0, 1)
    assert draw(0, 0) != draw(100, 0)


def test_distributed_sampler_leaves_global_random_state_alone():
    before = torch.get_rng_state()
    list(MyDistributedSampler(_mosaic([40, 30]), num_replicas=2, rank=0, batch_size=8))
    assert torch.equal(torch.get_rng_state(), before)


def test_batch_size_smaller_than_number_of_gpus_is_rejected():
    with pytest.raises(ValueError, match='total over all GPUs'):
        MyDistributedSampler(_mosaic([40]), num_replicas=4, rank=0, batch_size=3)


# ---------------------------------------------------------------------------
# Helpers that combine the ranks
# ---------------------------------------------------------------------------
def _check_helpers(rank, init_file):
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=2)
    try:
        # Each rank has its own random state, but the draws must agree.
        torch.manual_seed(rank)
        draws = torch.tensor([shared_rand() for _ in range(20)] + [float(shared_seed())])
        both = [torch.zeros_like(draws) for _ in range(2)]
        dist.all_gather(both, draws)
        assert torch.equal(both[0], both[1])
        assert len(set(draws.tolist())) > 1

        # 3 cells on rank 0 and 1 cell on rank 1: means 2 and 10, overall mean 4.
        n_cells, mean = [(3, 2.0), (1, 10.0)][rank]
        total = torch.tensor(mean * rank_weight(n_cells))
        dist.all_reduce(total)
        assert total.item() / 2 == 4.0

        model = torch.nn.ParameterDict({
            'both': torch.nn.Parameter(torch.zeros(2, 3)),
            'rank1_only': torch.nn.Parameter(torch.zeros(4)),
            'unused': torch.nn.Parameter(torch.zeros(5)),
        })
        loss = (model['both'] * (rank + 1)).sum()  # gradients 1 and 2
        if rank == 1:
            loss = loss + (model['rank1_only'] * 4).sum()  # gradients none and 4
        loss.backward()
        average_gradients(model)
        assert torch.equal(model['both'].grad, torch.full((2, 3), 1.5))
        assert torch.equal(model['rank1_only'].grad, torch.full((4,), 2.0))
        assert model['unused'].grad is None
    finally:
        dist.destroy_process_group()


@needs_posix
def test_helpers_agree_across_ranks(tmp_path):
    mp.spawn(_check_helpers, args=(tmp_path / 'init',), nprocs=2)


def test_helpers_do_nothing_without_ddp():
    model = torch.nn.Linear(2, 1)
    model(torch.ones(1, 2)).sum().backward()
    before = [p.grad for p in model.parameters()]
    average_gradients(model)
    assert all(p.grad is g for p, g in zip(model.parameters(), before))
    assert rank_weight(7) == 1.0


# ---------------------------------------------------------------------------
# Full training runs
# ---------------------------------------------------------------------------
_SETUP = """
import os, sys
import torch
import scmidas
from scmidas.config import configs_all

rank = int(os.environ.get('LOCAL_RANK', 0))
configs_all['default'].update(num_workers=0, pin_memory=False,
                              dims_shared_enc=[32, 16], dims_shared_dec=[16, 32])

def finish(model, **extra):
    torch.save({'net': model.net.state_dict(), 'dsc': model.dsc.state_dict(), **extra}, f'rank{rank}.pt')
    torch.distributed.barrier()  # the test stops all ranks once rank 0 exits
"""

# A user who does not set a seed. A high s_drop_rate makes ranks that decide on
# their own disagree within a few steps.
_UNSEEDED = _SETUP + """
if __name__ == '__main__':
    torch.manual_seed(rank)
    configs_all['default']['s_drop_rate'] = 0.5
    noise = []
    sample = scmidas.model.VAE.sample_gaussian
    def record(mu, logvar):
        z = sample(mu, logvar)
        noise.append(((z - mu) / (0.5 * logvar).exp()).detach().flatten()[:3])
        return z
    scmidas.model.VAE.sample_gaussian = staticmethod(record)
    mdata = scmidas.datasets.quickstart()
    model = scmidas.integrate(mdata, seed=None, max_epochs=1, batch_size=65, accelerator='cpu',
                              devices=2, strategy=sys.argv[1], save_model_path='ckpt')
    assert ('X_midas' in mdata.obsm) == (rank == 0)
    finish(model, noise=noise[0])
"""

# No latent noise or dropout, and double precision, so that runs with different
# numbers of processes can be compared number by number. Two of the four batches
# also get (random) ATAC data in three chunks, like chromosomes.
_EXACT = _SETUP + """
import anndata
import lightning as L
import mudata
import numpy as np

if __name__ == '__main__':
    L.seed_everything(0)
    scmidas.model.VAE.sample_gaussian = staticmethod(lambda mu, logvar: mu)
    configs_all['default'].update(drop=0, s_drop_rate=0)
    mdata = scmidas.datasets.quickstart()
    rna, adt = mdata['rna'], mdata['adt']
    obs = rna.obs.loc[rna.obs['batch'].isin(['p1_0', 'p3_0']), ['batch']]
    counts = np.random.default_rng(0).poisson(0.3, (len(obs), 60)).astype('float32')
    mdata = mudata.MuData({'rna': rna, 'adt': adt, 'atac': anndata.AnnData(counts, obs=obs)})
    scmidas.MIDAS.setup_mudata(mdata, batch_key='batch', dims_x={'atac': [30, 20, 10]})
    model = scmidas.MIDAS(mdata, batch_size=64, save_model_path='ckpt')
    # The batch label encoder always builds float32 input.
    model.net.s_encoder.s_encoder.register_forward_pre_hook(lambda module, args: (args[0].double(),))
    model.train(max_epochs=1, accelerator='cpu', devices=int(sys.argv[1]), strategy='ddp',
                precision='64-true', enable_progress_bar=False)
    finish(model, steps=model.trainer.fit_loop.total_batch_idx + 1,
           metrics={k: v.item() for k, v in model.trainer.callback_metrics.items()})
"""


def _run(folder, script, arg, n_ranks):
    folder.mkdir()
    (folder / 'train.py').write_text(script)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2'}
    with open(folder / 'log.txt', 'w') as log:
        proc = subprocess.Popen(
            [sys.executable, 'train.py', arg], cwd=folder, env=env,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            code = proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            code = 'timeout, the ranks are probably deadlocked'
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # also stops the other ranks
            except ProcessLookupError:
                pass
            proc.wait()
    assert code == 0, f'{code}\n' + (folder / 'log.txt').read_text()[-3000:]
    return [torch.load(folder / f'rank{r}.pt', weights_only=True) for r in range(n_ranks)]


def _assert_same_weights(a, b, **tolerance):
    for part in ('net', 'dsc'):
        for name, value in a[part].items():
            torch.testing.assert_close(value, b[part][name], msg=lambda m: f'{part}.{name}: {m}', **tolerance)


@needs_posix
@pytest.mark.parametrize('strategy', ['ddp', 'ddp_find_unused_parameters_true'])
def test_unseeded_training_finishes_and_keeps_ranks_in_sync(tmp_path, strategy):
    ranks = _run(tmp_path / 'run', _UNSEEDED, strategy, n_ranks=2)
    _assert_same_weights(*ranks, rtol=0, atol=0)
    # Different cells must not share the same latent noise.
    assert not torch.allclose(ranks[0]['noise'], ranks[1]['noise'], atol=1e-3)


@needs_posix
def test_training_does_not_depend_on_the_number_of_processes(tmp_path):
    single, = _run(tmp_path / 'one', _EXACT, '1', n_ranks=1)
    three = _run(tmp_path / 'three', _EXACT, '3', n_ranks=3)  # shares of 22, 21 and 21 cells

    assert single['steps'] == three[0]['steps'] > 20
    assert 'recon_loss/atac_epoch' in single['metrics']
    _assert_same_weights(three[0], three[2], rtol=0, atol=0)
    _assert_same_weights(single, three[0], rtol=1e-6, atol=1e-7)
    assert single['metrics'].keys() == three[0]['metrics'].keys()
    for name, value in single['metrics'].items():
        assert three[0]['metrics'][name] == pytest.approx(value, rel=1e-4), name
