"""Training must not depend on what was done with the model before."""
import logging

import anndata as ad
import lightning as L
import mudata as mu
import pytest
import torch
from lightning.pytorch.loggers import CSVLogger

import scmidas

from .helpers import ATAC_CHUNKS, build, rna_adt, rna_adt_atac, small_configs, train


needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')


class _Record(L.Callback):
    def __init__(self):
        self.modes = []

    def on_train_batch_end(self, trainer, model, *args):
        self.modes.append((model.net.training, model.dsc.training))


@pytest.mark.parametrize('before', [
    lambda model: None,
    lambda model: model.get_latent_representation(),
    lambda model: model.eval(),
], ids=['nothing', 'prediction', 'eval'])
def test_training_uses_training_mode(tmp_path, before):
    model, record = build(rna_adt(), tmp_path), _Record()
    train(model)
    before(model)
    train(model, callbacks=[record])
    assert record.modes == [(True, True)] * 6


def test_prediction_keeps_the_mode(tmp_path):
    model = build(rna_adt(), tmp_path)
    for mode in (True, False):
        model.train(mode)
        model.predict(verbose=False)
        assert model.net.training is mode


def test_eval_and_train_mode_work_as_in_pytorch(tmp_path):
    model = build(rna_adt(), tmp_path)
    assert model.eval() is model
    assert not model.training and not model.net.training and not model.dsc.training
    assert model.train(True) is model
    assert model.training and model.net.training and model.dsc.training


@pytest.mark.parametrize('max_steps', [5, 20])  # within and after the first epoch of 16 steps
def test_max_steps(tmp_path, max_steps):
    record = _Record()
    train(build(rna_adt(), tmp_path), max_epochs=None, max_steps=max_steps,
          limit_train_batches=None, limit_val_batches=0, callbacks=[record])
    assert len(record.modes) == max_steps


@pytest.mark.parametrize('accelerator,precision', [
    ('cpu', 'bf16-mixed'),
    pytest.param('gpu', 'bf16-mixed', marks=needs_gpu),
    pytest.param('gpu', '16-mixed', marks=needs_gpu),
])
def test_mixed_precision_with_atac(tmp_path, accelerator, precision):
    losses = []
    for p in ('32-true', precision):
        L.seed_everything(0, verbose=False)
        model = build(rna_adt_atac(), tmp_path, dims_x=ATAC_CHUNKS)
        train(model, accelerator=accelerator, precision=p)
        losses.append(model.trainer.callback_metrics['loss/net_epoch'].item())
    assert losses[0] == pytest.approx(losses[1], rel=1e-2)
    assert losses[0] != losses[1]  # the lower precision was really used


def test_prediction_uses_the_device_of_the_training(tmp_path):
    model = build(rna_adt(), tmp_path)
    train(model)
    model.predict(verbose=False)
    assert next(model.net.parameters()).device.type == 'cpu'


def test_umap_logging_without_tensorboard(tmp_path, caplog):
    model = build(rna_adt(), tmp_path, viz_umap_tb=True, n_save=1)
    with caplog.at_level(logging.WARNING, logger='scmidas'):
        train(model, logger=CSVLogger(tmp_path))
    assert 'needs a TensorBoardLogger' in caplog.text
    assert len(list((tmp_path / 'checkpoints' / 'figs').glob('*.png'))) == 2


def test_ddp_sampler_type_without_ddp(tmp_path):
    train(build(rna_adt(), tmp_path, sampler_type='ddp'))


def test_integrate_keeps_registered_atac_chunks(tmp_path):
    kwargs = dict(configs=small_configs(), max_epochs=1, accelerator='cpu', save_model_path=str(tmp_path))
    mdata = rna_adt_atac()
    scmidas.MIDAS.setup_mudata(mdata, dims_x=ATAC_CHUNKS)
    assert scmidas.integrate(mdata, **kwargs).dims_x['atac'] == [30, 20, 10]
    assert 'X_midas' in mdata.obsm
    model = scmidas.integrate(rna_adt_atac(), dims_x={'atac': [40, 20]}, **kwargs)
    assert model.dims_x['atac'] == [40, 20]
    assert model.configs['dims_shared_enc'] == [32, 16]


def test_integrate_ignores_an_outdated_registration(tmp_path):
    mdata = rna_adt()
    scmidas.MIDAS.setup_mudata(mdata)
    mdata.mod['rna'] = mdata['rna'][:, :100].copy()
    model = scmidas.integrate(mdata, configs=small_configs(), max_epochs=1, accelerator='cpu',
                              save_model_path=str(tmp_path))
    assert model.dims_x == {'rna': [100], 'adt': [224]}


def test_integrate_warns_if_real_data_get_the_quickstart_epochs(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(scmidas.MIDAS, 'train', lambda self, *args, **kwargs: None)
    kwargs = dict(configs=small_configs(), save_model_path=str(tmp_path))
    small = rna_adt()
    scmidas.integrate(small, **kwargs)
    copies = {}
    for m in ('rna', 'adt'):
        copies[m] = ad.concat([small[m], small[m]], index_unique='-')
        copies[m].obs['batch'] = small[m].obs['batch'].astype(str).tolist() * 2
    scmidas.integrate(mu.MuData(copies), max_epochs=2000, **kwargs)
    assert 'integrate() trains for only' not in caplog.text
    scmidas.integrate(mu.MuData(copies), **kwargs)
    assert 'integrate() trains for only 65 epochs' in caplog.text


def test_integrate_uses_the_quickstart_learning_rate_only_for_the_quickstart(tmp_path, monkeypatch):
    monkeypatch.setattr(scmidas.MIDAS, 'train', lambda self, *args, **kwargs: None)

    def learning_rates(**kwargs):
        configs = scmidas.integrate(rna_adt(), save_model_path=str(tmp_path), **kwargs).configs
        return configs['lr_net'], configs['lr_dsc']
    assert learning_rates() == (3e-4, 3e-4)
    assert learning_rates(max_epochs=2000) == (1e-4, 1e-4)
    assert learning_rates(max_epochs=2000, configs=small_configs(lr_net=5e-4)) == (5e-4, 1e-4)


def test_default_loss_weights_are_those_of_the_paper():
    """Supplementary Table 14: alpha = 50, beta_s = 30, beta_x = 4, gamma = 1000."""
    alpha, beta_s, beta_x, gamma = 50, 30, 4, 1000
    configs = scmidas.config.load_config()
    assert configs['lam_alignment'] == alpha          # Eq. 19
    assert configs['lam_dsc'] == beta_s               # Eq. 23
    assert configs['lam_kld_c'] == 1                  # Eq. 30
    assert configs['lam_kld_u'] == 1 + beta_x         # Eq. 30 + Eq. 23
    assert configs['lam_recon_s'] == gamma + beta_x   # Eq. 30 + Eq. 23
