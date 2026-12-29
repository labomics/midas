"""A loaded model must behave like the saved one, or loading must fail."""
import logging

import mudata as mu
import numpy as np
import pytest
import torch

import scmidas

from .helpers import ATAC_CHUNKS, build, rna_adt, rna_adt_atac, train


def _assert_same_imputation(a, b):
    for m in ('rna', 'adt'):
        x, y = (model.get_imputed_values(rna_adt_registered(), modality=m) for model in (a, b))
        np.testing.assert_allclose(x, y, rtol=1e-4)


def rna_adt_registered():
    mdata = rna_adt()
    scmidas.MIDAS.setup_mudata(mdata)
    return mdata


def _reloaded(mdata, path):
    mdata.write_h5mu(path)
    return mu.read_h5mu(path)


def _other_order(mdata):
    return mu.MuData({m: mdata[m] for m in reversed(list(mdata.mod))})


@pytest.mark.parametrize('change', [_reloaded, lambda mdata, path: _other_order(mdata)], ids=['h5mu', 'order'])
def test_load_keeps_the_order_of_modalities(tmp_path, change):
    mdata = rna_adt()
    model = build(mdata, tmp_path)
    model.save(str(tmp_path / 'model'))
    loaded = scmidas.MIDAS.load(str(tmp_path / 'model'), change(mdata, tmp_path / 'data.h5mu'))
    assert list(loaded.dims_x) == loaded.mods == ['rna', 'adt']
    _assert_same_imputation(model, loaded)


def test_checkpoint_keeps_the_order_of_modalities(tmp_path):
    model = build(rna_adt(), tmp_path)
    model.save_checkpoint(str(tmp_path / 'model.pt'))
    other = build(_other_order(rna_adt()), tmp_path)
    assert list(other.dims_x) == ['adt', 'rna']
    other.load_checkpoint(str(tmp_path / 'model.pt'))
    _assert_same_imputation(model, other)


def test_registration_in_h5mu_keeps_the_order_of_modalities(tmp_path):
    """So checkpoints of versions before 0.3.3, which lack the order, still fit."""
    mdata = _reloaded(rna_adt_registered(), tmp_path / 'data.h5mu')
    assert list(scmidas.MIDAS(mdata).dims_x) == ['rna', 'adt']


def test_checkpoint_with_other_dimensions_is_rejected(tmp_path):
    build(rna_adt_atac(), tmp_path, dims_x=ATAC_CHUNKS).save_checkpoint(str(tmp_path / 'model.pt'))
    other = build(rna_adt_atac(), tmp_path, dims_x={'atac': [20, 30, 10]})
    with pytest.raises(ValueError, match='feature dimensions'):
        other.load_checkpoint(str(tmp_path / 'model.pt'))


def test_load_uses_the_saved_atac_chunks(tmp_path):
    model = build(rna_adt_atac(), tmp_path, dims_x=ATAC_CHUNKS)
    model.save(str(tmp_path / 'model'))
    loaded = scmidas.MIDAS.load(str(tmp_path / 'model'), rna_adt_atac())
    assert loaded.dims_x == model.dims_x


def test_load_works_without_the_gpu_of_the_saved_model(tmp_path, monkeypatch):
    model = build(rna_adt(), tmp_path)
    model.save(str(tmp_path / 'model'))
    model.save_checkpoint(str(tmp_path / 'model.pt'))
    locations, load = [], torch.load
    monkeypatch.setattr(torch, 'load', lambda *a, **k: locations.append(k.get('map_location')) or load(*a, **k))
    scmidas.MIDAS.load(str(tmp_path / 'model'), rna_adt()).load_checkpoint(str(tmp_path / 'model.pt'))
    assert locations == ['cpu', 'cpu']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_model_saved_from_gpu_loads_without_gpu(tmp_path):
    import os
    import subprocess
    import sys
    model = build(rna_adt(), tmp_path)
    train(model, accelerator='gpu')
    model.get_latent_representation()  # leaves the model on the GPU
    model.save(str(tmp_path / 'model'))
    code = "import scmidas, sys; scmidas.MIDAS.load(sys.argv[1], scmidas.datasets.quickstart())"
    subprocess.run([sys.executable, '-c', code, str(tmp_path / 'model')], check=True, timeout=120,
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})


def test_batches_with_other_names_are_reported(tmp_path, caplog):
    build(rna_adt(), tmp_path).save(str(tmp_path / 'model'))
    with caplog.at_level(logging.WARNING, logger='scmidas'):
        scmidas.MIDAS.load(str(tmp_path / 'model'), rna_adt())
        assert not caplog.records
        query = rna_adt()
        for adata in query.mod.values():
            adata.obs['batch'] = 'query_' + adata.obs['batch'].astype(str)
        scmidas.MIDAS.load(str(tmp_path / 'model'), query)
    assert 'query_p1_0 = p1_0' in caplog.text


def test_other_number_of_batches_is_rejected(tmp_path):
    build(rna_adt(), tmp_path).save(str(tmp_path / 'model'))
    mdata = rna_adt()
    mdata = mu.MuData({m: mdata[m][mdata[m].obs['batch'] != 'p4_0'].copy() for m in mdata.mod})
    with pytest.raises(ValueError, match='number of batches'):
        scmidas.MIDAS.load(str(tmp_path / 'model'), mdata)


def test_optimizer_state_survives_load_and_save(tmp_path):
    model = build(rna_adt(), tmp_path)
    train(model)
    model.save(str(tmp_path / 'a'))
    loaded = scmidas.MIDAS.load(str(tmp_path / 'a'), rna_adt(), batch_size=100, save_model_path=str(tmp_path / 'c'))
    loaded.save(str(tmp_path / 'b'))
    a, b = (torch.load(tmp_path / x / 'model.pt', weights_only=False) for x in 'ab')
    assert b['optim_net']['state'].keys() == a['optim_net']['state'].keys() != set()

    # It is used by the first training only; later it would be outdated.
    def steps():
        return max(int(s['step']) for s in loaded.net_optim.state_dict()['state'].values())
    train(loaded)
    assert steps() == 12
    train(loaded)
    assert steps() == 6
