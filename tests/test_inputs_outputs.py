"""Unusual inputs must work or fail with a clear message, and outputs must be complete."""
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp
import torch

import scmidas
from scmidas.nn import distribution_registry, transform_registry
from scmidas.utils import load_predicted, z_to_adata_or_mdata

from .helpers import ATAC_CHUNKS, build, rna_adt, rna_adt_atac, small_configs, train

matplotlib.use('Agg')


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def test_masks_of_any_dtype_and_for_absent_modalities(tmp_path):
    mask = np.arange(500) % 2
    latents = []
    for dtype in ('float32', 'float64', 'int64', 'bool'):
        mdata = rna_adt()
        mdata['rna'].uns['mask_p1_0'] = mask.astype(dtype)
        mdata['rna'].uns['mask_p2_0'] = mask.astype(dtype)  # p2_0 has no RNA
        torch.manual_seed(0)
        latents.append(build(mdata, tmp_path).get_latent_representation())
    for z in latents[1:]:
        np.testing.assert_array_equal(z, latents[0])


@pytest.mark.parametrize('value', [-1, np.nan, np.inf])
def test_values_that_are_not_counts_are_rejected(tmp_path, value):
    mdata = rna_adt()
    x = np.array(mdata['rna'].X.todense())
    x[3, 4] = value
    mdata['rna'].X = x
    with pytest.raises(ValueError, match="'rna' has negative, infinite or NaN"):
        build(mdata, tmp_path)


def _normalize(adata):
    x = np.array(adata.X.todense())
    adata.X = np.log1p(1e4 * x / np.maximum(x.sum(1, keepdims=True), 1)).astype('float32')


def test_warns_about_normalized_data_but_not_about_counts(tmp_path, caplog):
    build(rna_adt(), tmp_path)
    assert 'raw counts' not in caplog.text
    mdata = rna_adt()
    _normalize(mdata['rna'])
    build(mdata, tmp_path)
    assert "The data of modality 'rna' are not integers" in caplog.text
    assert "The data of modality 'adt'" not in caplog.text


def test_warns_if_binarization_would_remove_values(tmp_path, caplog):
    mdata = rna_adt_atac()
    build(mdata, tmp_path, dims_x=ATAC_CHUNKS)
    assert 'binarization' not in caplog.text
    mdata['atac'].X = mdata['atac'].X * 0.1  # like TF-IDF
    build(mdata, tmp_path, dims_x=ATAC_CHUNKS)
    assert "'atac' have values between 0 and 0.5, which binarization sets to 0" in caplog.text


@pytest.mark.parametrize('rna_type, adt_type', [(int, str), (int, float), (float, str), (str, 'category')])
def test_batches_of_different_types_are_the_same_batch(tmp_path, rna_type, adt_type):
    numbers = {'p1_0': 1, 'p2_0': 2, 'p3_0': 3, 'p4_0': 4}
    mdata = rna_adt()
    for m, dtype in (('rna', rna_type), ('adt', adt_type)):
        batches = mdata[m].obs['batch'].astype(str).map(numbers).astype(int)
        mdata[m].obs['batch'] = batches.astype(str).astype(dtype) if dtype == 'category' else batches.astype(dtype)
    model = build(mdata, tmp_path)
    assert [str(b) for b in model.batch_names] == ['1', '2', '3', '4']
    assert model.combs == [['rna'], ['adt'], ['rna', 'adt'], ['rna', 'adt']]


def test_numeric_batches_keep_their_numeric_order():
    mdata = rna_adt()
    for m in ('rna', 'adt'):
        mdata[m].obs['batch'] = mdata[m].obs['batch'].astype(str).map(
            {'p1_0': 10, 'p2_0': 9, 'p3_0': 2, 'p4_0': 1}).astype(int)
    assert scmidas.MIDAS.get_info_from_mdata(mdata)[2].tolist() == [1, 2, 9, 10]


def test_cells_without_a_batch_are_rejected(tmp_path):
    mdata = rna_adt()
    batches = mdata['adt'].obs['batch'].astype(object)
    batches.iloc[:7] = np.nan
    mdata['adt'].obs['batch'] = batches
    with pytest.raises(ValueError, match="7 cells of modality 'adt' have no batch"):
        build(mdata, tmp_path)


@pytest.mark.parametrize('shape', [(7,), (1, 500)])
def test_masks_of_the_wrong_shape_are_rejected(tmp_path, shape):
    mdata = rna_adt()
    mdata['rna'].uns['mask_p1_0'] = np.ones(shape)
    with pytest.raises(ValueError, match="mask of modality 'rna' has the shape"):
        build(mdata, tmp_path)


@pytest.mark.parametrize('n_adt', [20, 40])
def test_directory_with_different_row_numbers_is_rejected(tmp_path, n_adt):
    (tmp_path / 'feat').mkdir()
    (tmp_path / 'feat' / 'feat_dims.toml').write_text('rna = [5]\nadt = [3]\n')
    (tmp_path / 'b0' / 'mat').mkdir(parents=True)
    scipy.io.mmwrite(tmp_path / 'b0' / 'mat' / 'rna.mtx', sp.csr_matrix(np.ones((30, 5))))
    scipy.io.mmwrite(tmp_path / 'b0' / 'mat' / 'adt.mtx', sp.csr_matrix(np.ones((n_adt, 3))))
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match='different numbers of cells'):
        scmidas.MIDAS.configure_data_from_dir(small_configs(), str(tmp_path))


def test_negative_values_are_fine_if_the_model_can_use_them(tmp_path):
    mdata = rna_adt(adt='prot')
    mdata['prot'].X = np.array(mdata['prot'].X.todense()) - 1
    distribution_registry.register('gauss', torch.nn.MSELoss(reduction='none'), lambda x: x, lambda x: x)
    build(mdata, tmp_path, configs=small_configs(distribution_dec_prot='gauss'))


def test_new_modality_needs_its_configs(tmp_path):
    with pytest.raises(ValueError, match="distribution_dec_prot.*for modality 'prot'"):
        build(rna_adt(adt='prot'), tmp_path)
    for key in ('distribution_dec_prot', 'trsf_before_enc_prot'):
        configs = small_configs(**{'distribution_dec_prot': 'POISSON', key: 'unknown'})
        with pytest.raises(KeyError, match='"unknown" is not registered'):
            build(rna_adt(adt='prot'), tmp_path, configs=configs)


def test_new_modality_as_in_the_docs(tmp_path):
    transform_registry.register('asinh5', lambda x: torch.asinh(x / 5), lambda x: 5 * torch.sinh(x))
    distribution_registry.register(
        'my_dist', torch.nn.PoissonNLLLoss(log_input=False, reduction='none'), torch.poisson,
        torch.nn.Softplus(),
    )
    configs = small_configs(trsf_before_enc_prot='asinh5', distribution_dec_prot='my_dist')
    model = build(rna_adt(adt='prot'), tmp_path, configs=configs)  # no lam_recon_prot
    train(model)
    out = model.predict(impute=True, batch_correct=True, verbose=False)
    assert (out['p1_0']['x_bc']['prot'] >= 0).all()


def test_poisson_output_is_a_rate_without_log1p(tmp_path):
    configs = small_configs()
    del configs['trsf_before_enc_adt']
    model = build(rna_adt(), tmp_path, configs=configs)
    out = {'rna': torch.tensor([[-1.0]]), 'adt': torch.tensor([[-1.0]])}
    for x in model.net.gen_real_data(out, sampling=False).values():
        torch.testing.assert_close(x, torch.tensor([[-1.0]]).exp())


@pytest.mark.parametrize('extension', ['mtx', 'csv', 'csv.gz'])
def test_directory_without_masks(tmp_path, extension):
    data = tmp_path / 'data'
    (data / 'feat').mkdir(parents=True)
    (data / 'feat' / 'feat_dims.toml').write_text('rna = [30]\n')
    for b in range(2):
        (data / f'b{b}' / 'mat').mkdir(parents=True)
        counts = np.random.default_rng(b).poisson(1, (20, 30))
        path = data / f'b{b}' / 'mat' / f'rna.{extension}'
        if extension == 'mtx':
            scipy.io.mmwrite(path, sp.csr_matrix(counts))
        else:
            pd.DataFrame(counts).to_csv(path)
    with pytest.warns(DeprecationWarning, match='configure_data_from_dir'):
        model = scmidas.MIDAS.configure_data_from_dir(small_configs(), str(data), format=extension[:3])
    assert model.predict(verbose=False)['b1']['z_c']['joint'].shape == (20, 32)


def test_submodule_nn_is_not_hidden_by_torch():
    assert scmidas.nn.transform_registry is transform_registry


# ---------------------------------------------------------------------------
# Predictions on disk
# ---------------------------------------------------------------------------
def test_second_prediction_replaces_the_first(tmp_path):
    model, folder = build(rna_adt(), tmp_path), str(tmp_path / 'pred')
    model.predict(save_dir=folder, impute=True, return_in_memory=False, verbose=False)
    keep = tmp_path / 'pred' / 'p1_0' / 'z' / 'joint' / 'notes.txt'
    keep.write_text('not ours')
    model.batch_size = 300
    model.predict(save_dir=folder, return_in_memory=False, verbose=False)
    keep.unlink()
    out = load_predicted(folder, dim_c=32)
    assert {b: len(d['z_c']['joint']) for b, d in out.items()} == dict.fromkeys(model.batch_names, 400)
    # Variables that the second run did not compute are still there.
    assert out['p1_0']['x_impt']['adt'].shape == (400, 224)


@pytest.mark.parametrize('save_format', ['npy', 'csv'])
def test_predictions_on_disk_equal_those_in_memory(tmp_path, save_format):
    mdata = rna_adt()
    mdata['rna'].uns['mask_p1_0'] = np.ones(500)
    model = build(mdata, tmp_path, batch_size=133)  # the last minibatch has 1 cell
    out = model.predict(save_dir=str(tmp_path / 'pred'), save_format=save_format, input=True, verbose=False)
    disk = load_predicted(str(tmp_path / 'pred'), save_format=save_format, dim_c=32)
    assert len(out['disk']['manifest']['p1_0']['mask']['rna']) == 1
    for batch, variables in out['memory'].items():
        for var, arrays in variables.items():
            for key, x in arrays.items():
                np.testing.assert_allclose(disk[batch][var][key], x, rtol=1e-6)
    assert disk['p1_0']['mask']['rna'].dtype == np.float32


def test_umap_from_saved_predictions(tmp_path):
    model = build(rna_adt(), tmp_path)
    model.predict(save_dir=str(tmp_path / 'pred'), return_in_memory=False, verbose=False)
    adatas, _ = model.get_emb_umap(pred_dir=str(tmp_path / 'pred'), n_obs=200, drop_u_umap=True, verbose=False)
    assert adatas[0].obsm['X_umap'].shape == (200, 2)


def test_mosaic_input_as_mudata(tmp_path):
    model = build(rna_adt(), tmp_path)
    pred = model.predict(input=True, verbose=False)
    mdata = z_to_adata_or_mdata(pred)
    assert mdata.n_obs == 1600
    assert (mdata['rna'].n_obs, mdata['adt'].n_obs) == (1200, 1200)
    for batch, d in pred.items():
        rows = (mdata.obs['batch'] == batch).to_numpy()
        np.testing.assert_array_equal(mdata.obsm['z_c'][rows], d['z_c']['joint'])
        for m, x in d['x'].items():
            np.testing.assert_array_equal(mdata[m][mdata[m].obs['batch'] == batch].X, x)


def test_complete_predictions_as_mudata(tmp_path):
    pred = build(rna_adt(), tmp_path).predict(impute=True, verbose=False)
    mdata = z_to_adata_or_mdata(pred)
    assert mdata.obs_names.tolist() == [str(i) for i in range(1600)]
    np.testing.assert_array_equal(mdata.obsm['z_u'], np.concatenate([d['z_u']['joint'] for d in pred.values()]))


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def test_umap_is_recomputed_only_for_a_new_embedding():
    mdata = scmidas.datasets.quickstart()
    rng = np.random.default_rng(0)
    mdata.obsm['X_midas'] = rng.normal(size=(1600, 8)).astype('float32')

    def coordinates(data):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return scmidas.pl.umap(data, color='batch', obs_keys=('celltype',), show=False, shuffle=False).obsm['X_umap']

    first = coordinates(mdata).copy()
    np.testing.assert_array_equal(coordinates(mdata), first)
    subset = np.arange(1600) % 2 == 0
    np.testing.assert_array_equal(coordinates(mdata[subset].copy()), first[subset])
    mdata.obsm['X_midas'] = rng.normal(size=(1600, 8)).astype('float32')
    assert not np.array_equal(coordinates(mdata), first)


def test_modality_grid_with_one_batch(tmp_path, monkeypatch):
    import mudata as mu
    mdata = rna_adt()
    mdata = mu.MuData({m: mdata[m][mdata[m].obs['batch'] == 'p3_0'].copy() for m in mdata.mod})
    model = build(mdata, tmp_path)
    monkeypatch.setattr(matplotlib.pyplot, 'show', lambda: None)
    adata = scmidas.pl.modality_grid(model, mdata, label_key='celltype', transpose=True)
    assert set(adata.obs['type']) == {'RNA', 'ADT', 'JOINT'}


def test_batch_names_with_a_slash_can_be_saved_and_loaded(tmp_path):
    mdata = rna_adt()
    for m in ('rna', 'adt'):
        mdata[m].obs['batch'] = 'donor/' + mdata[m].obs['batch'].astype(str)
    out = build(mdata, tmp_path).predict(save_dir=str(tmp_path / 'pred'), input=True, verbose=False)['memory']
    loaded = load_predicted(str(tmp_path / 'pred'), dim_c=32)
    assert list(loaded) == [str(b) for b in out] == [f'donor/p{i}_0' for i in (1, 2, 3, 4)]
    for batch in out:
        np.testing.assert_array_equal(loaded[batch]['z_c']['joint'], out[batch]['z_c']['joint'])
    assert list(load_predicted(str(tmp_path / 'pred'), dim_c=32, batch_names=['donor/p2_0'])) == ['donor/p2_0']
