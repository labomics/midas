"""Cells must be matched across modalities by name, not by their position."""
import mudata as mu
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp

import scmidas

from .helpers import build, rna_adt


def _dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def _shuffled(adata, seed=0):
    return adata[np.random.default_rng(seed).permutation(adata.n_obs)].copy()


def test_cells_are_paired_by_name(tmp_path):
    mdata = rna_adt()
    shuffled = mu.MuData({'rna': mdata['rna'], 'adt': _shuffled(mdata['adt'])})
    model = build(shuffled, tmp_path)
    for batch, dataset in zip(model.batch_names, model.datalist):
        if set(dataset.data) != {'rna', 'adt'}:
            continue
        names = shuffled['rna'].obs_names[shuffled['rna'].obs['batch'] == batch]
        x = [dataset[i]['x'] for i in range(len(dataset))]
        for m in ('rna', 'adt'):
            np.testing.assert_array_equal(np.stack([c[m] for c in x]), _dense(shuffled[m][names].X))


def test_order_of_cells_does_not_change_the_results(tmp_path):
    mdata = rna_adt()
    shuffled = mu.MuData({'rna': _shuffled(mdata['rna'], 1), 'adt': _shuffled(mdata['adt'], 2)})
    model, other = build(mdata, tmp_path), build(shuffled, tmp_path)
    other.net.load_state_dict(model.net.state_dict())

    expected = pd.DataFrame(model.get_latent_representation(), index=mdata.obs_names)
    # The rows follow the MuData that is passed, whatever its order.
    for target in (mdata, shuffled):
        for m in (model, other):
            z = m.get_latent_representation(target)
            np.testing.assert_allclose(z, expected.loc[target.obs_names], atol=1e-5)
    adt = other.get_imputed_values(mdata, modality='adt')
    np.testing.assert_allclose(adt, model.get_imputed_values(modality='adt'), rtol=1e-4)


@pytest.mark.parametrize('modality', ['rna', 'adt'])
def test_different_cells_in_a_batch_are_rejected(tmp_path, modality):
    mdata = rna_adt()
    adatas = {m: mdata[m] for m in mdata.mod}
    drop = adatas[modality].obs_names[adatas[modality].obs['batch'] == 'p3_0'][:50]
    adatas[modality] = adatas[modality][~adatas[modality].obs_names.isin(drop)].copy()
    with pytest.raises(ValueError, match="batch 'p3_0' have different cells: .*50 "):
        build(mu.MuData(adatas), tmp_path)


def test_repeated_barcodes_are_rejected():
    mdata = rna_adt()
    adatas = {m: mdata[m] for m in mdata.mod}
    for adata in adatas.values():
        adata.obs_names = [name.rsplit('_', 1)[1] for name in adata.obs_names]
    with pytest.raises(ValueError, match='stand for more than one cell'):
        scmidas.MIDAS.setup_mudata(mu.MuData(adatas))
    # The advice in the message works.
    for adata in adatas.values():
        adata.obs_names = adata.obs['batch'].astype(str) + '_' + adata.obs_names
    scmidas.MIDAS.setup_mudata(mu.MuData(adatas))


def _write_batch(folder, modalities, cell_names):
    (folder / 'mat').mkdir(parents=True)
    for i, m in enumerate(modalities):
        counts = np.random.default_rng(i).poisson(1, (len(cell_names), 5))
        scipy.io.mmwrite(folder / 'mat' / f'{m}.mtx', sp.csr_matrix(counts))
    pd.DataFrame({'x': cell_names}).to_csv(folder / 'cell_names.csv')


@pytest.mark.parametrize('names,expected', [
    ((['a', 'b'], ['c', 'd'], ['e', 'f']), ['a', 'b', 'c', 'd', 'e', 'f']),
    ((['a', 'b'], ['a', 'b'], ['a', 'b']), ['b0_a', 'b0_b', 'b1_a', 'b1_b', 'b2_a', 'b2_b']),
])
def test_from_dir_keeps_cells_of_different_batches_apart(tmp_path, names, expected):
    (tmp_path / 'feat').mkdir()
    (tmp_path / 'feat' / 'feat_dims.toml').write_text('rna = [5]\nadt = [5]\n')
    for i, modalities in enumerate((['rna'], ['adt'], ['rna', 'adt'])):
        _write_batch(tmp_path / f'b{i}', modalities, names[i])
    mdata = scmidas.datasets.from_dir(tmp_path)
    assert sorted(mdata.obs_names) == expected
    scmidas.MIDAS.setup_mudata(mdata)
