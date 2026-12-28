"""Small models and datasets shared by the tests."""
import anndata as ad
import mudata as mu
import numpy as np

import scmidas

TRAINER = dict(accelerator='cpu', devices=1, logger=False, enable_progress_bar=False, enable_model_summary=False)
ATAC_CHUNKS = {'atac': [30, 20, 10]}


def small_configs(**changes):
    configs = scmidas.load_config()
    configs.update(num_workers=0, pin_memory=False, dims_shared_enc=[32, 16], dims_shared_dec=[16, 32])
    configs.update(changes)
    return configs


def rna_adt(**names):
    """The quickstart data. ``rna_adt(adt='prot')`` renames a modality."""
    mdata = scmidas.datasets.quickstart()
    return mu.MuData({names.get(m, m): mdata[m].copy() for m in ('rna', 'adt')})


def rna_adt_atac():
    mdata = rna_adt()
    obs = mdata['rna'].obs[['batch']]
    counts = np.random.default_rng(0).poisson(0.3, (len(obs), 60)).astype('float32')
    return mu.MuData({'rna': mdata['rna'], 'adt': mdata['adt'], 'atac': ad.AnnData(counts, obs=obs)})


def build(mdata, folder, *, dims_x=None, configs=None, batch_size=100, **kwargs):
    scmidas.MIDAS.setup_mudata(mdata, dims_x=dims_x)
    return scmidas.MIDAS(
        mdata, configs=configs or small_configs(), batch_size=batch_size,
        save_model_path=str(folder / 'checkpoints'), **kwargs,
    )


def train(model, **kwargs):
    model.train(**{'max_epochs': 1, 'limit_train_batches': 6, **TRAINER, **kwargs})
