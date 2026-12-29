# Release Notes

All notable changes to this project will be documented in this file.

---

## Version 0.3.x

### v0.3.3 (2026-12-29)

Fixes three problems that gave wrong results without an error, and many smaller
ones. **Models trained with 0.3.2 give the same predictions**, bit for bit, unless you
were affected by one of these problems. New trainings are not bit-identical to 0.3.2,
because one loss weight now has the value of the paper, see below.

*   **⚠️ Fixes — wrong results without an error**
    *   **Cells are paired across modalities by `obs_names`**, as documented.
        Before, row *i* of the RNA was paired with row *i* of the ADT, whatever
        their names. All tutorial datasets and `datasets.from_dir` have the same
        order in all modalities and are not affected, nor is data split from one
        10x file. Your results are affected if, within a batch, the order differs.
        To check:

        ```python
        for b in mdata['rna'].obs['batch'].unique():
            rna, adt = (mdata[m].obs_names[mdata[m].obs['batch'] == b] for m in ('rna', 'adt'))
            print(b, len(adt) == 0 or rna.equals(adt))   # False: train again with 0.3.3
        ```
    *   `MIDAS.load` and `load_checkpoint` keep the order of modalities of the
        saved model. Before, imputed, batch-corrected and translated values could
        belong to another modality if the MuData listed its modalities in another
        order, for example after it was registered and then written to and read
        from an `.h5mu` file. Latent representations were correct.
        `.pt` files from `save_checkpoint` of earlier versions do not contain the
        order; for them, `dims_x` must have the same order as in the training.
    *   Training after a prediction uses dropout and latent sampling again. Before,
        `train()` after `predict()`, `get_latent_representation()`,
        `get_imputed_values()` or `integrate()`, also when fine-tuning a loaded
        model, trained the network in evaluation mode.
*   **⚠️ Change — weight of the batch-label loss is 1004, as in the paper**
    *   In the paper, the weight is `gamma` + `beta_x` = 1000 + 4 (Eq. 30 and 23).
        The package used 1000. The default of `lam_recon_s` is now 1004, and a training
        step equals one of the original code (`reproducibility` branch) up to rounding.
        On the RNA+ADT and RNA+ADT+ATAC tutorial data (200 epochs), batch mixing and the
        agreement with cell types are the same with both values, within the
        differences between random seeds.
        To repeat a training of 0.3.2 bit for bit, set `lam_recon_s` to 1000 in `configs`.
*   **⚠️ Change — learning rate of `integrate(max_epochs=...)`**
    *   With `max_epochs`, `integrate()` now uses the learning rate of the paper
        (1e-4), as the quickstart notebook said. Before, it always used 3e-4, which is
        tuned for the 65 epochs of the quickstart. On the RNA+ADT+ATAC tutorial data
        (200 epochs, 3 seeds), batches were mixed less well with 3e-4 (iLISI 0.59
        instead of 0.74), with the same agreement with cell types. To get the
        old behaviour, pass `configs` with `lr_net` and `lr_dsc` set to 3e-4.
        `MIDAS(...)` with `train()` uses 1e-4 as before.
*   **⚠️ New errors for data that cannot give correct results**
    *   The modalities of a batch have different cells.
    *   Different cells have the same name, for example the same barcode in two
        batches. `datasets.from_dir` adds the batch to the names in this case.
    *   Negative, infinite or NaN values where MIDAS needs counts. Before, all
        results were NaN.
    *   Cells without a batch (NaN in the batch column).
    *   A feature mask whose length is not the number of features.
    *   Modalities with different numbers of rows in `configure_data_from_dir`.
        Before, additional rows were ignored.
    *   A modality without `distribution_dec_<mod>` in the configs is now reported
        when the model is built, not in the first training step.
*   **⚠️ New warnings for data that give worse results**
    *   RNA or ADT values that are not integers. MIDAS needs raw counts, not
        normalized or log-transformed data.
    *   ATAC values between 0 and 0.5, for example from TF-IDF. Binarization sets
        them to 0.
    *   `integrate()` without `max_epochs` for more than 2000 cells. The default of
        65 epochs is tuned for the quickstart data and mixes batches of real data
        less well.
*   **🐛 Fixes — saving and loading**
    *   Models saved from a GPU can be loaded on a machine without one.
    *   `MIDAS.load` uses the saved `dims_x`, so models with ATAC split by
        chromosome load with a new MuData.
    *   `MIDAS.load` shows which batches are matched if their names differ from
        those of the training.
    *   Saving a loaded model keeps the optimizer state.
*   **🐛 Fixes — training**
    *   `integrate()` works with ATAC: it has a new argument `dims_x`, and keeps
        the `dims_x` of an earlier `setup_mudata` call. It also has a new argument
        `configs`.
    *   `train(max_steps=...)` stops. Before, it ran forever.
    *   ATAC can be trained with `precision='16-mixed'` or `'bf16-mixed'`.
    *   `model.eval()` and `model.train(True)` work as in PyTorch.
    *   `viz_umap_tb=True` without TensorBoard warns instead of raising an error.
    *   Predictions run on the device of the training. Before, they used the GPU
        after a training on the CPU.
*   **🐛 Fixes — predictions and plots**
    *   `predict(save_dir=...)` removes the files of an earlier, longer run, which
        `load_predicted` would have added to the new results.
    *   Predictions saved as CSV can be loaded if the last minibatch has one cell.
    *   Predictions of batches with a `/` in their name can be saved and loaded.
    *   `get_emb_umap(pred_dir=...)` works without `pred_format`.
    *   `z_to_adata_or_mdata` accepts mosaic data from `predict(input=True)`.
    *   `scmidas.pl.umap` computes a new UMAP if the embedding has changed.
*   **🐛 Fixes — inputs and new modalities**
    *   The batch column can have different types in the modalities, for example `1`
        in the RNA and `'1'` in the ADT.
    *   Feature masks can have any numeric type, and are ignored for modalities the
        batch does not have.
    *   Without `trsf_before_enc_<mod>`, imputed values of a Poisson modality are
        rates, not log rates.
    *   `lam_recon_<mod>` is optional, and names of distributions and modalities can
        contain `_`, as in the documentation.
    *   `configure_data_from_dir` accepts data without `mask/` and `.csv.gz` files,
        and emits the announced `DeprecationWarning`.
    *   `scmidas.nn` is the module of scmidas, not `torch.nn`.
*   **📚 Docs**
    *   The page on extending MIDAS said that the inverse of a transformation is
        applied after the decoder. It never was, and should not be: the loss is
        computed on the original data. The page now explains the output scale.

### v0.3.2 (2026-12-27)

Multi-GPU (DDP) training now gives the same result as single-GPU training. All
earlier versions, including 0.3.1, have the multi-GPU problems below.
**Single-GPU results are unchanged**, bit for bit.

*   **🐛 Fixes — multi-GPU training**
    *   Gradients are averaged over all GPUs. Before, each GPU trained its own
        copy of the model on its share of the cells, and only the copy of the
        first GPU was kept. No error was shown.
    *   ⚠️ `batch_size` is now the number of cells per training step over all
        GPUs together. It used to be per GPU, so the number of GPUs changed the
        effective batch size. To keep the old size per GPU, multiply
        `batch_size` by the number of GPUs.
    *   An epoch has the same steps as on a single GPU. Before, small batches
        of the mosaic were not repeated to match the largest one, so epochs
        were shorter and small batches had less weight.
    *   Training no longer hangs when no random seed is set, or when the cells
        cannot be divided evenly over the GPUs.
    *   GPUs no longer use the same latent noise and dropout masks for
        different cells when a seed is set.
    *   Logged losses describe the whole batch, not the share of one GPU.
    *   `scmidas.integrate()` no longer raises an error in the processes of the
        other GPUs after training.
    *   `strategy='ddp_notebook'`, which the tutorials suggest for notebooks, works
        again. `import scmidas` used the GPU to check whether torch supports it,
        and that made this strategy fail. The check now reads `nvidia-smi`, so
        importing also no longer takes memory on the first GPU.
*   **🐛 Fixes — all users**
    *   `load_config()` returns a copy. Before, changing the returned dict, or
        calling `scmidas.integrate()`, also changed the defaults of every model
        created later in the same process. For example, `integrate()` raised
        the default learning rate from 1e-4 to 3e-4.
    *   The warning about a too old NVIDIA driver, added in 0.3.1, was never
        shown on Linux. It now is, and names the driver version torch needs.
        For GPUs newer than the installed torch, the advice is now to update
        torch instead of installing the CUDA 12.6 build.
    *   Training steps no longer convert the whole batch to text for a debug
        message that is normally not shown.
*   **📌 Notes**
    *   `sampler_type` is ignored under DDP, where the DDP sampler is the only
        correct one.
    *   With `norm='bn'` (not the default), also pass `sync_batchnorm=True` to
        `train()` when using several GPUs.
    *   Several GPUs do not make training faster. Most of a step goes into
        starting many small computations, not into the computations themselves.
        On the TEA-DOG tutorial data (RNA+ADT+ATAC), a step took 119 ms on 1
        GPU and 133 ms on 4 GPUs with 256 cells, and 164 ms and 154 ms with
        2048 cells.
*   **✅ Tests**
    *   Added `tests/test_ddp.py`. Among others, it trains with 1 and with 3
        processes on RNA, ADT and chunked ATAC data and checks that weights and
        logged losses are equal.
    *   Checked on up to 4 NVIDIA A800 GPUs with torch 2.5.1 and 2.14.1, and on
        CPU with torch 2.16.
    *   Compared 1 and 4 GPUs on the tutorial datasets `teadog_mosaic_mtx`
        (RNA+ADT+ATAC, 31k cells) and `wnn_mosaic_8batch_mtx` (RNA+ADT, 53k
        cells): same loss curves, cell type separation and batch mixing.

### v0.3.1 (2026-12-26)

*   **📦 Packaging — relax the torch upper bound to `<3`**
    *   The previous `<2.11` cap made `pip install scmidas` replace a newer
        preinstalled torch. On Colab, which now ships torch 2.14, that meant
        a silent ~4 GB download that looked like a hang in the first cell of
        the quickstart. The preinstalled torch is now kept.
    *   Dropped `torchvision` and `torchaudio` from the dependencies. scmidas
        never imported them, and they could pull in a newer torch over the
        one already installed.
    *   ⚠️ A fresh install now resolves to the newest torch, whose default
        wheels need NVIDIA driver 580+ and a Turing or newer GPU, so it
        cannot use a V100, P100 or GTX 10xx. With such hardware or an older
        driver, install a matching torch first; see the installation page.
        Environments that already have a working torch are not affected.
        This release was not tested on a V100.
*   **🐛 Fixes**
    *   `import scmidas` now also warns when torch cannot use the GPU because
        the NVIDIA driver is too old. Training used to fall back to the CPU
        without any message. The advice for Pascal GPUs is now the CUDA 12.6
        build, because the default torch 2.8-2.10 wheels do not support them.
    *   Training no longer hangs where Python starts DataLoader workers with
        spawn or forkserver (Windows, macOS, and Linux from Python 3.14).
        There, `num_workers` now also defaults to 0 instead of 20, because
        starting workers took minutes. Linux with fork is unchanged.
    *   `num_workers=0` no longer requires setting `persistent_workers=False`.
*   **🧪 CI**
    *   Added Python 3.13 jobs for `torch 2.14` (Colab) and `torch 2.16`.

### v0.3.0 (2026-05-09)

Major refresh of the user-facing API around a single :class:`MuData`. The new entry points (`setup_mudata`, `MIDAS(mdata)`, `get_latent_representation`, `get_imputed_values`, `save` / `load`) compose directly with `mdata.obsm`, `sc.pp.neighbors(use_rep=...)`, and the rest of the standard single-cell stack. A new plotting namespace `scmidas.pl` and a data-prep tutorial round out the package for users coming straight from raw 10x output.

*   **🚀 New — `MIDAS` entry points centred on `MuData`**
    *   `MIDAS.setup_mudata(mdata, batch_key=...)` — register a MuData (writes config to `mdata.uns['_scmidas']`).
    *   `MIDAS(mdata, ...)` — construct directly from a registered MuData; instance state instead of class-level state (fixes a multi-instance interference bug).
    *   `model.get_latent_representation(kind='c'|'u'|'joint')` — returns the joint latent aligned to `mdata.obs_names`. Drop straight into `mdata.obsm['X_midas']`.
    *   `model.get_imputed_values(modality='rna')` — returns imputed counts aligned to `mdata.obs_names`.
    *   `model.save(dir)` / `MIDAS.load(dir, mdata)` — symmetric save/load (writes `model.pt` + `setup.json`).
    *   `MIDAS(mdata)` now defaults to `transform={'atac': 'binarize'}` whenever `'atac'` is among the modalities (override by passing your own `transform` dict).
*   **🚀 New — `scmidas.pl` plotting namespace**
    *   `scmidas.pl.umap(mdata, basis='X_midas', color=[...])` — one-line UMAP that works around the current scanpy + MuData plotting limitations via a thin AnnData wrapper.
    *   `scmidas.pl.modality_grid(model, mdata, label_key=...)` — collapses the per-modality vs per-batch grid (~22 lines in the previous demos) into one call. Modality columns are ordered ATAC, RNA, ADT, Joint when present.
*   **🚀 New — `scmidas.datasets.from_dir`**
    *   Loads the directory-format datasets (`mat/<m>.mtx`, `mask/<m>.csv`, `feat/feat_dims.toml`) into a `MuData`, including masks, labels, and ATAC chunk dims.
*   **📚 New tutorial — Preparing your data**
    *   `docs/source/tutorials/basics/preparing_your_data.ipynb` walks from a public 10x Genomics 5k PBMC CITE-seq sample through QC, HVG selection, MuData wrap, MIDAS integration, Leiden clustering, and a synthetic mosaic example.
*   **📚 Docs cleanup**
    *   `inputs.rst` + `outputs.rst` merged into `data_layout.rst` — a single page describing the MuData input/output contract. The directory format is moved to an "advanced" section.
    *   All three demos (`demo1`, `demo2`, `demo3`) rewritten to use the new API: `from_dir` → `setup_mudata` → `MIDAS(mdata)` → `get_latent_representation`. The 22-line per-modality grid block became `scmidas.pl.modality_grid(model, mdata)`. Each demo gained a 6.4 "After integration" section (Leiden + UMAP).
    *   README adds a "Bring your own data" section linking the new tutorial and the data-layout reference.
*   **🛠 Backwards compatibility**
    *   `MIDAS.configure_data_from_mdata` and `MIDAS.configure_data_from_dir` still work — they emit a `DeprecationWarning` and will be removed in 0.4.0.
    *   `save_checkpoint` / `load_checkpoint` still work; new code should use `save` / `load`.
*   **🐛 Fixes**
    *   `predict(joint_latent=False)` no longer raises `KeyError: 'z_c'`.
    *   Multiple `MIDAS()` instances in one process now have independent state (was previously class-level — a second instance would clobber the first).

---

## Version 0.2.x

### v0.2.0 (2026-05-03)
*   **🚀 New — `scmidas.integrate(mdata)` one-line entry point**
    *   A thin top-level wrapper around `MIDAS.configure_data_from_mdata`
        + `train()` with toy-tuned defaults (`batch_size=128`,
        `max_epochs=65`, `lr=3e-4`) so that the bundled quickstart
        dataset converges in roughly one minute on a single mid-range
        GPU. The full `MIDAS` class API is unchanged for users who
        need control.
    *   ⚠️ The defaults are tuned for the toy quickstart only. For
        real datasets, override `max_epochs` (1000-2000) and consider
        `batch_size=256`.
*   **🚀 New — bundled quickstart dataset**
    *   `scmidas.datasets.quickstart()` returns a 1600-cell PBMC RNA+ADT
        mosaic MuData (4 batches, full mosaic structure: one RNA-only,
        one ADT-only, two paired). 500 RNA HVGs + 224 ADT features,
        2.66 MB shipped inside the wheel.
    *   Source: hand-tuned subset of `wnn_mosaic_8batch_mtx`. Build
        script: `scripts/build_quickstart_demo.py`.
*   **📚 Documentation**
    *   New `examples/quickstart.ipynb` — pre-rendered notebook that
        users can open in Colab via the new badge in the README, no
        local install required.
    *   README quickstart rewritten: replaces the previous `...` API
        sketch with a runnable five-line snippet using
        `scmidas.datasets.quickstart()` + `scmidas.integrate()`,
        followed by the rendered UMAP image.
*   **⚙️ Packaging**
    *   `pyproject.toml` ships `data/*.h5mu` as package data so the
        quickstart dataset travels with the wheel.
    *   Module-level `logging.basicConfig(level=INFO)` removed from
        five files (`config`, `data`, `model`, `nn`, `utils`); each
        now does the canonical `logger = logging.getLogger(__name__)`
        instead. Demo notebooks call `logging.basicConfig` themselves
        so visible output is unchanged. Libraries should not call
        `basicConfig` — it overrides the user's own logging config.

## Version 0.1.x

### v0.1.19 (2026-05-03)
*   **📦 Packaging — narrow torch upper bound to `<2.11`**
    *   torch 2.11 dropped Volta (V100, CC 7.0) and Pascal (P100, GTX
        10xx, CC 6.x) from its default `cu128` / `cu129` wheels (to
        ship cuDNN 9.15.1, which is incompatible with those archs). On
        those GPUs `pip install scmidas==0.1.18` would silently install
        a torch that fails at the first CUDA op with
        `no kernel image is available for execution on the device`.
    *   The pin now reads `torch>=2.5,<2.11` (with matching
        `torchvision<0.26` / `torchaudio<2.11`). Users on
        Ampere/Hopper/Ada/Blackwell GPUs can manually upgrade past the
        cap; users on Volta/Pascal stay on a working default install.
    *   No source-code change — same scmidas as 0.1.18.
*   **✨ Enhancements**
    *   `import scmidas` now runs a one-time GPU self-check: if the
        local torch wheel has no kernels for the local GPU, scmidas
        emits a `UserWarning` with actionable guidance (downgrade torch
        or use the cu126 wheel) instead of the user later seeing a raw
        `no kernel image is available` error from somewhere deep in
        their training loop. The check no-ops on CPU-only environments
        and on working GPU setups.
*   **⚙️ CI**
    *   Test matrix gained a `torch 2.10` job (the new upper bound) and
        dropped the previous experimental `torch latest` job. Lower
        bound remains `torch 2.5.1` across Python 3.10 / 3.11 / 3.12.

### v0.1.18 (2026-05-02)
*   **🐛 Bug Fixes (DDP + mosaic data)**
    *   Default `sampler_type='auto'` now picks the DDP sampler when a
        process group is initialized. Previously `'auto'` silently fell
        back to `MultiBatchSampler` (a rank-agnostic sampler), so DDP
        runs computed each batch on every rank in parallel — correct
        but with no throughput gain over single-GPU. Users who already
        passed `sampler_type='ddp'` explicitly are unaffected.
    *   `MyDistributedSampler` now derives its shuffle order from a
        seeded `random.Random` instance (cross-rank-consistent for the
        dataset visit order, rank-specific for the within-dataset
        shuffle), and properly initialises the base
        `DistributedSampler`. Previously it used the global Python
        `random` module, so each DDP rank sampled a different sub-batch
        at the same step. With non-uniform per-sub-batch modality
        combinations (mosaic data), this produced different encoder
        graphs per rank and caused NCCL all-reduce to hang under
        `find_unused_parameters=False` (Lightning default), eventually
        triggering a watchdog timeout.
    *   **Heads-up — DDP reproducibility**: the DDP sampling order has
        changed as a side-effect of the fix. Existing seeded DDP runs
        will produce different numerics; checkpoints from prior
        versions still load and continue training, but the post-fix
        sampling sequence is not bit-equivalent to the pre-fix one.
        Single-GPU users (using `MultiBatchSampler`) are unaffected.
*   **🐛 Bug Fixes (API hardening)**
    *   `MIDAS.configure_optimizers` no longer raises `AttributeError`
        when entered through the simpler `configure_data` path
        (`load_optimizer_state` was only set by
        `configure_data_from_dir` / `configure_data_from_mdata` /
        `load_checkpoint`).
    *   `MIDAS.configure_data` default `batch_names` now use f-string
        formatting (`f'batch_{i}'`) instead of the literal string
        `'batch_%d'` repeated `len(datalist)` times.
    *   Bad ATAC configuration in `configure_data` now raises
        `ValueError` instead of calling `exit()` (which killed the
        Jupyter kernel without a traceback).
    *   `download_file` now accepts both `str` and `pathlib.Path` for
        `dest_path`. The signature was annotated `str` but the body
        called `.name`.
    *   `Encoder.forward` no longer mutates the caller's batch dict.
        The mask multiply is now out-of-place; the previous in-place
        `data[m] *= mask` corrupted upstream tensors for any modality
        without a `trsf_before_enc_*` transform. Mathematically
        equivalent (the mask is a 0/1 modality-presence indicator, and
        `calc_recon_loss` already multiplies the loss by the same
        mask), but makes the encoder safe to re-call on the same
        batch (e.g. `predict`'s `mod_latent` / `translate` paths).
    *   `VAE.forward` no longer wraps the PoE call in a bare
        `try/except` that swallowed real errors with a malformed
        `logging.debug` call.
*   **✅ Tests**
    *   Added `tests/test_invariants.py` pinning down the bugs above
        plus the DDP sampler determinism fix (cross-rank disjoint
        indices, `set_epoch` actually changes ordering).
*   **📚 Documentation**
    *   Each basics demo now exposes a single `# === GPU configuration ===`
        block (`GPUS` + `STRATEGY`) at the top so switching from
        single-GPU to multi-GPU only requires editing two values.
    *   Removed the redundant standalone `advanced/multi_gpu.rst`
        tutorial — its contents now live inline in the basics demos
        where the failure modes would actually be encountered.
    *   README: removed the duplicated MuData section (the `from_mdata`
        path is one link away in the docs), corrected the Quick
        Example comment about input format, and fixed the License
        badge link.
*   **⚙️ Packaging**
    *   Version is now single-sourced from `pyproject.toml`;
        `scmidas.__version__` and the Sphinx `release` both read it via
        `importlib.metadata.version("scmidas")` instead of duplicating
        the literal in three files.
    *   Relax the `torch` pin from `>=2.5,<2.6` to `>=2.5,<3` (and the
        matching `torchvision` / `torchaudio` companions). The previous
        `<2.6` cap was a workaround for a suspected Lightning-DDP
        incompatibility; torch 2.8 has now been verified end-to-end in
        the mosaic DDP path (1000-epoch run with UMAP and numerics
        consistent with the single-GPU baseline), so users on torch 2.6
        / 2.7 / 2.8 no longer have to manually override the pin.

### v0.1.17 (2026-03-17)
*   **🐛 Bug Fixes**
    *   Remove multi-threading for UMAP visualization during training.

### v0.1.16 (2026-03-05)
*   **✨ Enhancements**
    *   Asynchronous UMAP visualization during training
        *   UMAP plots can now be generated asynchronously to avoid blocking the training loop.
    *   Improved prediction API
        *   Flexible prediction outputs: choose between returning results in memory or saving directly to disk.
        *   Support streaming prediction to disk, enabling inference on large datasets with minimal memory usage.
        *   Added support for .npy format for faster saving and loading of prediction outputs.
    *   More flexible load_predicted function
        *   Allow loading specific batch names and variable groups (e.g. z_c, z_u, x_impt).
        *   Improves efficiency when working with large prediction outputs.
    *   Add model.train()
*   **🐛 Bug Fixes**
    *   Allow loading specific batch names and variable groups (e.g. z_c, z_u, x_impt).
    *   Delete init in the sampler class. Issue #28. 

### v0.1.15 (2025-11-28)
*   **✨ Enhancements**
    *   Update `MIDAS.predict()` functionality: 
        1. Added support for `AnnData` output format. 
        2. Optimized output handling to reduce GPU memory usage (offloaded outputs to CPU).
   *   Batch Handling: Added support for automatically fetching batch names.
*   **🐛 Bug Fixes**
    *   Removed redundant RNA and ADT layers.

### v0.1.13 (2025-08-28)
*   **📚 Documentation**
    *   Enhanced and clarified tutorials for a better user learning experience.

### v0.1.12 (2025-07-03)
*   **✨ Enhancements**
    *   Updated the source for fetching pre-trained models to ensure reliability.

### v0.1.10 (2025-07-02)
*   **✨ Enhancements**
    *   Adjusted default layer dimensions for the ATAC encoder/decoder (`dims_before_enc_atac=[128, 32]` and `dims_after_dec_atac=[32, 128]`) to improve model performance.

### v0.1.9 (2025-06-23)
*   **⚙️ Miscellaneous**
    *   Updated the minimum required Python version to `>=3.10`.

### v0.1.8 (2025-06-12)
*   **🚀 New Features**
    *   Added support for the `.mtx` (Matrix Market) input format for broader data compatibility.
    *   Introduced live UMAP visualization during training via TensorBoard. This can be enabled with `MIDAS.configure_data_from_dir(viz_umap_tb=True)`.
    *   Added a new utility function `data.download_models()` to easily fetch pre-trained models.
*   **✨ Enhancements**
    *   The `MIDAS.predict()` method now returns prediction results directly, improving efficiency and making it easier to chain operations.
    *   Updated the demonstration dataset with more relevant examples.
*   **🐛 Bug Fixes**
    *   Fixed a critical bug that prevented the optimizer from being re-initialized after loading a checkpoint with `MIDAS.load_checkpoint()`.
*   **📚 Documentation**
    *   Updated and expanded documentation and tutorials to reflect recent changes.

### v0.1.7 (2025-01-22)
*   **🐛 Bug Fixes**
    *   Resolved a bug reported in Issue #22.

### v0.1.6 (2025-01-20)
*   **🐛 Bug Fixes**
    *   Fixed a bug where the `dims_brefore_enc_atac` configuration was applied incorrectly. It is now conditionally used only when multiple ATAC input dimensions are provided.

### v0.1.5 (2025-01-17)
*   **🐛 Bug Fixes**
    *   Fixed an issue where Gaussian sampling was incorrectly performed during inference for modality-specific embeddings, leading to more deterministic outputs.

### v0.1.4 (2024-12-31)
*   **🐛 Bug Fixes**
    *   Corrected the data loading logic in `MIDAS.get_emb_umap()` by fixing the `load_predicted()` utility.

### v0.1.3 (2024-12-21)
*   **🚀 New Features**
    *   Integrated with **PyTorch Lightning** to enable streamlined multi-GPU training.
    *   Integrated with **TensorBoard** to facilitate real-time visualization of training and validation losses.
    *   Refactored the `MIDAS` architecture to support easier integration of new custom modalities.

---

## Version 0.0.x

### v0.0.18 (2024-07-29)
*   **🐛 Bug Fixes**
    *   In `utils.viz_mod_latent()`, rotated the visualization for better interpretation and fixed a bug that caused an error when processing a batch of inputs.

### v0.0.17 (2024-07-16)
*   **🚀 New Features**
    *   Added the `eval_mod()` function for modality evaluation.
    *   Added `skip_s` parameter to `init_model()` for more flexible model initialization.
*   **✨ Enhancements**
    *   Removed the deprecated `eval_scmib()` function.
*   **📚 Documentation**
    *   Added Tutorial 3, covering new evaluation methods.

### v0.0.16 (2024-07-11)
*   **🐛 Bug Fixes**
    *   Fixed an issue in `utils.load_predicted()` as reported in Issue #5.

### v0.0.15 (2024-07-11)
*   **🐛 Bug Fixes**
    *   Fixed an issue in the `reduce_data()` function.
    *   Corrected the sorting logic in `utils.ref_sort()` as reported in Issue #9.

### v0.0.14 (2024-07-04)
*   **✨ Enhancements**
    *   Improved compatibility and performance on **Windows** operating systems.
    *   Enhanced functionality for environments **without GPU support**.

### v0.0.13 (2024-07-04)
*   **🚀 New Features**
    *   Introduced `scmidas.datasets.GenDataFromPath()` for more flexible data input from custom paths.
    *   Added `viz_diff()` and `viz_mod_latent()` for advanced visualizations.
    *   Added new evaluation functions.
*   **✨ Enhancements**
    *   Renamed `pack()` to `reduce_data()` for better clarity.
*   **🐛 Bug Fixes**
    *   Addressed several minor bugs to improve stability.
*   **⚙️ Miscellaneous**
    *   Upgraded the minimum required Python version from `3.8` to `>=3.9` to accommodate `scib` dependencies.
*   **📚 Documentation**
    *   Updated all tutorials to align with the latest API changes.

### v0.0.8 (2024-06-20)
*   **🎉 Initial Release**
    *   First public version of the project.