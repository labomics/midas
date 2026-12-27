# Installation

scmidas requires **Python ≥3.10** and is tested on Python 3.10 / 3.11 / 3.12 / 3.13 against PyTorch 2.5–2.16 and Lightning 2.4–2.6. We recommend creating a fresh environment to avoid conflicts with existing setups.

## Step 1: Create a new environment

```bash
conda create -n scmidas python=3.12
conda activate scmidas
```

## Step 2: Install scmidas

```bash
pip install scmidas
```

This pulls in the full set of dependencies (PyTorch, Lightning, scanpy, mudata, …). If PyTorch ≥2.5 is already installed, it is kept as is.

### Older GPUs or NVIDIA drivers

Since version 2.11, the default PyTorch wheels need NVIDIA driver 580 or newer and a Turing or newer GPU. With an older GPU or driver, install a matching PyTorch **before** scmidas; scmidas then keeps it.

**Tesla V100 (Volta)**, the GPU earlier MIDAS releases were tested on:

```bash
pip install "torch<2.11"
pip install scmidas
```

**P100, GTX 10xx (Pascal), or a driver below 580**, using the CUDA 12.6 build (2.14 is its last version):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install scmidas
```

According to the PyTorch release notes, the CUDA 12.6 build also supports V100, but we have not tested scmidas with it there.

If PyTorch cannot use the GPU in your machine, `import scmidas` emits a `UserWarning` with instructions.

**You're all set.** Continue with the [Tutorials](./tutorials/tutorial_index.html) — the [Quickstart](https://github.com/labomics/midas/blob/main/examples/quickstart.ipynb) gets you from `pip install` to a UMAP in about a minute.
