import math
from pathlib import Path
import random
import numpy as np
import pandas as pd
import os
from typing import Iterator, Optional, TypeVar, Any, Dict

from scipy.io import mmread
from scipy.sparse import csr_matrix, issparse
from anndata import AnnData
import zipfile
import requests
from tqdm import tqdm
import logging

import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import Dataset, Sampler

from .nn import transform_registry
from .utils import load_csv

logger = logging.getLogger(__name__)

_T_co = TypeVar('_T_co', covariant=True)


class BasicModDataset(Dataset):
    """
    Base class for modality data.
    """

    def __init__(self):
        super().__init__()

    def __len__(self) -> int:
        """
        Return the number of samples in the dataset.

        Returns:
            int:
                Number of samples.
        """
        raise NotImplementedError("Subclasses should implement this method to return the dataset size.")

    def __getitem__(self, idx: int) -> Any:
        """
        Retrieve the data item at the specified index (not implemented in base class).

        Parameters:
            idx : int
                The index of the data item.
        """
        raise NotImplementedError("Subclasses should implement this method to retrieve a data item.")

class adataDataset(BasicModDataset):
    """
    Dataset for vector-based data.

    :param adata: An adata object.
    :type adata: AnnData
    :param use_layer: Layer of data to use.
    """

    def __init__(self, adata: AnnData, use_layer='X'):
        super().__init__()
        if use_layer == 'X':
            self.data = adata.X
        else:
            self.data = adata.layers[use_layer]
        if issparse(self.data):
            self.data = self.data.toarray()
        self.data = np.array(self.data, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> np.ndarray:
        """
        Retrieve the vector data at the specified index.
        """
        return self.data[idx]


class VECDataset(BasicModDataset):
    """
    Dataset for vector-based data.

    Parameters:
        path : str
            Directory containing vector-based data files.
    """

    def __init__(self, path: str):
        super().__init__()
        self.root = path
        self.data_path = sorted(os.listdir(path))

    def __len__(self) -> int:
        """
        Return the number of files in the vector dataset.

        Returns:
            int:
                Number of vector files in the dataset.
        """
        return len(self.data_path)

    def __getitem__(self, idx: int) -> np.ndarray:
        """
        Retrieve the vector data at the specified index.

        Parameters:
            idx : int
                The index of the vector file.

        Returns:
            np.ndarray:
                The vector data as a NumPy array.
        """
        vector_data = np.array(
            load_csv(os.path.join(self.root, self.data_path[idx])), dtype=np.float32
        )[0]
        return vector_data


class MTXDataset(BasicModDataset):
    """
    Dataset for mtx-based data.

    Parameters:
        mtx_file : str
            Path to the mtx file.
    """
    def __init__(self, mtx_file: str):
        super().__init__()
        if mtx_file.endswith('.mtx'):
            self.data = csr_matrix(mmread(mtx_file))
        else:
            raise ValueError(f'Unsupported file format: {mtx_file}')
    def get_all(self) -> np.ndarray:
        """
        Return all data in the dataset as a NumPy array.

        Returns:
            np.ndarray:
                All data in the dataset as a NumPy array.
        """
        return self.data.toarray().astype(np.float32)
    def __len__(self) -> int:
        """
        Return the number of rows in the matrix dataset.

        Returns:
            int:
                Number of rows in the dataset.
        """
        return self.data.shape[0]
    def __getitem__(self, idx: int) -> np.ndarray:
        """
        Retrieve the matrix row at the specified index.

        Parameters:
            idx : int
                The index of the matrix row.

        Returns:
            np.ndarray:
                The matrix row as a NumPy array.
        """
        return self.data.getrow(idx).toarray()[0].astype(np.float32)
    

class CSVDataset(BasicModDataset):
    """
    Dataset for csv-based data.

    Parameters:
        csv_file : str
            Path to the CSV or compressed CSV file (csv.gz).
    """

    def __init__(self, csv_file: str):
        super().__init__()
        if csv_file.endswith('.csv'):
            # Load CSV into a NumPy array
            self.data_frame = np.array(load_csv(csv_file))[1:, 1:].astype(np.float32)
        elif csv_file.endswith('.csv.gz'):
            # Load compressed CSV using pandas
            self.data_frame = pd.read_csv(csv_file, index_col=0).values.astype(np.float32)
        else:
            raise ValueError(f'Unsupported file format: {csv_file}')

    def __len__(self) -> int:
        """
        Return the number of rows in the matrix dataset.

        Returns:
            int:
                Number of rows in the dataset.
        """
        return len(self.data_frame)

    def __getitem__(self, idx: int) -> np.ndarray:
        """
        Retrieve the matrix row at the specified index.

        Parameters:
            idx : int
                The index of the matrix row.

        Returns:
            np.ndarray:
                The matrix row as a NumPy array.
        """
        return self.data_frame[idx]


modDataset_map = {'vec': VECDataset, 'csv': CSVDataset, 'mtx': MTXDataset, 'anndata': adataDataset}


class MultiModalDataset(Dataset):
    """
    A dataset class for handling multi-modal data with optional masking and transformations.

    Parameters:
        mod_dict : Dict[str, str]
            A dictionary mapping modality names to their respective file paths.
        mod_id_dict : Dict[str, int]
            A dictionary mapping modality names to their unique identifiers.
        file_type : Dict[str, str]
            A dictionary mapping modality names to their file types (e.g., 'vec', 'csv', 'mtx').
        masks : Optional[Dict[str, str]]
            A dictionary mapping modality names to their mask file paths or mask values, default is None.
        transform : Optional[Dict[str, str]]
            A dictionary specifying transformations to apply to each modality, default is None.
    """

    def __init__(
        self,
        mod_dict: Dict[str, str],
        mod_id_dict: Dict[str, int],
        file_type: Dict[str, str],
        masks: Optional[Dict[str, str]] = None,
        transform: Optional[Dict[str, str]] = None,
    ):
        # Do not keep ``mod_dict``: it may hold AnnData views, which cannot be
        # sent to DataLoader workers started with spawn / forkserver (Windows,
        # macOS, and Linux from Python 3.14). The workers crash and training hangs.
        self.mod_id_dict = mod_id_dict
        self.data = {
            modality: modDataset_map[file_type[modality]](path)
            for modality, path in mod_dict.items()
        }

        if masks:
            self.mask = {}
            for modality in masks:
                if isinstance(masks[modality], str):
                    self.mask[modality] = np.array(load_csv(masks[modality])[1][1:]).astype(np.float32)
                else:
                    self.mask[modality] = masks[modality]
        else:
            self.mask = None
        
        self.transform = transform or {}
        self.size = len(next(iter(self.data.values())))  # Determine dataset size from the first modality

    def __len__(self) -> int:
        """
        Returns the size of the dataset.

        Returns:
            int:
                The number of samples in the dataset.
        """
        return self.size

    def __getitem__(self, idx: int) -> Dict[str, Dict[str, Any]]:
        """
        Retrieves the data at the specified index across all modalities.

        Parameters:
            idx : int
                The index of the sample to retrieve.

        Returns:
            Dict[str, Dict[str, Any]]:
                A dictionary containing the following keys:
                    - 'x': Modality data at the given index, with optional transformations applied.
                    - 's': Modality IDs.
                    - 'e': Masking information, if available.
        """
        items = {'x': {}, 's': {}, 'e': {}}

        # Retrieve data for each modality
        for modality, dataset in self.data.items():
            # Get raw data
            items['x'][modality] = dataset[idx]

            # Apply transformation if specified
            if modality in self.transform:
                transform_fn = transform_registry.get(self.transform[modality])
                items['x'][modality] = transform_fn(items['x'][modality])

            # Store modality ID
            items['s'][modality] = np.array([self.mod_id_dict[modality]], dtype=np.int64)

        # Add joint ID
        items['s']['joint'] = np.array([self.mod_id_dict['joint']], dtype=np.int64)

        # Add masking information if available
        if self.mask:
            for modality, mask_data in self.mask.items():
                items['e'][modality] = mask_data

        return items


class MultiBatchSampler(Sampler):
    """
    Custom sampler for multi-batch sampling across multiple datasets.

    Parameters:
        data_source : Dataset
            Dataset.
        shuffle : bool
            Whether to shuffle the samples within each dataset, default is True.
        batch_size : int
            Number of samples per batch, default is 1.
        n_max : int
            Maximum number of samples to draw from each dataset, default is 10000.
    """

    def __init__(
        self,
        data_source: Dataset,
        shuffle: bool = True,
        batch_size: int = 1,
        n_max: int = 10000,
    ):
        if not hasattr(data_source, 'datasets') or not hasattr(data_source, 'cumulative_sizes'):
            raise ValueError('Data source must be a ConcatDataset or equivalent.')

        self.data = data_source
        self.shuffle = shuffle
        self.batch_size = batch_size
        self.n_dataset = len(self.data.datasets)
        self.n_max = min(max(len(d) for d in self.data.datasets), n_max)
        self.Sampler = (
            torch.utils.data.RandomSampler if shuffle else torch.utils.data.SequentialSampler
        )

    def __len__(self) -> int:
        """
        Calculate the total number of samples across all sub-datasets.

        Returns:
            int:
                The total number of samples.
        """
        return math.ceil(self.n_max / self.batch_size) * self.batch_size * self.n_dataset

    def __iter__(self) -> Iterator[int]:
        """
        Iterate over the dataset indices in a multi-batch sampling manner.

        Returns:
            Iterator[int]:
                An iterator over sampled indices.
        """
        # Number of iterations per dataset
        n_iter = math.ceil(self.n_max / self.batch_size)

        # Create individual samplers and iterators for each dataset
        sampler_indv = [
            self.Sampler(self.data.datasets[idx]) for idx in range(self.n_dataset)
        ]
        sampler_iter_indv = [iter(s) for s in sampler_indv]

        # Cumulative sizes for offset indexing
        push_index_val = [0] + self.data.cumulative_sizes[:-1]
        idx_dataset = list(range(self.n_dataset))

        indices = []
        for _ in range(n_iter):
            # Shuffle dataset order if required
            if self.shuffle:
                random.shuffle(idx_dataset)

            for i in idx_dataset:
                s = sampler_iter_indv[i]
                indices_indv = []
                for _ in range(self.batch_size):
                    try:
                        indices_indv.append(next(s) + push_index_val[i])
                    except StopIteration:
                        # Restart sampler iterator if exhausted
                        sampler_iter_indv[i] = iter(sampler_indv[i])
                        s = sampler_iter_indv[i]
                        indices_indv.append(next(s) + push_index_val[i])
                indices.extend(indices_indv)

        return iter(indices)


class MyDistributedSampler(DistributedSampler):
    """
    A custom distributed sampler for datasets split across multiple replicas.

    Parameters:
        dataset : Dataset
            The dataset to sample from.
        num_replicas : Optional[int]
            Number of replicas in the distributed setup, default is determined by `torch.distributed`.
        rank : Optional[int]
            The rank of the current process, default is determined by `torch.distributed`.
        shuffle : bool
            Whether to shuffle the data, default is True.
        seed : int
            Random seed for shuffling, default is 0.
        batch_size : int
            Number of samples per batch, default is 256.
        n_max : int
            Maximum number of samples per dataset, default is 10000.
    """

    def __init__(
        self,
        dataset: Dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        batch_size: int = 256,
        n_max: int = 10000,
    ) -> None:
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError('Requires distributed package to be available')
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError('Requires distributed package to be available')
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                f'Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]'
            )

        # Initialize the base DistributedSampler so that:
        #   - self.epoch is set to 0
        #   - Lightning's automatic sampler.set_epoch(epoch) (inherited
        #     from DistributedSampler) takes effect each epoch.
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
        )

        self.n_dataset = len(self.dataset.datasets)
        self.n_sample = [len(d) // num_replicas for d in self.dataset.datasets]
        self.batch_size = batch_size
        self.n_max = n_max

        # Cumulative dataset sizes for indexing
        self.push_index_val = [0] + self.dataset.cumulative_sizes
        self.all_indices = []
        self.all_length = []

        # Generate indices for each dataset
        for idx in range(self.n_dataset):
            indices = list(
                range(
                    self.rank + self.push_index_val[idx],
                    self.push_index_val[idx + 1],
                    self.num_replicas,
                )
            )
            self.all_indices.append(indices)
            self.all_length.append(len(indices))

    def __iter__(self) -> Iterator[_T_co]:
        """
        Iterate over the distributed dataset, ensuring balanced sampling across replicas.

        Two RNG streams are used to keep DDP correct under mosaic data:
            - g_shared (same seed on every rank) drives the dataset-visit
              order, so all ranks process the same sub-batch at the same
              training step. With non-uniform per-sub-batch modality
              combinations, this is what keeps the encoder graph identical
              across ranks and avoids NCCL all-reduce hangs under
              ``find_unused_parameters=False``.
            - g_local (rank-specific seed) shuffles each rank's own
              indices within a dataset; these are disjoint across ranks
              by construction, so divergence here is fine.

        Returns:
            Iterator:
                Iterator over indices for the current replica.
        """
        epoch = getattr(self, 'epoch', 0)
        g_shared = random.Random(self.seed + epoch)
        g_local = random.Random(self.seed + epoch * self.num_replicas + self.rank)

        sampler_indv = []
        sampler_iter_indv = []
        n_sample_by_dataset = []

        # Prepare samplers for each dataset.
        # Copy self.all_indices[idx] before shuffling so successive epochs
        # do not operate on a previously-shuffled list.
        for idx in range(self.n_dataset):
            indices = list(self.all_indices[idx])
            if self.shuffle:
                g_local.shuffle(indices)
            indices = indices[: self.n_max]
            sampler_indv.append(indices)
            sampler_iter_indv.append(iter(indices))
            n_sample_by_dataset.append(len(indices))

        n_iter = math.ceil(max(n_sample_by_dataset) / self.batch_size) * self.n_dataset

        idx_dataset = list(range(self.n_dataset))
        indices = []

        # Main sampling loop
        for _ in range(n_iter):
            g_shared.shuffle(idx_dataset)  # cross-rank consistent dataset order
            for i in idx_dataset:
                s = sampler_iter_indv[i]
                order_indv = []
                for _ in range(self.batch_size):
                    try:
                        order_indv.append(next(s))
                    except StopIteration:
                        sampler_iter_indv[i] = iter(sampler_indv[i])
                        s = sampler_iter_indv[i]
                        order_indv.append(next(s))
                indices.extend(order_indv)

        return iter(indices)

    def __len__(self) -> int:
        """
        Calculate the number of samples in the sampler.

        Returns:
            int:
                Number of samples across all datasets.
        """
        return sum(self.all_length)
        # max_samples = min(max(self.all_length), self.n_max)
        # return math.ceil(max_samples / self.batch_size) * self.n_dataset * self.batch_size

def download_file(url: str, dest_path):
    """Helper function to download a file from a URL with progress display.

    Parameters:
        url : str
            URL for data.
        dest_path : str or pathlib.Path
            Path to save. Strings are accepted for convenience and converted
            internally to ``pathlib.Path``; the previous signature only
            documented ``str`` but called ``dest_path.name``.
    """
    dest_path = Path(dest_path)
    try:
        # Send HTTP GET request
        response = requests.get(url, stream=True)
        response.raise_for_status()  # Raise an exception for HTTP errors

        # Get the total size of the file from headers
        total_size = int(response.headers.get('Content-Length', 0))

        # Open the destination file in write-binary mode
        with open(dest_path, 'wb') as file:
            # Use tqdm to display download progress
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=f'Downloading {dest_path.name}') as pbar:
                for chunk in response.iter_content(chunk_size=1024):
                    if chunk:
                        file.write(chunk)
                        pbar.update(len(chunk))  # Update progress bar with the downloaded chunk size
        logger.info(f'Downloaded: {url} to {dest_path}')

    except requests.exceptions.RequestException as e:
        logger.error(f'Error downloading {url}: {e}')
        raise

def unzip_file(zip_path: str, extract_to: str):
    """Helper function to unzip a file.

    Parameters:
        zip_path : str
            Path of zip file.
        extract_to : str
            Path to save.
    """
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        logger.info(f'Unzipped: {zip_path} to {extract_to}')
    except zipfile.BadZipFile as e:
        logger.error(f'Error unzipping {zip_path}: {e}')
        raise

def download_models(name: str, des: str = './'):
    """
    Downloads the specified model.

    Parameters:
        name : str
            Name of the model to download (e.g., 'wnn_mosaic_8batch_mtx').
        des : str
            Destination path to save the model (default is the current directory).
    """
    # Set up the destination path
    des_path = Path(des) / 'saved_models'
    des_path.mkdir(parents=True, exist_ok=True)  # Ensure the directory exists
    urls_dict = {
        'wnn_full_8batch_mtx' : [('https://pub-cfde59ed245349228f47377c9ae32dd3.r2.dev/wnn_full_8batch_mtx.pt', des_path / 'wnn_full_8batch_mtx.pt')],
        'wnn_mosaic_8batch_mtx' : [('https://pub-cfde59ed245349228f47377c9ae32dd3.r2.dev/wnn_mosaic_8batch_mtx.pt', des_path / 'wnn_mosaic_8batch_mtx.pt')],
        'teadog_mosaic_mtx' : [('https://pub-cfde59ed245349228f47377c9ae32dd3.r2.dev/teadog_mosaic_mtx.pt', des_path / 'teadog_mosaic_mtx.pt')],
        
    }

    if name in urls_dict:
        try:
            # Download and extract the TEADOG mosaic dataset
            urls = urls_dict[name]
            for url, file_path in urls:
                logger.info(f'Downloading from {url}.')
                download_file(url, file_path)
                if file_path.suffix == '.zip':
                    unzip_file(file_path, des_path)
                    os.remove(file_path)
        except Exception as e:
            logger.error(f'An error occurred while downloading the dataset: {e}')
            raise

    else:
        logger.error(f'Dataset "{name}" is not recognized.')
        raise ValueError(f'Dataset "{name}" not supported.')

def download_data(name: str, des: str = './'):
    """
    Downloads the specified dataset and extracts it.

    Parameters:
        name : str
            Name of the dataset to download (e.g., 'teadog_mosaic_4k').
        des : str
            Destination path to save the dataset (default is the current directory).
    """
    # Set up the destination path
    des_path = Path(des) / 'dataset'
    des_path.mkdir(parents=True, exist_ok=True)  # Ensure the directory exists
    urls_dict = {
        'teadog_mosaic_4k' : [('https://drive.usercontent.google.com/download?id=1MQtg5CHV3KDsmbRowiNnggKImYazBpOi&export=download&authuser=0&confirm=t&uuid=840e8dbf-6a9b-407f-89fe-cc5c82debc8a&at=APvzH3omA-S-4W1YkjAlCvyM6EuX:1733823042031', des_path / 'teadog_mosaic_4k.zip')],
        'wnn_mosaic_3batch' : [('https://drive.usercontent.google.com/download?id=11a62mlJ4tbqPMM7y6iF9XfMxeWMFqc-7&export=download&authuser=0&confirm=t&uuid=f6efdc19-ba0b-448a-bfa1-ab65a9784bee&at=APvzH3rBWhgaiST18uqbTjSu6uo4:1734661218069', des_path / 'wnn_mosaic_3batch.zip')],
        'wnn_full_3batch' : [('https://drive.usercontent.google.com/download?id=1W3ZkU8TWzlPcCuqlGvptfH_PnHjvWI4u&export=download&authuser=0&confirm=t&uuid=015fddd9-a789-4bc7-8fda-3f4ef202811a&at=APvzH3rhfWzjXrlKJedDEBGzhsXm:1734661020282', des_path / 'wnn_full_3batch.zip')],
        'wnn_full_8batch' : [('https://drive.usercontent.google.com/download?id=1kzlSd6iAM2UHifvlzu0OYbpq_MLPomrx&export=download&authuser=0&confirm=t&uuid=79c4ce32-18ca-4ba3-bbbd-e1c955ab1064&at=APvzH3q3nmmKLDSI1SNtF1CGNbnn:1734661120552', des_path / 'wnn_full_8batch.zip')],
        'wnn_full_8batch_mtx' : [('https://pub-cfde59ed245349228f47377c9ae32dd3.r2.dev/wnn_full_8batch_mtx.zip', des_path / 'wnn_full_8batch_mtx.zip')],
        'wnn_mosaic_8batch_mtx' : [('https://pub-cfde59ed245349228f47377c9ae32dd3.r2.dev/wnn_mosaic_8batch_mtx.zip', des_path / 'wnn_mosaic_8batch_mtx.zip')],
        'teadog_mosaic_mtx' : [('https://pub-cfde59ed245349228f47377c9ae32dd3.r2.dev/teadog_mosaic_mtx.zip', des_path / 'teadog_mosaic_mtx.zip')],
    }

    if name in urls_dict:
        try:
            # Download and extract the TEADOG mosaic dataset
            urls = urls_dict[name]
            for url, file_path in urls:
                logger.info(f'Downloading from {url}.')
                download_file(url, file_path)
                if file_path.suffix == '.zip':
                    unzip_file(file_path, des_path)
                    os.remove(file_path)
        except Exception as e:
            logger.error(f'An error occurred while downloading the dataset: {e}')
            raise

    else:
        logger.error(f'Dataset "{name}" is not recognized.')
        raise ValueError(f'Dataset "{name}" not supported.')

def download_script(name: str, des: str = './'):
    """
    Downloads the specified script.

    Parameters:
        name : str
            Name of the script to download (e.g., 'wnn_bimodal.R').
        des : str
            Destination path to save the script (default is the current directory).
    """
    
    des_path = Path(des)
    des_path.mkdir(parents=True, exist_ok=True)
    url_dict = {
        'wnn_bimodal.R': 'https://raw.githubusercontent.com/labomics/midas/main/docs/source/tutorials/basics/wnn_bimodal.R',
        'wnn_trimodal.R': 'https://raw.githubusercontent.com/labomics/midas/main/docs/source/tutorials/basics/wnn_trimodal.R',
    }
    
    if name in url_dict:
        url = url_dict[name]
        file_path = des_path / name
        if not file_path.exists():
            print(f"'{file_path}' not found. Downloading...")
            try:
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                file_path.write_text(response.text, encoding='utf-8')
                print(f"Successfully downloaded '{file_path}'.")
            except requests.exceptions.RequestException as e:
                print(f"Error downloading the file: {e}")
                raise
        else:
            print(f"'{file_path}' already exists. Skipping download.")           
    else:
        logger.error(f'Script "{name}" is not recognized.')
        raise ValueError(f'Script "{name}" not supported.')