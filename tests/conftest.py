import pytest
import torch


@pytest.fixture(autouse=True)
def _keep_number_of_threads():
    """
    Undo a side effect of UMAP: numba raises the number of OpenMP threads to the
    number of CPUs, which makes later CPU training 100 times slower on large machines.
    """
    n_threads = torch.get_num_threads()
    yield
    torch.set_num_threads(n_threads)
