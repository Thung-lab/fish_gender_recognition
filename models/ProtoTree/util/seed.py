import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Make runs more reproducible (not fully deterministic on GPU)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dataloader_worker_init_fn(seed: int):
    def _fn(worker_id: int) -> None:
        np.random.seed(seed + worker_id)

    return _fn
