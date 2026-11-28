import random

import numpy as np
import torch

from .metrics import IoUAccumulator
from .data import insid3_batch_to_episode, matcher_batch_to_episode


def seed_insid3_protocol(seed):
    """Replicates INSID3's inference seeding (ISIC / Lung / PASCAL-Part /
    PACO-Part): set all three RNGs before model loading and dataset
    construction."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def seed_matcher_protocol(seed):
    """Replicates Matcher's `fix_randseed` (FSS-1000): seed numpy/torch/cuda
    and force deterministic cuDNN."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
