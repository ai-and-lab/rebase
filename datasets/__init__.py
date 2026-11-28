"""Evaluation dataset loaders.
  - ISIC 2018, Chest X-Ray (lung), PASCAL-Part, PACO-Part: INSID3
    (https://github.com/visinf/insid3).
  - FSS-1000: Matcher / HSNet protocol (https://github.com/aim-uofa/Matcher).
"""

from torch.utils.data import DataLoader
from torchvision import transforms

from .isic import DatasetISIC
from .lung import DatasetLung
from .pascal_part import DatasetPASCALPart
from .paco_part import DatasetPACOPart
from .fss import DatasetFSS


def build_fss_dataloader(datapath, img_size, shot=1):
    """Matcher's FSS-1000 test dataloader"""
    transform = transforms.Compose([
        transforms.Resize(size=(img_size, img_size)),
        transforms.ToTensor(),
    ])
    dataset = DatasetFSS(datapath, fold=0, transform=transform, split='test',
                         shot=shot, use_original_imgsize=False)
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
