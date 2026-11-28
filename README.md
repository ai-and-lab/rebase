<div align="center">

# REBASE: Reference-Background Subspace Elimination for Training-Free In-Context Segmentation

[![arXiv](https://img.shields.io/badge/arXiv-2607.09082-b31b1b.svg)](https://arxiv.org/abs/2607.09082v2)
[![HuggingFace](https://img.shields.io/badge/🤗%20Hugging%20Face-333.svg)](https://huggingface.co/papers/2607.09082)

[Mantha Sai Gopal](https://manthasaigopal.github.io/), Jaison Saji Chacko, Harsh Nandwana, Sandesh Hegde, Debarshi Banerjee, Uma Mahesh

*CamCom Technologies Private Limited*

**🎉 Accepted for Oral Presentation at ACCV 2026.**

</div>

<p align="center">
  <img src="figures/teaser_pascal_lung.svg" width="80%">
</p>

Training-free in-context segmentation. A single reference image and its binary mask are sufficient to segment the same category in any query image—no gradient updates or per-target adaptation required.

## Method

<p align="center">
  <img src="figures/method.png" width="80%">
</p>

## Results

| Method | ISIC | X-Ray | FSS-1000 | PASCAL-Part | PACO-Part |
|:---|:---:|:---:|:---:|:---:|:---:|
| PerSAM  | 23.9 | 31.7 | 71.2 | 32.5 | 22.5 |
| Matcher | 38.6 | 70.8 | 87.0 | 42.9 | 34.7 |
| GF-SAM  | 48.7 | 51.0 | <ins>88.0</ins> | 44.5 | 36.3 |
| INSID3 | <ins>54.4</ins> | 78.8 | 83.7 | **50.5** | <ins>38.7</ins> |
| **REBASE** | **63.8** | **86.3** | **88.2** | <ins>46.6</ins> | **39.3** |

1-shot mIoU (%, ↑). All training-free methods except INSID3 use DINOv2-L.

<p align="center">
  <img src="figures/coco_grid_top5.png" width="80%">
</p>

## Repository structure

```
├── rebase/
│   ├── subspace.py         # background basis (SVD) + orthogonal projection
│   ├── dino.py             # frozen DINOv2 features + similarity map
│   ├── sw_fps.py           # similarity-weighted farthest-point sampling
│   ├── prior.py            # dense similarity prior
│   └── pipeline.py         # one-episode segmentation (single SAM pass)
├── datasets/               # loaders, verbatim from INSID3, FSS-1000 from Matcher
├── segment_anything/       # vendored SAM (Kirillov et al., ICCV 2023)
├── utils/                  # pooled per-class mIoU / FB-IoU, protocol seeding
└── eval.py                 # evaluation entry point
```

## Setup

```bash
pip install -r requirements.txt
wget -P weights https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

DINOv2 ViT-L/14 weights are downloaded automatically through `torch.hub` on
first use.

### Data

All benchmarks live under `data/` (configurable with `--data-root`). Our
dataset loaders are taken verbatim from previous works INSID3 and Matcher:

- **ISIC 2018, Chest X-Ray, PASCAL-Part, PACO-Part** — follow
  [INSID3's data setup](https://github.com/visinf/INSID3/blob/main/docs/data.md)
  (the `ISIC/`, `LungSegmentation/`, `Pascal-Part/`, and `PACO-Part/` sections)
  and place the resulting folders under `data/`.
- **FSS-1000** — follow
  [Matcher's data preparation](https://github.com/aim-uofa/Matcher#preparing-few-shot-segmentation-datasets),
  giving `data/FSS-1000/{data,splits}`.

## Evaluation

```bash
python eval.py --benchmark isic   # ISIC 2018
python eval.py --benchmark lung   # Chest X-Ray
python eval.py --benchmark fss    # FSS-1000 

# PASCAL-Part / PACO-Part: run the 4 folds and report their mean
for f in 0 1 2 3; do python eval.py --benchmark pascal_part --fold $f; done
for f in 0 1 2 3; do python eval.py --benchmark paco_part   --fold $f; done
```

Each run writes `output/<benchmark>/metrics.json` with mIoU, FB-IoU, and
per-class IoU.

## Citation

```bibtex
@article{gopal2026rebase,
  title   = {REBASE: Reference-Background Subspace Elimination for Training-Free In-Context Segmentation},
  author  = {Mantha Sai Gopal and Jaison Saji Chacko and Harsh Nandwana and Sandesh Hegde and Debarshi Banerjee and Uma Mahesh},
  journal = {arXiv preprint arXiv:2607.09082},
  year    = {2026}
}
```

## Acknowledgements

This project builds upon [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything) and [DINOv2](https://github.com/facebookresearch/dinov2). We also thank the authors of [PerSAM](https://github.com/ZrrSkywalker/Personalize-SAM), [Matcher](https://github.com/aim-uofa/Matcher), [GF-SAM](https://github.com/ANDYZAQ/GF-SAM), and [INSID3](https://github.com/visinf/INSID3) for their open-source implementations and benchmarks.
