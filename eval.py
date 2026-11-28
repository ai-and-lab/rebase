""" REBASE evaluation entry point.

    python eval.py --benchmark isic
    python eval.py --benchmark lung
    python eval.py --benchmark fss
    python eval.py --benchmark pascal_part --fold 0
    python eval.py --benchmark paco_part   --fold 0
"""

import argparse
import json
import os
import warnings

import torch
from tqdm import tqdm

warnings.filterwarnings('ignore')

from segment_anything import sam_model_registry, SamPredictor
from rebase import DinoFeatureExtractor, segment_episode
from utils import (IoUAccumulator, insid3_batch_to_episode,
                   matcher_batch_to_episode, seed_insid3_protocol,
                   seed_matcher_protocol)


def parse_args():
    p = argparse.ArgumentParser(description='REBASE evaluation')
    p.add_argument('--benchmark', required=True,
                   choices=['isic', 'lung', 'fss', 'pascal_part', 'paco_part'])
    p.add_argument('--data-root', default='data',
                   help='root containing ISIC/, LungSegmentation/, FSS-1000/, '
                        'Pascal-Part/, PACO-Part/')
    p.add_argument('--fold', type=int, default=0,
                   help='fold for pascal_part / paco_part (0-3)')
    p.add_argument('--num-episodes', type=int, default=600,
                   help='episodes for isic / lung (INSID3 protocol)')
    p.add_argument('--max-episodes', type=int, default=None,
                   help='cap the episode count (debugging)')

    # Backbones (frozen)
    p.add_argument('--dino-model', default='dinov2_vitl14')
    p.add_argument('--img-size', type=int, default=518,
                   help='square evaluation resolution')
    p.add_argument('--sam-type', default='vit_h')
    p.add_argument('--sam-ckpt', default='weights/sam_vit_h_4b8939.pth')

    # Method hyperparameters (paper defaults)
    p.add_argument('--tau-b', type=float, default=0.8,
                   help='background-coverage threshold tau_b')
    p.add_argument('--rank-ratio', type=float, default=0.005,
                   help='adaptive rank ratio r in s = round(r * n_bg)')
    p.add_argument('--num-points', type=int, default=8, help='SW-FPS prompts K')
    p.add_argument('--alpha', type=float, default=0.5,
                   help='SW-FPS dispersion weight')
    p.add_argument('--erode-kernel', type=int, default=3,
                   help='dense-prior erosion kernel (0 disables)')
    p.add_argument('--bg-logit', type=float, default=-2.0,
                   help='dense-prior background logit')

    # Ablations
    p.add_argument('--point-mode', default='swfps', choices=['swfps', 'argmax'])
    p.add_argument('--no-projection', action='store_true',
                   help='disable background-subspace elimination')
    p.add_argument('--no-dense-prior', action='store_true',
                   help='disable the dense similarity prior')

    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output-dir', default='output')
    p.add_argument('--exp-name', default='',
                   help='optional suffix for the output subdirectory')
    return p.parse_args()


def build_episodes(args):
    """Return (episode iterator, episode count, batch-to-episode converter).

    The iterator yields None for episodes the loader fails to construct; the
    main loop counts and skips them, matching the original harness behavior.
    """
    if args.benchmark == 'fss':
        from datasets import build_fss_dataloader
        loader = build_fss_dataloader(args.data_root, args.img_size)
        return iter(loader), len(loader), matcher_batch_to_episode

    if args.benchmark in ('isic', 'lung'):
        from datasets import DatasetISIC, DatasetLung
        cls = DatasetISIC if args.benchmark == 'isic' else DatasetLung
        dataset = cls(datapath=args.data_root, shot=1, num=args.num_episodes)
    elif args.benchmark == 'pascal_part':
        from datasets import DatasetPASCALPart
        dataset = DatasetPASCALPart(datapath=args.data_root, fold=args.fold,
                                    shot=1, split='val')
    else:  # paco_part
        from datasets import DatasetPACOPart
        dataset = DatasetPACOPart(datapath=args.data_root, fold=args.fold,
                                  shot=1)

    def _iter():
        for idx in range(len(dataset)):
            try:
                yield dataset[idx]
            except Exception:
                yield None
    return _iter(), len(dataset), insid3_batch_to_episode


def main():
    args = parse_args()

    # Seed before any model loading or dataset construction, replicating the
    # respective protocol's harness exactly.
    if args.benchmark == 'fss':
        seed_matcher_protocol(args.seed)
    else:
        seed_insid3_protocol(args.seed)

    print(f"Config: {vars(args)}")

    print(f"Loading SAM ({args.sam_type})...")
    sam = sam_model_registry[args.sam_type](checkpoint=args.sam_ckpt).cuda()
    sam.eval()
    for p in sam.parameters():
        p.requires_grad = False
    predictor = SamPredictor(sam)

    dino = DinoFeatureExtractor(model_name=args.dino_model)

    episodes, total, to_episode = build_episodes(args)
    if args.max_episodes is not None:
        total = min(total, args.max_episodes)

    acc = IoUAccumulator()
    n_done, n_skipped, n_oom = 0, 0, 0
    pbar = tqdm(total=total, desc=args.benchmark)
    for idx, batch in enumerate(episodes):
        if idx >= total:
            break
        pbar.update(1)
        if batch is None:
            n_skipped += 1
            continue
        episode = to_episode(batch, args.img_size)
        try:
            pred = segment_episode(predictor, dino, episode, args)
        except torch.cuda.OutOfMemoryError:
            n_oom += 1
            torch.cuda.empty_cache()
            continue
        acc.update(episode['class_id'], pred, episode['query_mask'])
        n_done += 1
    pbar.close()
    if n_skipped:
        print(f"WARNING: {n_skipped} episodes failed to load (skipped)")
    if n_oom:
        print(f"WARNING: {n_oom} episodes skipped (OOM)")

    miou, fb_iou = acc.miou(), acc.fb_iou()
    print(f"\nmIoU = {miou:.1f}  (FB-IoU = {fb_iou:.1f})")

    sub = args.benchmark
    if args.benchmark in ('pascal_part', 'paco_part'):
        sub += f"_fold{args.fold}"
    if args.exp_name:
        sub += f"_{args.exp_name}"
    out_dir = os.path.join(args.output_dir, sub)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump({
            'args': vars(args),
            'mIoU': miou,
            'FB_IoU': fb_iou,
            'per_class_iou': {str(k): v for k, v in acc.per_class_iou().items()},
            'n_episodes': n_done,
        }, f, indent=2)
    print(f"Saved to {out_dir}/metrics.json")


if __name__ == '__main__':
    main()
