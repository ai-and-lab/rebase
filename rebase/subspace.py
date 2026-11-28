""" Reference-background subspace elimination """

import torch
from .dino import patch_coverage


def background_basis(ref_feats, ref_mask, tau_b=0.8, rank_ratio=0.005):
    """Estimate the background basis B from the reference image

    Args:
        ref_feats:  (h, w, C) reference patch features.
        ref_mask:   (H, W) binary numpy foreground mask at image resolution.
        tau_b:      background-coverage threshold for patch inclusion.
        rank_ratio: adaptive rank ratio r.

    Returns:
        B of shape (C, s) with orthonormal columns, or None when fewer than
        two background patches exist (projection becomes a no-op).
    """
    h, w, C = ref_feats.shape
    bg_cov = 1.0 - patch_coverage(ref_mask, h, w)
    keep = bg_cov >= float(tau_b)
    n_bg = int(keep.sum())
    if n_bg < 2:
        return None
    s = max(1, min(n_bg - 1, int(round(n_bg * float(rank_ratio)))))

    keep_idx = torch.from_numpy(keep.reshape(-1)).to(ref_feats.device)
    bg_feats = ref_feats.reshape(-1, C)[keep_idx]
    _, _, Vt = torch.linalg.svd(bg_feats.float(), full_matrices=False)
    return Vt[:s].T.to(ref_feats.dtype)  # (C, s)


def eliminate(feats, basis):
    if basis is None:
        return feats
    h, w, C = feats.shape
    flat = feats.reshape(-1, C)
    coeff = flat @ basis  # (N, s)
    return (flat - coeff @ basis.T).reshape(h, w, C)
