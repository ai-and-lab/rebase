""" Frozen DINOv2 feature extraction and the cross-image similarity map """

import cv2
import numpy as np
import torch
from torch.nn import functional as F

_EPS = 1e-6


class DinoFeatureExtractor:
    """Dense patch features from a frozen DINOv2 backbone"""

    def __init__(self, model_name='dinov2_vitl14', device='cuda'):
        self.device = device
        self.patch_size = 14

        print(f"Loading DINOv2 ({model_name})...")
        self.model = torch.hub.load(
            'facebookresearch/dinov2', model_name, pretrained=True
        )
        self.model.to(device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # ImageNet normalization
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _preprocess(self, image_rgb):
        """Resize so both dims are divisible by the patch size; normalize."""
        H, W = image_rgb.shape[:2]
        h_new = max(self.patch_size, (H // self.patch_size) * self.patch_size)
        w_new = max(self.patch_size, (W // self.patch_size) * self.patch_size)
        image_resized = cv2.resize(image_rgb, (w_new, h_new), interpolation=cv2.INTER_LINEAR)

        img = torch.from_numpy(image_resized).float().permute(2, 0, 1).unsqueeze(0)
        img = img.to(self.device) / 255.0
        img = (img - self.mean) / self.std
        return img, h_new, w_new

    @torch.no_grad()
    def extract_features(self, image_rgb):
        """Dense patch features for one RGB image.

        Args:
            image_rgb: (H, W, 3) uint8 RGB numpy array.

        Returns:
            (h, w, C) patch-feature tensor on `self.device`.
        """
        img, h_new, w_new = self._preprocess(image_rgb)
        out = self.model.forward_features(img)
        patch_tokens = out['x_norm_patchtokens']  # (1, h*w, C)

        h = h_new // self.patch_size
        w = w_new // self.patch_size
        return patch_tokens.squeeze(0).reshape(h, w, -1)


def patch_coverage(mask, h, w):
    """Per-patch foreground coverage: the fraction of each patch's spatial
    footprint that lies inside the mask.

    Args:
        mask: (H, W) binary numpy mask at image resolution.
        h, w: patch-grid dimensions.

    Returns:
        (h, w) float32 numpy array in [0, 1].
    """
    fg = (np.asarray(mask) > 0).astype(np.float32)
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_AREA)


def similarity_map(ref_feats, qry_feats, ref_mask, out_size):
    """Coverage-weighted mean cosine similarity between reference foreground
    prototypes and every query patch (Eq. 1), upsampled to `out_size`.

    Args:
        ref_feats: (h, w, C) reference patch features (background-eliminated).
        qry_feats: (h, w, C) query patch features (background-eliminated).
        ref_mask:  (H, W) binary numpy reference mask at image resolution.
        out_size:  (H_out, W_out) resolution of the returned map.

    Returns:
        (H_out, W_out) similarity tensor on the features' device.
    """
    h, w, C = ref_feats.shape
    device = ref_feats.device

    cov = torch.from_numpy(patch_coverage(ref_mask, h, w)).to(device).reshape(-1)
    keep = cov > 0
    if int(keep.sum()) == 0:  # degenerate mask: fall back to the best patch
        keep = torch.zeros_like(cov, dtype=torch.bool)
        keep[int(cov.argmax())] = True
    weights = cov[keep].clamp_min(_EPS).to(ref_feats.dtype)
    weights = weights / weights.sum().clamp_min(_EPS)

    ref_norm = ref_feats / ref_feats.norm(dim=-1, keepdim=True).clamp(min=_EPS)
    qry_norm = qry_feats / qry_feats.norm(dim=-1, keepdim=True).clamp(min=_EPS)

    prototypes = ref_norm.reshape(-1, C)[keep]              # (n_fg, C)
    sim = prototypes @ qry_norm.reshape(-1, C).T            # (n_fg, h*w)
    sim = (sim * weights[:, None]).sum(dim=0).reshape(h, w)

    sim = F.interpolate(sim[None, None], size=out_size,
                        mode='bilinear', align_corners=False)
    return sim[0, 0]
