""" Dense prior for SAM's auxiliary mask-input branch """

import cv2
import numpy as np
import torch
from torch.nn import functional as F


def dense_prior(sim_map, erode_kernel=3, erode_thresh=0.0, bg_logit=-2.0):
    """Convert a similarity map into SAM mask-input logits.

    Args:
        sim_map:      (H, W) similarity tensor at image resolution.
        erode_kernel: elliptical erosion kernel size (0 disables erosion).
        erode_thresh: z-score threshold defining the foreground support.
        bg_logit:     logit assigned outside the eroded foreground.

    Returns:
        (1, 256, 256) float numpy array of mask-input logits.
    """
    z = (sim_map - sim_map.mean()) / (torch.std(sim_map) + 1e-8)
    if erode_kernel and erode_kernel > 0:
        z_np = z.detach().cpu().numpy()
        fg = (z_np > erode_thresh).astype(np.uint8)
        if fg.sum() > 0:
            k = int(erode_kernel)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            eroded = cv2.erode(fg, kernel, iterations=1)
            if eroded.sum() == 0:  # erosion emptied the support: keep it uneroded
                eroded = fg
            z_np = np.where(eroded > 0, z_np, bg_logit)
            z = torch.from_numpy(z_np).to(sim_map.device)
    prior = F.interpolate(z[None, None], size=(256, 256),
                          mode='bilinear', align_corners=False).squeeze(0)
    return prior.cpu().numpy()
