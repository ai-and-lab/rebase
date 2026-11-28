""" Similarity-weighted farthest-point sampling """

import numpy as np
import torch


def select_points(sim_map, num_points=8, alpha=0.5):
    """Run SW-FPS on a similarity map at image resolution.

    Args:
        sim_map:    (H, W) similarity tensor or numpy array.
        num_points: number of prompts K.
        alpha:      dispersion-vs-similarity trade-off.

    Returns:
        points: (K, 2) int64 array of (x, y) pixel coordinates.
        labels: (K,) int64 array of ones (positive prompts).
    """
    H, W = sim_map.shape
    sim = sim_map.detach().cpu().numpy() if torch.is_tensor(sim_map) else sim_map.copy()

    positive = sim[sim > 0]
    threshold = positive.mean() + 0.5 * positive.std() if len(positive) > 0 else 0.0
    ys, xs = np.where(sim >= threshold)
    if len(ys) < num_points:
        flat = np.argsort(sim.ravel())[::-1][:num_points]
        ys, xs = flat // W, flat % W

    sims = sim[ys, xs].astype(np.float64)
    coords = np.stack([xs, ys], axis=1).astype(np.float64)

    sim_min, sim_max = sims.min(), sims.max()
    if sim_max > sim_min:
        norm_sims = (sims - sim_min) / (sim_max - sim_min)
    else:
        norm_sims = np.ones_like(sims)

    x_min, y_min = coords.min(axis=0)
    x_max, y_max = coords.max(axis=0)
    region_diag = np.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2)
    if region_diag < 1.0:
        region_diag = np.sqrt(H ** 2 + W ** 2)

    selected = [int(np.argmax(sims))]
    sel_coords = [coords[selected[0]]]
    min_dists = np.full(len(sims), np.inf)
    for _ in range(num_points - 1):
        d = np.sqrt(((coords - sel_coords[-1]) ** 2).sum(axis=1))
        min_dists = np.minimum(min_dists, d)
        norm_dists = np.clip(min_dists / region_diag, 0.0, 1.0)
        scores = alpha * norm_dists + (1 - alpha) * norm_sims
        for idx in selected:
            scores[idx] = -1
        best = int(np.argmax(scores))
        selected.append(best)
        sel_coords.append(coords[best])

    points = np.array(sel_coords, dtype=np.int64)
    return points, np.ones(num_points, dtype=np.int64)


def argmax_point(sim_map):
    """Single argmax prompt — the vanilla point-selection baseline (Table 2)."""
    sim = sim_map.detach().cpu().numpy() if torch.is_tensor(sim_map) else sim_map
    y, x = np.unravel_index(int(sim.argmax()), sim.shape)
    return np.array([[x, y]], dtype=np.int64), np.ones(1, dtype=np.int64)
