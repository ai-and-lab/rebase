import numpy as np

from .subspace import background_basis, eliminate
from .dino import similarity_map
from .sw_fps import select_points, argmax_point
from .prior import dense_prior


def segment_episode(predictor, dino, episode, args):
    """Segment the query image of one episode.

    Args:
        predictor: SamPredictor wrapping a frozen SAM.
        dino:      DinoFeatureExtractor wrapping a frozen DINOv2.
        episode:   dict with 'ref_img' (H, W, 3 uint8), 'ref_mask' (H, W binary),
                   and 'query_img' (H, W, 3 uint8).
        args:      namespace with tau_b, rank_ratio, num_points, alpha,
                   erode_kernel, bg_logit, point_mode, no_projection,
                   no_dense_prior.

    Returns:
        (H, W) boolean predicted query mask.
    """
    ref_img = episode['ref_img']
    ref_mask = episode['ref_mask']
    qry_img = episode['query_img']
    H, W = qry_img.shape[:2]

    ref_feats = dino.extract_features(ref_img)
    qry_feats = dino.extract_features(qry_img)

    # Reference-background subspace elimination (Sec. 3.3), applied
    # symmetrically to reference and query features.
    if not args.no_projection:
        basis = background_basis(ref_feats, ref_mask,
                                 tau_b=args.tau_b, rank_ratio=args.rank_ratio)
        ref_feats = eliminate(ref_feats, basis)
        qry_feats = eliminate(qry_feats, basis)

    sim = similarity_map(ref_feats, qry_feats, ref_mask, (H, W))

    if args.point_mode == 'argmax':
        points, labels = argmax_point(sim)
    else:
        points, labels = select_points(sim, num_points=args.num_points,
                                       alpha=args.alpha)

    prior = None
    if not args.no_dense_prior:
        prior = dense_prior(sim, erode_kernel=args.erode_kernel,
                            bg_logit=args.bg_logit)

    predictor.set_image(qry_img)
    masks, _, _ = predictor.predict(
        point_coords=points.astype(np.float32),
        point_labels=labels,
        mask_input=prior,
        multimask_output=False,
    )
    return masks[0].astype(bool)
