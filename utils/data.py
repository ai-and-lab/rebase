import cv2
import numpy as np


def _resize_img(arr, size):
    if arr.shape[0] != size or arr.shape[1] != size:
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_LINEAR)
    return arr.astype(np.uint8)


def _resize_mask(m, size):
    m = m.astype(np.uint8)
    if m.shape[0] != size or m.shape[1] != size:
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return (m > 0).astype(np.uint8)


def insid3_batch_to_episode(batch, img_size):
    """INSID3 loaders yield PIL images and torch masks (one-shot)."""
    def _img(pil):
        return _resize_img(np.array(pil.convert('RGB')), img_size)

    def _msk(t):
        m = t.detach().cpu().numpy() if hasattr(t, 'detach') else np.asarray(t)
        return _resize_mask(m, img_size)

    return {
        'ref_img': _img(batch['ref_imgs'][0]),
        'ref_mask': _msk(batch['ref_masks'][0]),
        'query_img': _img(batch['tgt_img']),
        'query_mask': _msk(batch['tgt_mask']),
        'class_id': int(batch['class_id'].item()),
    }


def matcher_batch_to_episode(batch, img_size):
    """Matcher's FSS-1000 dataloader yields CHW float tensors in [0, 1]."""
    def _img(x):  # (1, 3, H, W)
        arr = x[0].detach().cpu().permute(1, 2, 0).numpy()
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        return _resize_img(arr, img_size)

    def _msk(x):  # (1, H, W)
        m = (x[0].detach().cpu().numpy() > 0.5).astype(np.uint8)
        return _resize_mask(m, img_size)

    return {
        'ref_img': _img(batch['support_imgs'][:, 0]),
        'ref_mask': _msk(batch['support_masks'][:, 0]),
        'query_img': _img(batch['query_img']),
        'query_mask': _msk(batch['query_mask']),
        'class_id': int(batch['class_id'].item()),
    }
