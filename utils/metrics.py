import cv2
import numpy as np


class IoUAccumulator:
    def __init__(self):
        self.inter = {}
        self.union = {}
        self.bg_inter = 0
        self.bg_union = 0

    def update(self, class_id, pred, gt):
        """Accumulate one episode. `pred` and `gt` are boolean (H, W) masks;
        `pred` is nearest-resized to `gt`'s shape if they differ."""
        pred = np.asarray(pred).astype(bool)
        gt = np.asarray(gt).astype(bool)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred.astype(np.uint8),
                              (gt.shape[1], gt.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        cid = int(class_id)
        self.inter[cid] = self.inter.get(cid, 0) + int((pred & gt).sum())
        self.union[cid] = self.union.get(cid, 0) + int((pred | gt).sum())
        self.bg_inter += int((~pred & ~gt).sum())
        self.bg_union += int((~pred | ~gt).sum())

    def per_class_iou(self):
        return {c: self.inter[c] / self.union[c]
                for c in self.inter if self.union[c] > 0}

    def miou(self):
        ious = list(self.per_class_iou().values())
        return float(np.mean(ious)) * 100 if ious else 0.0

    def fb_iou(self):
        """Foreground-background IoU: the mean of the pooled foreground IoU
        and the pooled background IoU."""
        total_i = sum(self.inter.values())
        total_u = sum(self.union.values())
        fg = total_i / total_u if total_u > 0 else 0.0
        bg = self.bg_inter / self.bg_union if self.bg_union > 0 else 0.0
        return (fg + bg) / 2 * 100
