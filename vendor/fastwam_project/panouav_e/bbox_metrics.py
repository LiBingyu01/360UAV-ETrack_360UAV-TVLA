"""Visible-target ERP box metrics, with periodic horizontal coordinates."""
import numpy as np


def _geometry(box):
    box = np.asarray(box, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError('Expected four finite ERP bbox coordinates')
    # The regression loss wraps x errors; decode x in the same periodic domain.
    # Keep vertical corner order: inverted predictions must not become correct.
    x1, x2 = box[[0, 2]] % 1.
    y1, y2 = np.clip(box[[1, 3]], 0., 1.)
    width = (x2-x1) % 1.
    if box[2]-box[0] == 1.:
        width = 1.
    end = x1+width
    segments = [(x1, min(end, 1.))]
    if end > 1.:
        segments.append((0., end-1.))
    height = max(y2-y1, 0.)
    center = np.array([(x1+width/2) % 1., (y1+y2)/2])
    return segments, y1, y2, width*height, center


def erp_box_metrics(prediction, target, *, width=1920, height=960):
    """IoU is planar ERP area; center distance wraps horizontally, in source pixels."""
    ps, py1, py2, pa, pc = _geometry(prediction)
    ts, ty1, ty2, ta, tc = _geometry(target)
    overlap_x = sum(max(0., min(p2,t2)-max(p1,t1)) for p1,p2 in ps for t1,t2 in ts)
    overlap_y = max(0., min(py2,ty2)-max(py1,ty1))
    intersection = overlap_x*overlap_y
    union = pa+ta-intersection
    iou = intersection/union if union > 0. else 0.
    dx = ((pc[0]-tc[0]+.5) % 1.-.5)*width
    dy = (pc[1]-tc[1])*height
    return dict(iou=float(np.clip(iou,0.,1.)),
                center_error_px=float(np.hypot(dx,dy)),invalid_box=pa <= 0.)


class BBoxMetrics:
    def __init__(self):
        self.visible = self.invisible = self.success = self.invalid = 0
        self.iou_sum = self.center_sum = 0.

    def update(self, prediction, target, visible):
        if not isinstance(visible, (bool, np.bool_)):
            raise ValueError('BBox visibility must be boolean')
        if not visible:
            self.invisible += 1
            return
        values = erp_box_metrics(prediction,target)
        self.visible += 1
        self.iou_sum += values['iou']
        self.center_sum += values['center_error_px']
        self.success += int(values['iou'] >= .5-1e-12)
        self.invalid += int(values['invalid_box'])

    def result(self):
        n = self.visible
        return dict(bbox_visible_samples=n,bbox_invisible_samples=self.invisible,
                    bbox_mIoU=self.iou_sum/n if n else None,
                    bbox_success_50=self.success/n if n else None,
                    bbox_center_error_px=self.center_sum/n if n else None,
                    bbox_invalid_box_rate=self.invalid/n if n else None,
                    bbox_coordinate_system='ERP 1920x960; horizontal wrap',
                    bbox_evaluation='visible targets only; single reference-conditioned box')
