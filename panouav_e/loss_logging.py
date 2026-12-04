"""Report the same weighted component means as one optimizer update's loss."""
import numpy as np


def accumulated_loss_fields(components, bbox_weight):
    if not components:
        raise ValueError('An optimizer update requires at least one microbatch')
    return dict(action_loss_weight=1.0,bbox_loss_weight=float(bbox_weight),
                action_loss=float(np.mean([c['action_loss'] for c in components])),
                bbox_loss=float(np.mean([c['bbox_loss'] for c in components])))
