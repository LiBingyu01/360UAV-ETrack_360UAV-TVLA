# PanoUAV-E adaptation
"""PanoUAV-E adaptation: physical XYZ errors and evaluator-only strata."""
from collections import defaultdict
import numpy as np


def forward_geometry(azimuth_deg,elevation_deg):
    """Annotated target center in the native 90deg, 960x540 pinhole frustum.

    Geometric FoV membership is independent of occlusion. No image is generated.
    """
    az,el=np.deg2rad(azimuth_deg),np.deg2rad(elevation_deg)
    x=np.cos(el)*np.cos(az);y=np.cos(el)*np.sin(az);z=np.sin(el)
    return (x>0)&(np.abs(y)<=x)&(np.abs(z)<=x*(540/960))


def strata(meta):
    az=abs(float(meta['azimuth_deg']));el=float(meta['elevation_deg'])
    result=['Overall']
    # Geometric FoV membership is separate from target visibility/occlusion.
    if not bool(meta['beyond_fov']):result.append('Front')
    if bool(meta['beyond_fov']):result.append('Beyond-FoV')
    if 45 < az <= 135:result.append('Side')
    if az > 135:result.append('Rear')
    if bool(meta['seam']):result.append('Seam')
    if el < -45:result.append('Bottom')
    if el > 45:result.append('High elevation')
    seconds=float(meta['absence_seconds'])
    if seconds > 0:
        result.append('Absence/'+('0–1 s' if seconds<=1 else '1–3 s' if seconds<=3 else '3–5 s' if seconds<=5 else '>5 s'))
    return result


class ActionMetrics:
    def __init__(self, action_horizon=25):
        if not isinstance(action_horizon, int) or action_horizon < 1:
            raise ValueError('action_horizon must be a positive integer')
        self.action_horizon=action_horizon
        self.sums=defaultdict(lambda:np.zeros(3,dtype=np.float64))
        self.counts=defaultdict(int)

    def update(self,prediction,target,mask,groups=('Overall',)):
        prediction,target=np.asarray(prediction),np.asarray(target)
        mask=np.asarray(mask,dtype=bool)
        horizon=self.action_horizon
        if prediction.shape != (horizon,3) or target.shape!=(horizon,3) or mask.shape!=(horizon,):
            raise ValueError(f'Expected two [{horizon},3] arrays and [{horizon}] mask')
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError('NaN/Inf prediction or target')
        if not mask.any():raise ValueError('No valid actions')
        for group in set(groups):
            self.sums[group]+=np.abs(prediction-target)[mask].sum(0)
            self.counts[group]+=int(mask.sum())

    def result(self):
        result={}
        for group in sorted(self.counts):
            xyz=self.sums[group]/self.counts[group]
            result[group]=dict(MAE_X=float(xyz[0]),MAE_Y=float(xyz[1]),MAE_Z=float(xyz[2]),
                               MAE_XYZ=float(xyz.mean()),valid_action_steps=self.counts[group],units='m/s')
        return result
