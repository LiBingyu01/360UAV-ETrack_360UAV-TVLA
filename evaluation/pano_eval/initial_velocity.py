"""Physical initial condition for the frozen 75-zero/75-nonzero evaluation split.

This is consumed by the evaluator only. Future target data and the initialization
manifest are never added to the policy context. Model outputs remain absolute
velocities, and the first model decision immediately replaces the initial hold.
"""
import math

SCHEMA='mixed_zero_nonzero_initialization_v1'

def requested_initial_velocity(scenario):
    spec=scenario.get('tracker_initialization')
    if not isinstance(spec,dict) or spec.get('schema')!=SCHEMA:
        raise ValueError('This dataset requires its explicit mixed initialization contract')
    mode=spec.get('group')
    if mode not in ('zero','nonzero'):
        raise ValueError('Unknown initialization group')
    if spec.get('coordinate_frame')!='world_xyz_z_up' or spec.get('units')!='m/s':
        raise ValueError('Initialization must use world-coordinate metric velocity')
    v=spec.get('velocity_world_mps')
    if not isinstance(v,dict) or set(v)!=set('xyz'):
        raise ValueError('Explicit x,y,z initialization required')
    v={k:float(v[k]) for k in 'xyz'}
    if not all(math.isfinite(x) for x in v.values()):
        raise ValueError('Initial velocity must be finite')
    speed=math.sqrt(sum(x*x for x in v.values()))
    if speed>float(scenario.get('max_tracker_speed_mps',6.))+1e-9:
        raise ValueError('Initial velocity exceeds the existing command speed cap')
    if mode=='zero' and speed!=0:
        raise ValueError('Zero group must have exactly zero requested velocity')
    if mode=='nonzero':
        if speed<=1e-6:
            raise ValueError('Nonzero group contains a stationary initialization')
        target=spec.get('target_motion_initial_velocity_world_mps',{})
        if set(target)!=set('xyz') or any(v[k]!=float(target[k]) for k in 'xyz'):
            raise ValueError('UAV initial velocity must match the target motion initial vector')
    return v

def verify_first_observation(scenario,actual_world):
    desired=requested_initial_velocity(scenario)
    actual={k:float(actual_world[k]) for k in 'xyz'}
    if not all(math.isfinite(x) for x in actual.values()):
        raise RuntimeError('Nonfinite measured initial velocity')
    requested_speed=math.sqrt(sum(x*x for x in desired.values()))
    actual_speed=math.sqrt(sum(x*x for x in actual.values()))
    error=math.sqrt(sum((actual[k]-desired[k])**2 for k in 'xyz'))
    if scenario['tracker_initialization']['group']=='zero':
        if actual_speed>1e-4:
            raise RuntimeError('Zero-group UAV is not stationary at the first observation')
    else:
        # Existing CARLA drag reduces speed slightly in the normal 3-tick hold.
        # This bound also rejects a zero measurement for slowly moving B2 targets.
        tolerance=max(.005,.03*requested_speed)
        if actual_speed<=1e-6 or error>tolerance:
            raise RuntimeError(f'Measured physical initial velocity differs from request: {actual}, L2 error={error}')
    return dict(group=scenario['tracker_initialization']['group'],requested_world_velocity_mps=desired,
                actual_world_velocity_mps=actual,requested_speed_mps=requested_speed,
                actual_speed_mps=actual_speed,velocity_error_l2_mps=error,
                application='Existing three physics ticks before observation 0; no extra ticks or later override',
                all_model_decisions_controlled_by_policy=True,expert_warmup_frames=0)
