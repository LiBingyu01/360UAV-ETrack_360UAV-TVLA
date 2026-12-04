# PanoUAV-E adaptation
"""PanoUAV-E adaptation: explicit metric definitions; thresholds come from scenarios.

TCR: fraction of planned observations with a visible designated target in range.
DVR: fraction of planned observations with designated target distance in range.
CR: any UAV collision in the episode. SR: complete episode without a sustained
tracking failure/collision. BF-SR: SR restricted to episodes with Beyond-FoV.
ASR (Task II): sustained geometric acquisition before the configured deadline.
These definitions must be frozen in the benchmark scenario protocol before a
formal comparison; no unprovided acquisition/distance threshold is invented.
"""
import numpy as np
from .metrics import strata


def evaluate_episode(rows,scenario):
    criteria=scenario['success_criteria'];expected=int(scenario['max_observation_frames'])
    tolerance=int(criteria['invalid_tolerance_frames']);lo,hi=criteria['valid_distance_m']
    if not 0<=lo<hi or tolerance<1 or expected<1:raise ValueError('Invalid metric thresholds')
    valid=[];in_range=[];streak=0;failed=False;collided=False;groups={};latencies=[]
    for row in rows:
        distance_ok=lo<=row['target_distance_m']<=hi
        collision=bool(row['collision']);collided|=collision
        good=bool(row['erp_visible']) and distance_ok and not collision
        in_range.append(distance_ok);valid.append(good)
        streak=0 if good else streak+1
        failed|=streak>=tolerance or collision
        for g in strata(row):groups.setdefault(g,[]).append(len(valid)-1)
        if row.get('inference_latency_s') is not None:latencies.append(row['inference_latency_s'])
    success=len(rows)>=expected and not failed
    result=dict(SR=float(success),TCR=sum(valid)/expected,DVR=sum(in_range)/expected,CR=float(collided),
        **{'BF-SR':float(success) if 'Beyond-FoV' in groups else None},frames=len(rows),expected_frames=expected)
    if scenario['task_family']=='II':
        deadline=int(round(criteria['acquisition_deadline_seconds']*10))
        hold=int(round(criteria['acquisition_hold_seconds']*10))
        if hold<1 or deadline<hold:raise ValueError('Invalid acquisition criteria')
        consecutive=0;acquired=False
        for good in valid[:deadline]:
            consecutive=consecutive+1 if good else 0
            acquired|=consecutive>=hold
        result['ASR']=float(acquired)
    result['strata']={g:dict(TCR=float(np.mean([valid[i] for i in idx])),
        DVR=float(np.mean([in_range[i] for i in idx])),observations=len(idx)) for g,idx in groups.items()}
    result['latency_mean_s']=float(np.mean(latencies)) if latencies else None
    result['policy_FPS']=1/result['latency_mean_s'] if latencies else None
    result['metric_definition']='panouav_e/closed_loop_metrics.py; scenario thresholds required'
    return result
