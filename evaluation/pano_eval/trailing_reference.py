"""Revise camera paths into a trailing corridor; yaw and motion are independent."""
from __future__ import annotations
import math
import numpy as np


def directions(target):
    p=np.array([[r['position'][k] for k in 'xyz'] for r in target],dtype=float)
    delta=np.gradient(p[:,:2],axis=0)
    norm=np.linalg.norm(delta,axis=1)
    yaw=np.radians([r.get('yaw_deg',0) for r in target])
    u=np.column_stack((np.cos(yaw),np.sin(yaw)))
    moving=norm>0.02
    u[moving]=delta[moving]/norm[moving,None]
    for i in range(1,len(u)):
        if not moving[i]:u[i]=u[i-1]
    return p,u


def trailing_candidate(scenario, gap, lateral=0.0, height=3.5):
    target=scenario['reference_target_trajectory'];p,u=directions(target)
    n=len(p);hz=float(scenario['observation_hz'])
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]
    at=arc-gap
    q=np.column_stack([np.interp(at,arc,p[:,k]) for k in range(3)])
    before=at<0
    q[before,:2]=p[0,:2]+at[before,None]*u[0]
    q[:,:2]+=lateral*np.column_stack((-u[:,1],u[:,0]))
    q[:,2]+=height
    raw=q.copy()
    # Smooth turns while projecting onto the trailing half-plane after each
    # iteration. Unlike smoothing once afterwards, this cannot reintroduce
    # front-running. Infeasible dynamics/clearance are rejected by the audit.
    filtering=scenario.get('trailing_filter_config',{})
    for _ in range(int(filtering.get('iterations',240))):
        previous=q.copy()
        q[1:-1]+=0.22*(previous[:-2]+previous[2:]-2*previous[1:-1])
        q+=float(filtering.get('attraction',0.012))*(raw-q)
        longitudinal=np.sum((p[:,:2]-q[:,:2])*u,axis=1)
        sideways=np.abs((p[:,0]-q[:,0])*u[:,1]-(p[:,1]-q[:,1])*u[:,0])
        required=np.maximum(3.0,sideways*max(.75,float(filtering.get('planning_cone_ratio',.75))))
        q[:,:2]-=np.maximum(required-longitudinal,0)[:,None]*u
    # Hold one AGL profile; no random altitude oscillation or obstacle-top jumps.
    for _ in range(30):q[1:-1,2]=0.25*q[:-2,2]+0.5*q[1:-1,2]+0.25*q[2:,2]
    # Optional local repair: smooth the projection kinks using linear endpoint
    # extrapolation. This can violate the trailing cone; the unchanged motion
    # and clearance audits must reject such candidates after this operation.
    sigma=float(filtering.get('final_sigma_frames',0))
    if sigma>0:
        radius=int(math.ceil(4*sigma))
        x=np.arange(-radius,radius+1)
        kernel=np.exp(-.5*(x/sigma)**2);kernel/=kernel.sum()
        padded=np.vstack((q[0]+np.arange(-radius,0)[:,None]*(q[1]-q[0]),q,
                          q[-1]+np.arange(1,radius+1)[:,None]*(q[-1]-q[-2])))
        q=np.column_stack([np.convolve(padded[:,k],kernel,mode='valid') for k in range(3)])
    old=scenario['tracker_spawn'];t0=p[0]
    original_bearing=math.atan2(t0[1]-old['y'],t0[0]-old['x'])-math.radians(old.get('yaw',0))
    fixed_yaw=math.degrees(math.atan2(t0[1]-q[0,1],t0[0]-q[0,0])-original_bearing)
    velocity=np.vstack((np.zeros((1,3)),np.diff(q,axis=0)*hz))
    rows=[dict(frame=i,time_s=(i+1)/hz,position=dict(zip('xyz',map(float,q[i]))),velocity=dict(zip('xyz',map(float,velocity[i]))),yaw_deg=fixed_yaw) for i in range(n)]
    return rows


def motion_audit(target,tracker,hz):
    p,u=directions(target);q=np.array([[r['position'][k] for k in 'xyz'] for r in tracker])
    gap=np.sum((p[:,:2]-q[:,:2])*u,axis=1)
    sideways=np.abs((p[:,0]-q[:,0])*u[:,1]-(p[:,1]-q[:,1])*u[:,0])
    velocity=np.diff(q,axis=0)*hz
    accel=np.diff(velocity,axis=0)*hz
    return dict(min_trailing_gap_m=float(gap.min()),front_or_parallel_frames=int(np.sum((gap<2.0)|(gap<sideways*.70))),max_tracker_speed_mps=float(np.linalg.norm(velocity,axis=1).max()),max_tracker_acceleration_mps2=float(np.linalg.norm(accel,axis=1).max()),max_vertical_speed_mps=float(abs(velocity[:,2]).max()),yaw_range_deg=max(r['yaw_deg'] for r in tracker)-min(r['yaw_deg'] for r in tracker))


def clearance_audit(scenario,tracker,safety):
    static=[];dynamic=[]
    for i,row in enumerate(tracker):
        point=row['position']
        if not safety.point_is_clear(point,horizontal_radius=0.85,vertical_radius=0.55):static.append(i)
        elif i and not safety.segment_is_clear(tracker[i-1]['position'],point,horizontal_radius=0.85,vertical_radius=0.55):static.append(i)
        actors=[(scenario['target_kind'],scenario['reference_target_trajectory'][i]['position'])]
        for d in scenario.get('distractor_replays',[]):
            if d.get('trajectory'):actors.append((d.get('target_kind','vehicle'),d['trajectory'][min(i,len(d['trajectory'])-1)]['position']))
        for kind,pos in actors:
            if math.hypot(point['x']-pos['x'],point['y']-pos['y'])<(3.5 if kind=='vehicle' else 1.25) and abs(point['z']-pos['z'])<(2.8 if kind=='vehicle' else 1.7):dynamic.append(i);break
    return dict(static_collision_frames=len(static),dynamic_collision_frames=len(dynamic),first_static_frames=static[:10],first_dynamic_frames=dynamic[:10])


def detour_static(scenario,rows,safety,search_seconds=None):
    """Add localized, smooth lateral clearance; never climb above trees/buildings."""
    import copy
    import time
    deadline=float('inf') if search_seconds is None else time.monotonic()+search_seconds
    p,u=directions(scenario['reference_target_trajectory'])
    q=np.array([[r['position'][k] for k in 'xyz'] for r in rows])
    hz=float(scenario['observation_hz']);n=len(q)
    def hits(points,start=0,end=None):
        return [i for i in range(start,len(points) if end is None else end) if not safety.point_is_clear(dict(zip('xyz',points[i])),horizontal_radius=.90,vertical_radius=.60)]
    for _ in range(35):
        if time.monotonic()>=deadline:break
        blocked=hits(q)
        if not blocked:break
        center=blocked[0];normal=np.array([-u[center,1],u[center,0]])
        best=None;best_cost=float('inf')
        for radius in (15,25,40):
            if time.monotonic()>=deadline:break
            start=max(0,center-3*radius);end=min(n,center+3*radius+1)
            original_count=sum(start<=i<end for i in blocked)
            bump=np.exp(-.5*((np.arange(start,end)-center)/radius)**2)
            for amplitude in (.8,-.8,1.5,-1.5,2.5,-2.5,4,-4):
                if time.monotonic()>=deadline:break
                candidate=q.copy();candidate[start:end,:2]+=amplitude*bump[:,None]*normal
                gap=np.sum((p[:,:2]-candidate[:,:2])*u,axis=1)
                side=np.abs((p[:,0]-candidate[:,0])*u[:,1]-(p[:,1]-candidate[:,1])*u[:,0])
                if gap[start:end].min()<2.5 or np.any(gap[start:end]<side[start:end]*.75):continue
                velocity=np.diff(candidate,axis=0)*hz
                if np.linalg.norm(velocity,axis=1).max()>6.05:continue
                if np.linalg.norm(np.diff(velocity,axis=0)*hz,axis=1).max()>5:continue
                count=len(hits(candidate,start,end))
                if count>=original_count:continue
                cost=count*100+abs(amplitude)+radius*.002
                if cost<best_cost:best=candidate;best_cost=cost
            if best_cost<10:break
        if best is None:break
        q=best
    result=copy.deepcopy(rows)
    for i,row in enumerate(result):
        row['position']=dict(zip('xyz',map(float,q[i])))
        row['velocity']=dict(zip('xyz',map(float,(q[i]-q[max(0,i-1)])*hz)))
    return result
