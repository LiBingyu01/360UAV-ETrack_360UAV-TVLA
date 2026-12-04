"""Static body/segment ray audit, independent of actor collision events.

This is sampled mesh clearance, not a proof against arbitrary triangle geometry.
It deliberately checks legs/torso/head-height bands and swept longitudinal rays.
"""
import math
AUDIT_VERSION='solid_traffic_trigger_classification_v3'

def sampled_centers(rows,spacing=.25):
    if not rows:return
    yield 0,dict(rows[0]['position'])
    remaining=spacing
    for i,(a,b) in enumerate(zip(rows,rows[1:]),1):
        a,b=a['position'],b['position']
        length=math.dist([a[k] for k in 'xyz'],[b[k] for k in 'xyz']);used=0.0
        while length-used>=remaining and length>0:
            used+=remaining
            yield i,{k:a[k]+(b[k]-a[k])*used/length for k in 'xyz'}
            remaining=spacing
        remaining-=length-used
    yield len(rows)-1,dict(rows[-1]['position'])

def body_hits(world,carla,p,radius=.38):
    hits=[]
    for z in (-.5,0,.5):
        for dx,dy in ((radius,0),(0,radius)):
            result=world.cast_ray(carla.Location(p['x']-dx,p['y']-dy,p['z']+z),carla.Location(p['x']+dx,p['y']+dy,p['z']+z))
            hits.extend(dict(label=str(h.label),position=dict(x=h.location.x,y=h.location.y,z=h.location.z)) for h in result)
    return hits

def audit(world,carla,rows,stop=None,*,fail_fast=False):
    from .solid_mesh_rays import solid_world
    if hasattr(world,'get_actors'):world=solid_world(world,carla)
    events=[];previous=None;count=0
    for frame,p in sampled_centers(rows):
        if stop and stop():raise RuntimeError('STOP present')
        hits=body_hits(world,carla,p)
        if previous:
            for z in (-.5,0,.5):
                result=world.cast_ray(carla.Location(previous['x'],previous['y'],previous['z']+z),carla.Location(p['x'],p['y'],p['z']+z))
                hits.extend(dict(label=str(h.label),position=dict(x=h.location.x,y=h.location.y,z=h.location.z)) for h in result)
        if hits:events.append(dict(frame=frame,center=p,hits=hits))
        previous=p;count+=1
        if hits and fail_fast:break
        if count%200==0:print('mesh_samples',count,'blocked',len(events),flush=True)
    return dict(audit_version=AUDIT_VERSION,passed=not events,samples=count,spacing_m=.25,body_radius_m=.38,height_offsets_m=[-.5,0,.5],blocked_samples=len(events),events=events,nonblocking_trigger_boundary_hits=getattr(world,'ignored_trigger_hits',0),method='static_body_and_swept_mesh_rays',manual_review_required=True)
