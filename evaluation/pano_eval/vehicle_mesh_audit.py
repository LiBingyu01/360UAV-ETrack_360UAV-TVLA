"""Conservative sampled body rays using the measured vehicle bounding box."""
import math
from .walker_mesh_audit import sampled_centers,AUDIT_VERSION

def audit(world,carla,rows,box,stop=None,*,fail_fast=False):
    from .solid_mesh_rays import solid_world
    if hasattr(world,'get_actors'):world=solid_world(world,carla)
    events=[];count=0;ex=box['extent'];center=box['center']
    for frame,p in sampled_centers(rows,spacing=.5):
        if stop and stop():raise RuntimeError('STOP present')
        yaw=math.radians(rows[frame]['yaw_deg']);u=(math.cos(yaw),math.sin(yaw));n=(-u[1],u[0]);hits=[]
        for height in (-.65,0,.65):
            z=p['z']+center['z']+height*ex['z']
            for side in (-.85,0,.85):
                start=[p[k]+u[j]*(center['x']-ex['x'])+n[j]*(center['y']+side*ex['y']) for j,k in enumerate('xy')]
                end=[p[k]+u[j]*(center['x']+ex['x'])+n[j]*(center['y']+side*ex['y']) for j,k in enumerate('xy')]
                for h in world.cast_ray(carla.Location(*start,z),carla.Location(*end,z)):
                    hits.append(dict(label=str(h.label),position=dict(x=h.location.x,y=h.location.y,z=h.location.z)))
        if hits:events.append(dict(frame=frame,center=p,hits=hits))
        count+=1
        if hits and fail_fast:break
        if count%200==0:print('vehicle_mesh_samples',count,'blocked',len(events),flush=True)
    return dict(audit_version=AUDIT_VERSION,passed=not events,samples=count,spacing_m=.5,events=events,blocked_samples=len(events),nonblocking_trigger_boundary_hits=getattr(world,'ignored_trigger_hits',0),method='measured_vehicle_body_mesh_rays',manual_review_required=True)
