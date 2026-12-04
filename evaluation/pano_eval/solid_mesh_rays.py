"""Separate known nonblocking traffic trigger surfaces from obstacle hits.

Do not discard NONE labels wholesale: untagged solid meshes use that label too.
Only a hit on a measured traffic trigger box boundary is classified as a trigger.
"""
import numpy as np

class SolidRayWorld:
    def __init__(self,world,carla):
        self.world=world;self.triggers=[];self.ignored_trigger_hits=0
        for actor in world.get_actors():
            if not actor.type_id.startswith('traffic.') or not hasattr(actor,'trigger_volume'):continue
            box=actor.trigger_volume
            local=carla.Transform(box.location,box.rotation)
            transform=np.array(actor.get_transform().get_matrix())@np.array(local.get_matrix())
            self.triggers.append((actor.id,actor.type_id,np.linalg.inv(transform),np.array([box.extent.x,box.extent.y,box.extent.z])))
    def __getattr__(self,key):return getattr(self.world,key)
    def trigger_at_boundary(self,hit,accounted=()):
        if str(hit.label)!='NONE':return None
        p=np.array([hit.location.x,hit.location.y,hit.location.z,1.])
        for actor_id,kind,inverse,extent in self.triggers:
            if actor_id in accounted:continue
            local=np.abs((inverse@p)[:3])
            if np.all(local<=extent+.002) and np.min(np.abs(local-extent))<=.002:return actor_id,kind
        return None
    def cast_ray(self,start,end):
        result=[];accounted=set()
        for hit in self.world.cast_ray(start,end):
            # Several traffic actors can have coincident trigger boundaries.
            # Match each known actor at most once instead of repeatedly matching
            # the first box and treating the remaining known boxes as solids.
            trigger=self.trigger_at_boundary(hit,accounted)
            if trigger is None and str(hit.label)=='NONE' and sum((getattr(hit.location,k)-getattr(start,k))**2 for k in 'xyz')<1e-8:
                # Unreal also reports an initial overlap at the ray origin.
                # Account for each known box only once; additional hits remain
                # obstacles, including untagged geometry inside that box.
                p=np.array([start.x,start.y,start.z,1.])
                for actor_id,kind,inverse,extent in self.triggers:
                    if actor_id not in accounted and np.all(np.abs((inverse@p)[:3])<=extent+.002):
                        trigger=(actor_id,kind);break
            if trigger and trigger[0] not in accounted:
                accounted.add(trigger[0]);self.ignored_trigger_hits+=1
            else:result.append(hit)
        return result

def solid_world(world,carla):
    return world if isinstance(world,SolidRayWorld) else SolidRayWorld(world,carla)
