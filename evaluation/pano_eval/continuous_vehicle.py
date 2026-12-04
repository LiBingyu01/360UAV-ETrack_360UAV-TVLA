"""Continuous wheel-physics route following, without pose snaps or velocity resets."""
from __future__ import annotations
import math


class ContinuousVehicle:
    def __init__(self, actor, reference, hz, carla, config=None):
        self.actor, self.reference, self.hz, self.carla = actor, reference, float(hz), carla
        self.config = dict(config or {})
        self.dt = 1.0 / float(hz)
        self.steer = 0.0
        self.effort = 0.0
        self.integral = 0.0
        self.index = 0
        self.started = False
        self.arc=[0.0]
        for a,b in zip(reference,reference[1:]):
            self.arc.append(self.arc[-1]+math.hypot(b['position']['x']-a['position']['x'],b['position']['y']-a['position']['y']))
        wheels = actor.get_physics_control().wheels
        self.wheelbase = max(2.0, min(4.0, float(actor.bounding_box.extent.x)*1.3))
        self.max_steer = math.radians(max(25.0, wheels[0].max_steer_angle)) if wheels else math.radians(40)

    def update(self, frame, substep, ticks):
        if frame == 0:
            self.actor.apply_control(self.carla.VehicleControl(brake=1.0))
            return
        if not self.started:
            # Initial velocity is part of the episode initial condition, applied
            # once after suspension settling. Never reset velocity during driving.
            v=self.reference[0].get('velocity',{})
            vx,vy=v.get('x',0),v.get('y',0)
            if 'max_speed_mps' in self.config:
                scale=min(1.0,self.config['max_speed_mps']/max(math.hypot(vx,vy),1e-9));vx*=scale;vy*=scale
            self.actor.set_target_velocity(self.carla.Vector3D(vx,vy,0))
            self.effort=0.15
            self.started=True
        pose = self.actor.get_transform()
        velocity = self.actor.get_velocity()
        speed = math.hypot(velocity.x, velocity.y)
        # Monotonic local search prevents jumping to a later crossing/loop.
        low, high = max(0,self.index-3),min(len(self.reference),self.index+60)
        self.index = min(range(low,high),key=lambda i: (self.reference[i]['position']['x']-pose.location.x)**2+(self.reference[i]['position']['y']-pose.location.y)**2)
        lookahead = max(self.config.get('lookahead_min_m',2.2), min(self.config.get('lookahead_max_m',5.0), self.config.get('lookahead_base_m',1.2) + speed * self.config.get('lookahead_time_s',0.65)))
        goal_index = self.index
        while goal_index < len(self.reference)-1:
            p = self.reference[goal_index]['position']
            if math.hypot(p['x']-pose.location.x,p['y']-pose.location.y)>=lookahead: break
            goal_index += 1
        goal = self.reference[goal_index]['position']
        dx,dy=goal['x']-pose.location.x,goal['y']-pose.location.y
        yaw=math.radians(pose.rotation.yaw)
        lateral=-math.sin(yaw)*dx+math.cos(yaw)*dy
        curvature=2*lateral/max(dx*dx+dy*dy,0.5)
        desired_steer=max(-0.85,min(0.85,math.atan(self.wheelbase*curvature)/self.max_steer))
        self.steer += max(-0.8*self.dt,min(0.8*self.dt,desired_steer-self.steer))
        spatial_speed = self.config.get('spatial_speed_tracking',False)
        row=self.reference[self.index if spatial_speed else min(frame,len(self.reference)-1)]
        v=row.get('velocity',{})
        nominal=math.hypot(v.get('x',0),v.get('y',0))
        # Recover small timing lag smoothly; never inject a transform correction.
        along=(row['position']['x']-pose.location.x)*math.cos(yaw)+(row['position']['y']-pose.location.y)*math.sin(yaw)
        desired=max(0.0,min(self.config.get('max_speed_mps',5.5),nominal if spatial_speed else min(nominal+0.6,nominal+0.25*along)))
        if spatial_speed and self.config.get('schedule_catchup_mps',0)>0:
            # Recover turn-induced timing lag along the route, without confusing
            # crossing points with future segments or snapping the actor pose.
            lag=max(0.0,self.arc[min(frame,len(self.arc)-1)]-self.arc[self.index])
            desired=min(self.config.get('max_speed_mps',5.5),desired+min(self.config['schedule_catchup_mps'],.15*lag))
        desired=min(desired,math.sqrt(self.config.get('lateral_acceleration_mps2',2.5)/max(abs(curvature),0.01)))
        end=self.reference[-1]['position']
        if self.index>=len(self.reference)-4:
            desired=min(desired,math.sqrt(2*1.5*math.hypot(end['x']-pose.location.x,end['y']-pose.location.y)))
        error=desired-speed
        self.integral=max(-1.0,min(1.0,self.integral+error*self.dt))
        gain=self.config.get('overspeed_gain',0.25) if error<0 else 0.25
        effort=max(-min(1.0,max(0.0,self.config.get('max_brake',0.6))),min(0.65,gain*error+0.10*self.integral))
        self.effort += max(-0.8*self.dt,min(0.8*self.dt,effort-self.effort))
        self.actor.apply_control(self.carla.VehicleControl(throttle=max(0,self.effort),brake=max(0,-self.effort),steer=self.steer,hand_brake=False))
