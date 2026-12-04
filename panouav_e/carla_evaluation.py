# PanoUAV-E adaptation
"""PanoUAV-E adaptation: synchronous native ERP/forward RGB and 3-tick control.

Privileged target state stays inside this evaluator. The policy sees a whitelist.
The archived helper supplies only target drivers and CARLA actor utilities.
"""
from pathlib import Path
import importlib,sys,math,queue,time,json
import numpy as np
from PIL import Image
from .coordinate_transform import world_to_body,body_to_world
from .dataset import letterbox,policy_observation
from .metrics import strata,forward_geometry
from .closed_loop_metrics import evaluate_episode
from .runtime import ROOT
from .history import history_config, observation_history_metadata
from .action_protocol import HISTORY_LENGTH_MODELS
from .history_length import ObservationHistoryBuffer


def validate_scenario(scenario,split,split_audit):
    for key in ['scenario_id','map','map_asset','task_id','task_family','instruction','tracker_spawn',
                'target_spawn','target_blueprint','target_kind','target_route','weather_parameters',
                'max_observation_frames','success_criteria','max_tracker_speed_mps']:
        if key not in scenario:raise ValueError(f'Missing scenario field: {key}')
    scene=scenario['map'].removesuffix('_Opt')
    if split=='test' and scene in set(split_audit['splits']['train']['scenes']+split_audit['splits']['val']['scenes']):
        raise ValueError(f'Test scene {scene} overlaps Train/Val')
    if split=='val' and scene not in split_audit['splits']['val']['scenes']:raise ValueError('Val scene mismatch')
    if scenario['task_family'] not in ('I','II'):raise ValueError('Specify task_family I or II explicitly')
    c=scenario['success_criteria']
    required=['valid_distance_m','invalid_tolerance_frames']
    if scenario['task_family']=='II':required+=['acquisition_deadline_seconds','acquisition_hold_seconds']
    if any(k not in c for k in required):raise ValueError(f'Success criteria must define {required}')
    if scenario.get('simulation_hz',30)!=30 or scenario.get('observation_hz',10)!=10:raise ValueError('Require 30/10 Hz')
    if scenario.get('yaw_rate_deg_s',0)!=0:raise ValueError('Require fixed yaw')
    if scenario.get('initial_target') and scenario['initial_target'].get('frame',0)!=0:
        raise ValueError('Only first-frame target initialization is a legal policy input')
    if not np.isfinite(scenario['max_tracker_speed_mps']) or scenario['max_tracker_speed_mps']<=0:
        raise ValueError('An explicit positive physical speed cap is required')


def first_action(prediction, *, action_horizon=25):
    p=np.asarray(prediction)
    if p.shape!=(1,action_horizon,3) or not np.isfinite(p).all():
        raise ValueError(f'Policy must return finite [1,{action_horizon},3] m/s')
    return p[0,0].copy()


def run_episode(scenario,predict,cfg,*,observation,output,host,port,timeout=30.):
    import carla
    helper=ROOT/cfg['evaluation']['backend_helpers']
    if not helper.exists():raise FileNotFoundError(f'Native target-driver helper missing: {helper}')
    sys.path.insert(0,str(helper));native=importlib.import_module('pano_eval.carla_runner')
    sys.path.insert(0,str(ROOT/'carla_pano_etrack_dataset'))
    collector=importlib.import_module('collect_carla_etrack')
    output=Path(output)
    if output.exists():raise FileExistsError(f'Refuse to overwrite rollout: {output}')
    output.mkdir(parents=True)
    client=carla.Client(host,port);client.set_timeout(timeout)
    world=client.load_world(scenario['map_asset']);original=world.get_settings()
    settings=world.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=1/30
    world.apply_settings(settings)
    weather=carla.WeatherParameters()
    for k,v in scenario['weather_parameters'].items():setattr(weather,k,float(v))
    world.set_weather(weather)
    actors=[];driver=None;rows=[];history=[];collision_state={'count':0};reference_image=None
    yaw=math.radians(scenario['tracker_spawn'].get('yaw',0.));obs_cfg=cfg['observation']
    history_buffer=(ObservationHistoryBuffer(obs_cfg['history_length'])
                    if cfg['model']['name'] in HISTORY_LENGTH_MODELS else None)
    queues={name:queue.Queue() for name in ('erp','perspective')}
    try:
        library=world.get_blueprint_library();uav_bp=library.find('vehicle.pano_uav')
        if uav_bp.has_attribute('control_protocol'):uav_bp.set_attribute('control_protocol','Pano-3T')
        tracker=world.spawn_actor(uav_bp,native.make_transform(carla,scenario['tracker_spawn']));actors.append(tracker)
        target_bp=library.find(scenario['target_blueprint']);native.configure_target_blueprint(target_bp,scenario)
        target=world.spawn_actor(target_bp,native.make_transform(carla,scenario['target_spawn']));actors.append(target)
        for name,kind,size in [('erp','sensor.camera.panorama',(1920,960)),('perspective','sensor.camera.rgb',(960,540))]:
            bp=library.find(kind);bp.set_attribute('image_size_x',str(size[0]));bp.set_attribute('image_size_y',str(size[1]))
            # Both sensors produce at controller ticks; consume only common 10 Hz boundaries.
            bp.set_attribute('sensor_tick','0.0')
            if name=='erp':
                if bp.has_attribute('equirectangular'):bp.set_attribute('equirectangular','true')
                if bp.has_attribute('perspective'):bp.set_attribute('perspective','false')
                bp.set_attribute('longitude_offset','-90.0')
            else:bp.set_attribute('fov','90.0')
            camera=world.spawn_actor(bp,carla.Transform(),attach_to=tracker);actors.append(camera)
            camera.listen(queues[name].put)
        collision=world.spawn_actor(library.find('sensor.other.collision'),carla.Transform(),attach_to=tracker)
        actors.append(collision);collision.listen(lambda e:collision_state.__setitem__('count',collision_state['count']+1))
        driver=native.create_target_driver(client,world,target,dict(scenario,simulation_hz=30,observation_hz=10))
        frame=world.tick();absence=0.;action=np.zeros(3)
        for step in range(int(scenario['max_observation_frames'])):
            images={}
            for name,q in queues.items():
                while True:
                    image=q.get(timeout=timeout)
                    if image.frame>=frame:break
                if image.frame!=frame:raise RuntimeError('Camera/world barrier mismatch')
                raw=np.frombuffer(image.raw_data,np.uint8).reshape(image.height,image.width,4)
                images[name]=Image.fromarray(raw[:,:,:3][:,:,::-1].copy())
            if history_buffer is not None:
                history_buffer.append(world.get_snapshot().timestamp.elapsed_seconds,
                                      letterbox(images[observation],obs_cfg['resolution']))
                history_packet=history_buffer.snapshot()
            else:
                history.append(letterbox(images[observation],obs_cfg['resolution']))
                idx,history_valid,history_offsets=observation_history_metadata(
                    step,np.arange(step+1,dtype=np.float64)*.1,**history_config(obs_cfg))
                history_packet=dict(images=np.stack([history[i] for i in idx]),
                                    history_valid_mask=history_valid,history_time_offsets=history_offsets)
            velocity=tracker.get_velocity()
            own=world_to_body([velocity.x,velocity.y,velocity.z],yaw).astype(np.float32)
            sample=dict(**history_packet,state=own,language=scenario['instruction'],
                        initial_target=scenario.get('initial_target'))
            if cfg.get('visual_reference',{}).get('enabled'):
                if reference_image is None:
                    from .visual_reference import reference_image_224
                    box=scenario.get('initial_target')
                    if observation!='erp' or not box or int(box.get('frame',0))!=0:
                        raise ValueError('Visual reference requires a supplied frame-0 ERP target bbox')
                    reference_image=reference_image_224(images['erp'],box,
                        context_scale=cfg['visual_reference']['context_scale'])
                sample['reference_image']=reference_image
            before=world.get_snapshot().frame;start=time.perf_counter()
            prediction=predict([policy_observation(sample)]);latency=time.perf_counter()-start
            if world.get_snapshot().frame!=before:raise RuntimeError('Simulator advanced during inference; another synchronous tick owner exists')
            action=first_action(prediction,action_horizon=cfg['action']['horizon']);speed=float(np.linalg.norm(action));cap=float(scenario['max_tracker_speed_mps'])
            clipped=speed>cap
            if clipped:action*=cap/speed
            # Evaluator-only geometry. It is never passed to predict().
            u=tracker.get_location();t=target.get_location()
            relative=world_to_body([t.x-u.x,t.y-u.y,t.z-u.z],yaw)
            projected=collector.project_target_bbox_to_erp(tracker,target,1920,960)
            az=math.degrees(projected['target_azimuth_rad']);el=math.degrees(projected['target_elevation_rad'])
            erp=native.erp_visible(world,tracker,target)
            inside=bool(forward_geometry(az,el));front=inside and erp
            perspective_state='VISIBLE' if front else 'OCCLUDED' if inside else 'OUTSIDE_FOV'
            absence=0. if front else absence+.1
            row=dict(frame=step,world_frame=frame,target_distance_m=float(np.linalg.norm(relative)),erp_visible=erp,
                front_visible=front,azimuth_deg=az,elevation_deg=el,seam=bool(projected['wraps_seam']),
                beyond_fov=perspective_state=='OUTSIDE_FOV',perspective_state=perspective_state,
                absence_seconds=absence,collision=collision_state['count']>0,
                inference_latency_s=latency if step else None,action_body_mps=action.tolist(),action_clipped=clipped)
            rows.append(row)
            with (output/'episode_log.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            for tick in range(3):
                driver.update(step,tick,3)
                native.apply_tracker_command(client,carla,tracker,tuple(action),math.degrees(yaw))
                frame=world.tick()
            current_yaw=math.radians(tracker.get_transform().rotation.yaw)
            drift=(current_yaw-yaw+math.pi)%(2*math.pi)-math.pi
            if abs(drift)>math.radians(1):raise RuntimeError('Fixed-heading drift exceeds 1 degree')
        # Include a collision during the final executed action interval.
        if collision_state['count'] and rows and not rows[-1]['collision']:
            rows[-1]['collision']=True
            (output/'episode_log.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        result=evaluate_episode(rows,scenario)
        result.update(scenario_id=scenario['scenario_id'],task_id=scenario['task_id'],observation=observation,
                      synchronous=True,policy_hz=10,controller_hz=30,executed_chunk_steps=1)
        (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    finally:
        if driver is not None:driver.close()
        for actor in reversed(actors):
            if hasattr(actor,'stop'):
                try:actor.stop()
                except RuntimeError:pass
            try:actor.destroy()
            except RuntimeError:pass
        world.apply_settings(original)
