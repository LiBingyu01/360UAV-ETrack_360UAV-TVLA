"""Generate exactly one public annotation from the actual first ERP observation."""
import json,math,hashlib
from .target_init_contract import instruction_for,packet_digest,validate_box,VERSION

def project_local_corners(points,width=1920,height=960):
    lon=[math.atan2(y,x) for x,y,z in points]
    lat=[math.atan2(z,math.hypot(x,y)) for x,y,z in points]
    center=math.atan2(sum(math.sin(a) for a in lon),sum(math.cos(a) for a in lon))
    unwrapped=[((a-center+math.pi)%(2*math.pi))-math.pi+center for a in lon]
    left=(min(unwrapped)/(2*math.pi)+.5)*width;right=(max(unwrapped)/(2*math.pi)+.5)*width
    box=dict(x1=left%width,y1=max(0.,min(float(height),(.5-max(lat)/math.pi)*height)),x2=right%width,y2=max(0.,min(float(height),(.5-min(lat)/math.pi)*height)),wraps_seam=left<0 or right>=width,frame=0,image_size=[width,height])
    validate_box(box);return box

def initialize(camera,target,scenario,width,height,output,image_bgra,world_frame):
    if float(scenario.get('panorama',{}).get('longitude_offset_deg',-90))!=-90:raise ValueError('Projection requires frozen longitude offset -90')
    transform=camera.get_transform();matrix=transform.get_inverse_matrix()
    if len(matrix)!=4:matrix=[matrix[i:i+4] for i in range(0,16,4)]
    bounds=target.bounding_box
    if str(target.type_id)=='vehicle.pano_uav':
        import carla
        bounds=carla.BoundingBox(carla.Location(),bounds.extent);bounds.rotation=target.bounding_box.rotation
    corners=bounds.get_world_vertices(target.get_transform());points=[]
    for p in corners:
        xyz=[float(p.x),float(p.y),float(p.z),1.]
        points.append(tuple(sum(float(matrix[i][j])*xyz[j] for j in range(4)) for i in range(3)))
    box=project_local_corners(points,width,height);instruction=instruction_for(scenario['target_kind'],box)
    from .remote_policy import _bgra_to_jpeg
    from PIL import Image,ImageDraw
    from io import BytesIO
    jpeg=_bgra_to_jpeg(image_bgra,width,height,90);(output/'initial_frame.jpg').write_bytes(jpeg)
    source=Image.open(BytesIO(jpeg)).convert('RGB')
    from .observation_inputs import reference_image_224
    ref=reference_image_224(source,box,context_scale=2.5)
    Image.fromarray(ref).save(output/'reference_image.png')
    (output/'tracking_instruction.txt').write_text(instruction+'\n',encoding='utf8')
    (output/'reference_image_meta.json').write_text(json.dumps({'schema':'first_frame_erp_context_v1','context_scale':2.5,'size':[224,224],'masked':False,'crop_implementation':'training_inputs.reference_image_224','persistent':True},indent=2))
    packet=dict(version=VERSION,instruction=instruction,initial_target=box,initialization_sha256=packet_digest(instruction,box),reference_image='reference_image.png',reference_image_sha256=hashlib.sha256((output/'reference_image.png').read_bytes()).hexdigest(),target_kind=scenario['target_kind'],source='simulator actor bounding-box annotation at actual observation frame 0 only',annotation_frame=0,world_frame=int(world_frame),image_sha256=hashlib.sha256(jpeg).hexdigest(),original_task_instruction=scenario['instruction'],coordinates='original ERP pixels; same representation as training; never resized into model pixels',frozen_for_episode=True)
    (output/'initialization.json').write_text(json.dumps(packet,indent=2)+'\n',encoding='utf8')
    overlay=Image.open(BytesIO(jpeg)).convert('RGB');draw=ImageDraw.Draw(overlay)
    segments=[(box['x1'],box['y1'],width-1,box['y2']),(0,box['y1'],box['x2'],box['y2'])] if box['wraps_seam'] else [(box['x1'],box['y1'],box['x2'],box['y2'])]
    for segment in segments:draw.rectangle(segment,outline=(255,64,64),width=4)
    draw.text((12,12),'FIRST-FRAME TARGET INITIALIZATION',fill=(255,64,64));overlay.save(output/'initial_target_overlay.jpg',quality=95)
    return packet
