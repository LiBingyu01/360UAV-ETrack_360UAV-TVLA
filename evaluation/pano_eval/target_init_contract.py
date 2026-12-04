import hashlib,json,math
VERSION="generic_tracking_train_first_frame_v1"
BOX_KEYS={"x1","y1","x2","y2","wraps_seam","frame","image_size"}
def validate_box(box):
    if set(box)!=BOX_KEYS or box.get("frame")!=0 or box.get("image_size")!=[1920,960]: raise ValueError("invalid first-frame box")
    x1,y1,x2,y2=[float(box[k]) for k in ("x1","y1","x2","y2")]
    if not all(math.isfinite(v) for v in (x1,y1,x2,y2)) or not (0<=x1<1920 and 0<=x2<1920 and 0<=y1<y2<=960): raise ValueError("invalid box extent")
    if x1==x2 or bool(box["wraps_seam"]) != (x1>x2): raise ValueError("invalid seam box")
    return box
def instruction_for(kind,box=None):
    if kind in ("uav","drone","UAV"): kind="UAV"
    if kind not in ("human","vehicle","UAV"): raise ValueError("unknown target kind")
    return f"Track the {kind} designated in the initial reference frame. Maintain the identity of this same {kind} throughout the episode, regardless of its current position, viewing angle, or visibility. Ignore other similar {kind}s. Continue following the target with fixed UAV heading, and reacquire it after temporary occlusion or disappearance."
def packet_digest(instruction,box):
    validate_box(box); return hashlib.sha256(json.dumps(dict(instruction=instruction,initial_target=box),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def validate_packet(kind,instruction,box):
    if instruction!=instruction_for(kind): raise ValueError("instruction is not the fixed training instruction")
    validate_box(box); return packet_digest(instruction,box)
