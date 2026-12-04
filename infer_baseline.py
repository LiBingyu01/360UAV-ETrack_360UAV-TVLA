#!/usr/bin/env python3
"""Portable inference for the released PyTorch comparison checkpoints."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from tvla.policy import CODE_ROOT, load_sample


def load_bc(root, name, device):
    import torch
    path = CODE_ROOT / "vendor" / name / "baseline_models.py"
    spec = importlib.util.spec_from_file_location("released_bc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    folder = root / "baselines" / name
    selection = json.loads((folder / "selection.json").read_text())
    artifact = torch.load(folder / selection["checkpoint"], map_location="cpu", weights_only=True)
    model = module.build_model(name, pretrained=False)
    model.load_state_dict(artifact["model"], strict=True)
    model.to(device).eval()
    center = torch.tensor(selection["normalization_center"], device=device, dtype=torch.float32)
    scale = torch.tensor(selection["normalization_scale"], device=device, dtype=torch.float32)

    @torch.inference_mode()
    def predict(samples):
        inputs = module.model_inputs(module.collate(samples), device, center, scale)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            value = model(*inputs)
        return (value.float() * scale + center).cpu().numpy()

    return predict, selection


def load_fastwam(root, device):
    """Reconstruct all modules and strictly load the complete fine-tuned state.

    The release already contains the trained VAE and text encoder. Only their
    tokenizer is a separate asset; downloading base model weights is unnecessary.
    """
    import torch
    import yaml
    project = CODE_ROOT / "vendor/fastwam_project"
    # Import the exact adapter snapshot used for the benchmark.
    if "panouav_e" in sys.modules:
        raise RuntimeError("Run FastWAM in its own Python process")
    sys.path.insert(0, str(project))
    source = project / "model/03_wam/fastwam"
    sys.path.insert(0, str(source / "src"))
    from fastwam.models.wan22.fastwam import FastWAM
    from fastwam.models.wan22.wan_video_dit import WanVideoDiT
    from fastwam.models.wan22.action_dit import ActionDiT
    from fastwam.models.wan22.mot import MoT
    from fastwam.models.wan22.wan_video_text_encoder import WanTextEncoder, HuggingfaceTokenizer
    from fastwam.models.wan22.wan_video_vae import WanVideoVAE38
    from panouav_e.adapters.wam_matched import MatchedWAM
    from panouav_e.adapters.wam_full_ft import enable_full_finetuning, FullFTWAM
    from panouav_e.normalization import ActionNormalizer

    folder = root / "baselines/fastwam"
    selection = json.loads((folder / "selection.json").read_text())
    config = yaml.safe_load((source / "configs/model/fastwam.yaml").read_text())
    video_config, action_config = config["video_dit_config"], config["action_dit_config"]
    video_config.update(action_dim=7, use_gradient_checkpointing=False)
    action_config.update(action_dim=3, use_gradient_checkpointing=False)
    dtype = torch.bfloat16
    video = WanVideoDiT(**video_config).to(dtype=dtype)
    action = ActionDiT(**action_config).to(dtype=dtype)
    mot = MoT(mixtures={"video": video, "action": action}, mot_checkpoint_mixed_attn=False)
    vae = WanVideoVAE38().to(dtype=dtype)
    text = WanTextEncoder().to(dtype=dtype)
    tokenizer = HuggingfaceTokenizer(name=str(root / "assets/umt5-xxl"), seq_len=512, clean="whitespace",
                                    local_files_only=True)
    native = FastWAM(video_expert=video, action_expert=action, mot=mot, vae=vae,
                     text_encoder=text, tokenizer=tokenizer, text_dim=4096, proprio_dim=8,
                     device=device, torch_dtype=dtype, action_train_shift=1., action_infer_shift=1.)
    normalizer = ActionNormalizer(folder / "normalization.json", "quantile")
    enable_full_finetuning(native, "fastwam")
    FullFTWAM(native, "fastwam", normalizer, reconstruction_weight=0., training_objective="action_only")
    model = MatchedWAM(native, "fastwam", normalizer)
    state = torch.load(folder / selection["checkpoint"], map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.to(device=device, dtype=dtype).eval()
    native.device = torch.device(device)
    return model.predict, selection





def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights-root", type=Path, required=True)
    p.add_argument("--model", choices=["temporal_bc", "dvat_bc", "fastwam"], required=True)
    p.add_argument("--input", type=Path, default=CODE_ROOT / "examples/observation.npz")
    p.add_argument("--output", type=Path, default=Path("outputs/baseline.json"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    import torch
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    sample = load_sample(args.input)
    loader = {"fastwam": load_fastwam}.get(args.model, load_bc)
    params = (args.weights_root.resolve(), args.device) if args.model == "fastwam" else (args.weights_root.resolve(), args.model, args.device)
    predict, selection = loader(*params)
    loaded = time.perf_counter()
    a = predict([sample])
    first = time.perf_counter()
    b = predict([sample])
    end = time.perf_counter()
    if a.shape != (1, 10, 3) or not np.isfinite(a).all():
        raise ValueError("Nonfinite or incompatible predictions")
    np.testing.assert_array_equal(a, b)
    result = dict(model=args.model, checkpoint_step=selection["step"], shape=list(a.shape),
                  velocities=a[0].tolist(), units="m/s", coordinate_frame="initial_heading_body_xyz_up",
                  repeat_deterministic=True, strict_checkpoint_load=True, target_labels_used=False,
                  load_s=loaded-start, first_prediction_s=first-loaded, warm_prediction_s=end-first)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
