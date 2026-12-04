"""Load the original Orbax parameters using the frozen, evaluated model code.

Run each backbone in a separate Python process: both vendor trees use the
upstream ``openpi`` namespace. No pretrained initialization is needed.
"""
from pathlib import Path
import json
import os
import sys
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]


def configure_runtime(variant):
    if variant not in ("pi0", "pi05", "pi0_ft", "pi05_ft"):
        raise ValueError("Unsupported OpenPI checkpoint variant")
    source = CODE_ROOT / "vendor" / variant
    previous = sys.modules.get("openpi")
    if previous is not None and not Path(previous.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Use a separate process for each backbone; another openpi is already imported")
    sys.path.insert(0, str(source))
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    # The recorded environment used CUDA 12.9 ptxas. Prefer the pip compiler
    # if available; do not hardcode the author's virtual environment path.
    for entry in sys.path:
        cuda = Path(entry) / "nvidia/cuda_nvcc"
        if (cuda / "bin/ptxas").is_file():
            os.environ["PATH"] = str(cuda / "bin") + os.pathsep + os.environ.get("PATH", "")
            if "--xla_gpu_cuda_data_dir" not in os.environ.get("XLA_FLAGS", ""):
                os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_cuda_data_dir=" + str(cuda)
            break


def validate_sample(sample):
    for key, shape in (("images", (3, 224, 448, 3)), ("reference_image", (224, 224, 3))):
        arr = np.asarray(sample[key])
        if arr.shape != shape or arr.dtype != np.uint8:
            raise ValueError(f"{key} must be uint8 RGB {shape}; received {arr.shape}, {arr.dtype}")
    state = np.asarray(sample["state"])
    valid = np.asarray(sample["history_valid_mask"])
    offsets = np.asarray(sample["history_time_offsets"])
    if state.shape != (3,) or not np.isfinite(state).all():
        raise ValueError("state must be the three measured initial-heading XYZ velocities in m/s")
    if valid.shape != (3,) or valid.dtype != np.bool_ or not valid[-1]:
        raise ValueError("history_valid_mask must be bool [3] with a valid current frame")
    if offsets.shape != (3,) or not np.isfinite(offsets).all():
        raise ValueError("history_time_offsets must contain three finite values")
    if abs(float(offsets[-1])) > 1e-6 or np.any(offsets > 1e-6):
        raise ValueError("History must end at current time and contain no future observations")
    expected = np.array([-.2, -.1, 0.], dtype=np.float32)
    if not np.allclose(offsets[valid], expected[valid], atol=.002, rtol=0):
        raise ValueError("The released policy requires adjacent 10 Hz observations")
    if not isinstance(sample["language"], str) or not sample["language"].strip():
        raise ValueError("language must be a nonempty tracking instruction")


def load_sample(path):
    # Deliberate allowlist: action labels and target trajectories never enter inference.
    keys = ("images", "reference_image", "state", "history_valid_mask", "history_time_offsets")
    with np.load(path, allow_pickle=False) as data:
        sample = {key: data[key] for key in keys}
        sample["language"] = str(data["language"].item())
    validate_sample(sample)
    return sample


class Policy:
    def __init__(self, weights_root, variant="pi05", seed=17):
        configure_runtime(variant)
        import jax
        from flax import nnx
        import orbax.checkpoint as ocp
        import sentencepiece
        from openpi.models.pi0_config import Pi0Config
        from openpi.models.tokenizer import PaligemmaTokenizer
        from panouav_e.normalization import ActionNormalizer

        self.variant = variant
        self.root = Path(weights_root).resolve()
        folder = self.root / ("baselines/" + variant if variant.endswith("_ft") else variant)
        self.is_pi05 = variant.startswith("pi05")
        self.selection = json.loads((folder / "selection.json").read_text())
        statistics = json.loads((folder / "normalization.json").read_text())
        self.action_normalizer = ActionNormalizer(statistics, "quantile")
        self.state_normalizer = ActionNormalizer(dict(statistics, actions=statistics["state"]), "quantile")
        config = json.loads((folder / "model_config.json").read_text())
        for key in ("image_resolution", "history_image_resolution", "action_loss_scale"):
            if key in config:
                config[key] = tuple(config[key])
        cfg = Pi0Config(**config)
        self.temporal = bool(config.get("temporal_history", False))
        if cfg.pi05 != self.is_pi05 or cfg.action_dim != 3 or cfg.action_horizon != 10:
            raise ValueError("Checkpoint configuration is incompatible with the requested variant")
        reference = nnx.state(nnx.eval_shape(cfg.create, jax.random.key(0))).to_pure_dict()
        with ocp.PyTreeCheckpointer() as checkpointer:
            weights = checkpointer.restore(
                folder / "checkpoint",
                args=ocp.args.PyTreeRestore(
                    item=reference,
                    restore_args=jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), reference),
                ),
            )
        if "params" in weights:
            weights = weights["params"]
        model = cfg.load(weights)
        model.eval()
        graph, params = nnx.split(model)
        self.params = jax.device_put(params)
        del weights, model
        # Use the unchanged tokenizer method, with the released local asset.
        # Bypassing only its downloader makes offline inference possible.
        self.tokenizer = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
        self.tokenizer._max_len = 384
        self.tokenizer._tokenizer = sentencepiece.SentencePieceProcessor(
            model_proto=(self.root / "assets/paligemma_tokenizer.model").read_bytes()
        )

        def infer(parameters, observation):
            return nnx.merge(graph, parameters).sample_actions(jax.random.key(seed), observation, num_steps=10)

        self._infer = jax.jit(infer)
        self.seed = int(seed)

    def observation(self, samples):
        import jax.numpy as jnp
        from openpi.models.model import Observation
        for sample in samples:
            validate_sample(sample)
        batch = len(samples)
        states = np.stack([self.state_normalizer.normalize(s["state"]) for s in samples])
        tokens = [self.tokenizer.tokenize(s["language"], states[i] if self.is_pi05 else None)
                  for i, s in enumerate(samples)]
        history = np.stack([s["images"] for s in samples]).astype(np.float32) / 127.5 - 1
        reference = np.stack([s["reference_image"] for s in samples]).astype(np.float32) / 127.5 - 1
        images = {"base_0_rgb": history[:, -1], "left_wrist_0_rgb": reference,
                  "right_wrist_0_rgb": np.zeros((batch, 224, 224, 3), np.float32)}
        fields = dict(
            images={key: jnp.asarray(value) for key, value in images.items()},
            image_masks={key: jnp.full((batch,), key != "right_wrist_0_rgb") for key in images},
            state=jnp.asarray(states),
            tokenized_prompt=jnp.asarray(np.stack([t[0] for t in tokens])),
            tokenized_prompt_mask=jnp.asarray(np.stack([t[1] for t in tokens])),
            history_images=jnp.asarray(history),
            history_valid_mask=jnp.asarray(np.stack([s["history_valid_mask"] for s in samples])),
            history_time_offsets=jnp.asarray(np.stack([s["history_time_offsets"] for s in samples]).astype(np.float32)),
        )
        if not self.temporal:
            for key in ("history_images", "history_valid_mask", "history_time_offsets"):
                fields.pop(key)
        return Observation(**fields)

    def predict(self, samples):
        if not samples:
            raise ValueError("Provide at least one observation")
        output = np.asarray(self._infer(self.params, self.observation(samples)))
        actions = self.action_normalizer.denormalize(output)
        if actions.shape != (len(samples), 10, 3) or not np.isfinite(actions).all():
            raise RuntimeError("Invalid action output")
        return actions
