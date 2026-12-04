import dataclasses
import math
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # PanoUAV-E: training-only panorama grounding branch. It is deliberately
    # bypassed by sample_actions(), so deployment latency and action semantics
    # remain identical to pi0.5.
    spatial_grounding: bool = False
    grounding_output_dim: int = 4
    grounding_hidden_dim: int = 256
    # Height, width for the current image; reference image slots remain 224x224.
    image_resolution: tuple[int, int] = (224, 224)
    action_loss: str = "flow_matching_mse"
    action_loss_scale: tuple[float, ...] | None = None
    denoising_steps: int = 10
    temporal_history: bool = False
    history_length: int = 3
    history_token_count: int = 128
    history_image_resolution: tuple[int, int] = (224, 448)
    target_trajectory: bool = False
    target_trajectory_hidden_dim: int = 256
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    pytorch_compile_mode: str | None = "max-autotune"

    def __post_init__(self):
        if not self.pi05 and self.discrete_state_input:
            raise ValueError("Pi0 must retain native continuous state conditioning")
        if self.target_trajectory and (not self.temporal_history or self.action_horizon != 10 or
                                       self.target_trajectory_hidden_dim < 1 or self.spatial_grounding):
            raise ValueError("Target trajectory auxiliary head requires history-only and horizon 10")
        if self.action_loss not in ("flow_matching_mse", "sampled_action_mae"):
            raise ValueError("Unknown action loss")
        if type(self.denoising_steps) is not int or self.denoising_steps < 1:
            raise ValueError("denoising_steps must be a positive integer")
        if self.action_loss == "sampled_action_mae":
            if (self.action_loss_scale is None or len(self.action_loss_scale) != self.action_dim or
                    any(not math.isfinite(v) or v <= 0 for v in self.action_loss_scale)):
                raise ValueError("Physical action MAE requires positive finite per-axis normalization scales")
        if self.image_resolution not in ((224, 224), (224, 448)):
            raise ValueError("Supported current image resolutions are HxW 224x224 and 224x448")
        if self.temporal_history:
            if self.history_length != 3 or self.history_token_count != 128:
                raise ValueError("Temporal history requires exactly three frames and 128 history tokens")
            if self.image_resolution != self.history_image_resolution:
                raise ValueError("History and current ERP resolutions must match")
        if self.spatial_grounding and not self.pi05:
            raise ValueError("Spatial grounding is implemented for pi0.5 only")
        if self.grounding_output_dim != 4:
            raise ValueError("Panorama grounding output must be 4 normalized ERP bbox corners")
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if self.pytorch_compile_mode is not None:
            assert self.pytorch_compile_mode in [
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ]

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        current_image_spec = jax.ShapeDtypeStruct([batch_size, *self.image_resolution, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": current_image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                history_images=(jax.ShapeDtypeStruct(
                    [batch_size, self.history_length, *self.history_image_resolution, 3], jnp.float32)
                    if self.temporal_history else None),
                history_valid_mask=(jax.ShapeDtypeStruct([batch_size, self.history_length], jnp.bool_)
                                    if self.temporal_history else None),
                history_time_offsets=(jax.ShapeDtypeStruct([batch_size, self.history_length], jnp.float32)
                                      if self.temporal_history else None),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    @property
    def image_resolutions(self):
        return {"base_0_rgb": self.image_resolution,
                "left_wrist_0_rgb": (224, 224), "right_wrist_0_rgb": (224, 224)}

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
