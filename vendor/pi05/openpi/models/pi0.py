import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


class SpatialGroundingHead(nnx.Module):
    """Training-only bbox head: query pooling followed by a two-layer GELU MLP."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, rngs: nnx.Rngs):
        xavier = jax.nn.initializers.xavier_uniform()
        zeros = jax.nn.initializers.zeros
        self.query = nnx.Param(jax.random.normal(rngs.params(), (1, input_dim)) * 0.02)
        self.q_proj = nnx.Linear(input_dim, hidden_dim, kernel_init=xavier, bias_init=zeros, rngs=rngs)
        self.k_proj = nnx.Linear(input_dim, hidden_dim, kernel_init=xavier, bias_init=zeros, rngs=rngs)
        self.v_proj = nnx.Linear(input_dim, hidden_dim, kernel_init=xavier, bias_init=zeros, rngs=rngs)
        self.mlp_in = nnx.Linear(hidden_dim, hidden_dim, kernel_init=xavier, bias_init=zeros, rngs=rngs)
        self.mlp_out = nnx.Linear(hidden_dim, output_dim, kernel_init=xavier, bias_init=zeros, rngs=rngs)
        self.hidden_dim = hidden_dim

    def __call__(self, hidden, input_mask):
        batch = hidden.shape[0]
        query = jnp.broadcast_to(self.query.value, (batch, 1, self.query.value.shape[-1]))
        query = self.q_proj(query)
        keys = self.k_proj(hidden)
        values = self.v_proj(hidden)
        logits = jnp.einsum("bqd,btd->bqt", query, keys) / jnp.sqrt(self.hidden_dim)
        logits = jnp.where(input_mask[:, None, :], logits, jnp.finfo(logits.dtype).min)
        weights = jax.nn.softmax(logits, axis=-1)
        pooled = jnp.einsum("bqt,btd->bqd", weights, values)[:, 0]
        return self.mlp_out(jax.nn.gelu(self.mlp_in(pooled)))


class TargetTrajectoryHead(SpatialGroundingHead):
    """Pool fused observations to ten normalized XYZ futures; no action feedback."""

    def __init__(self, input_dim, hidden_dim, rngs):
        super().__init__(input_dim, hidden_dim, 30, rngs)

    def __call__(self, hidden, input_mask):
        return super().__call__(hidden, input_mask).reshape(hidden.shape[0], 10, 3)


def _history_average_pool_init(key, shape, dtype=jnp.float32):
    """Initialize 16x32 -> 8x16 token projection as 2x2 patch averaging."""
    if tuple(shape) != (512, 128):
        raise ValueError(f"Expected ERP history projection [512,128], got {shape}")
    kernel = np.zeros(shape, dtype=np.float32)
    for out_row in range(8):
        for out_col in range(16):
            out_index = out_row * 16 + out_col
            for in_row in range(2):
                for in_col in range(2):
                    in_index = (2 * out_row + in_row) * 32 + (2 * out_col + in_col)
                    kernel[in_index, out_index] = 0.25
    return jnp.asarray(kernel, dtype=dtype)


def _zeros_init(key, shape, dtype=jnp.float32):
    return jnp.zeros(shape, dtype=dtype)


def _temporal_slot_init(key, shape, dtype=jnp.float32):
    """Small deterministic slot offsets distinguish t-2, t-1 and t at init."""
    value = np.zeros(shape, dtype=np.float32)
    if shape[0] != 3:
        raise ValueError(f"Expected three temporal slots, got {shape}")
    value[:, 0] = np.asarray([-0.01, 0.0, 0.01], dtype=np.float32)
    return jnp.asarray(value, dtype=dtype)


def _source_embedding_init(key, shape, dtype=jnp.float32):
    """Small source/type offsets: history-2, history-1, current, reference."""
    value = np.zeros(shape, dtype=np.float32)
    if shape[0] != 4:
        raise ValueError(f"Expected four source embeddings, got {shape}")
    value[:, 0] = np.asarray([-0.003, -0.001, 0.001, 0.003], dtype=np.float32)
    return jnp.asarray(value, dtype=dtype)


def make_attn_mask(input_mask, mask_ar, *, stable_invalid_queries=False):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = jnp.logical_and(input_mask[:, None, :], input_mask[:, :, None])
    result = jnp.logical_and(attn_mask, valid_mask)
    if stable_invalid_queries:
        first_valid = jnp.argmax(input_mask, axis=1)
        stable = jax.nn.one_hot(first_valid, input_mask.shape[1], dtype=jnp.bool_)
        result = jnp.where(input_mask[:, :, None], result, stable[:, None, :])
    return result


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.image_resolutions = config.image_resolutions
        self.action_loss = config.action_loss
        self.action_loss_scale = config.action_loss_scale
        self.denoising_steps = config.denoising_steps
        self.temporal_history = config.temporal_history
        self.history_length = config.history_length
        self.history_token_count = config.history_token_count
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                posemb_grid=(16, 16),
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        if config.temporal_history:
            if config.image_resolution != (224, 448):
                raise ValueError("Temporal history requires 448x224 ERP images")
            self.history_token_compressor = nnx.Linear(
                512, config.history_token_count, kernel_init=_history_average_pool_init,
                bias_init=_zeros_init, rngs=rngs)
            self.history_time_slots = nnx.Param(
                _temporal_slot_init(None, (3, paligemma_config.width), jnp.float32))
            self.history_time_projection = nnx.Linear(
                1, paligemma_config.width, kernel_init=_zeros_init, bias_init=_zeros_init, rngs=rngs)
            self.history_source_embeddings = nnx.Param(
                _source_embedding_init(None, (4, paligemma_config.width), jnp.float32))
            self.temporal_prefix_layout = (
                ("history_t_minus_2", 0, 128), ("history_t_minus_1", 128, 256),
                ("current_t", 256, 768), ("reference", 768, 1024))
        if config.spatial_grounding:
            self.spatial_grounding_head = SpatialGroundingHead(
                paligemma_config.width,
                config.grounding_hidden_dim,
                config.grounding_output_dim,
                rngs,
            )

        # This attribute gets automatically set by model.train() and model.eval().
        if config.target_trajectory:
            # Append after all original modules to preserve their RNG sequence.
            self.target_trajectory_head = TargetTrajectoryHead(
                paligemma_config.width, config.target_trajectory_hidden_dim, rngs)
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        if self.temporal_history:
            return self._embed_temporal_prefix(obs)
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    def _embed_temporal_prefix(self, obs):
        """Compress only t-2/t-1, retain t and reference, then fuse in Gemma."""
        if (obs.history_images is None or obs.history_valid_mask is None or
                obs.history_time_offsets is None):
            raise ValueError("Temporal history observation fields are required")
        history_images = obs.history_images
        valid = obs.history_valid_mask
        offsets = obs.history_time_offsets
        batch, frames, height, width, channels = history_images.shape
        if (frames, height, width, channels) != (3, 224, 448, 3):
            raise ValueError(f"Expected history images [B,3,224,448,3], got {history_images.shape}")
        if valid.shape != (batch, 3) or offsets.shape != (batch, 3):
            raise ValueError("History masks and offsets must be [B,3]")
        erp_tokens, _ = self.PaliGemma.img(
            history_images.reshape(batch * frames, height, width, channels), train=False)
        if erp_tokens.shape[1] != 512:
            raise ValueError(f"Expected 512 ERP tokens at 448x224, got {erp_tokens.shape}")
        erp_tokens = erp_tokens.reshape(batch, frames, 512, -1)
        historical = erp_tokens[:, :2]
        historical = self.history_token_compressor(jnp.transpose(historical, (0, 1, 3, 2)))
        historical = jnp.transpose(historical, (0, 1, 3, 2))
        current = erp_tokens[:, 2]
        reference, _ = self.PaliGemma.img(obs.images["left_wrist_0_rgb"], train=False)
        if reference.shape[1] != 256:
            raise ValueError(f"Expected 256 reference tokens at 224x224, got {reference.shape}")
        temporal = self.history_time_slots.value[None, :, :] + self.history_time_projection(
            offsets[..., None])
        source = self.history_source_embeddings.value
        historical = historical + temporal[:, :2, None, :] + source[None, :2, None, :]
        current = current + temporal[:, 2, None, :] + source[None, 2, None, :]
        reference = reference + source[None, 3, None, :]
        tokens = [historical[:, 0], historical[:, 1], current, reference]
        counts = [self.history_token_count, self.history_token_count, 512, 256]
        masks = [
            einops.repeat(valid[:, 0], "b -> b s", s=counts[0]),
            einops.repeat(valid[:, 1], "b -> b s", s=counts[1]),
            einops.repeat(obs.image_masks["base_0_rgb"], "b -> b s", s=counts[2]),
            einops.repeat(obs.image_masks["left_wrist_0_rgb"], "b -> b s", s=counts[3]),
        ]
        ar_mask = [False] * sum(counts)
        if obs.tokenized_prompt is not None:
            tokens.append(self.PaliGemma.llm(obs.tokenized_prompt, method="embed"))
            masks.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * obs.tokenized_prompt.shape[1]
        return jnp.concatenate(tokens, axis=1), jnp.concatenate(masks, axis=1), jnp.asarray(ar_mask)

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        per_step, _, _ = self._compute_action_loss_and_prefix(rng, observation, actions, train=train)
        return per_step

    def _compute_action_loss_and_prefix(self, rng, observation, actions, *, train=False):
        if actions.shape[-2:] != (self.action_horizon, self.action_dim):
            raise ValueError("Action labels must match the configured horizon and dimensions")
        if self.action_loss == "sampled_action_mae":
            # Generate from noise exactly as at deployment. Expert actions never
            # enter the sampler; gradients traverse every Euler denoising step.
            prediction, prefix_out, prefix_mask = self._sample_actions_and_prefix(
                rng, observation, num_steps=self.denoising_steps, train=train)
            error = (prediction - actions) * jnp.asarray(self.action_loss_scale, dtype=jnp.float32)
            absolute = jnp.where(error == 0, 0., jnp.abs(error))
            return absolute.mean(axis=-1), prefix_out, prefix_mask
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train,
                                                   image_resolutions=self.image_resolutions)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask, stable_invalid_queries=self.temporal_history)
        positions = jnp.maximum(jnp.cumsum(input_mask, axis=1) - 1, 0)
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        return jnp.mean(jnp.square(v_t - u_t), axis=-1), prefix_out, prefix_mask

    def compute_loss_with_grounding(self, rng, observation, actions, *, train=False):
        """Return configured per-step action loss and normalized ERP bbox corners."""
        if not hasattr(self, "spatial_grounding_head"):
            raise ValueError("This pi0.5 instance has no spatial grounding head")
        per_step, prefix_out, prefix_mask = self._compute_action_loss_and_prefix(
            rng, observation, actions, train=train
        )
        return per_step, self.spatial_grounding_head(prefix_out, prefix_mask)

    def compute_loss_with_target_trajectory(self, rng, observation, actions, *, train=False):
        if not hasattr(self, "target_trajectory_head"):
            raise ValueError("Target trajectory head is disabled")
        per_step, prefix_out, prefix_mask = self._compute_action_loss_and_prefix(
            rng, observation, actions, train=train)
        return per_step, self.target_trajectory_head(prefix_out, prefix_mask)

    def sample_actions_with_target_trajectory(self, rng, observation, *, num_steps=10):
        if not hasattr(self, "target_trajectory_head"):
            raise ValueError("Target trajectory head is disabled")
        actions, prefix_out, prefix_mask = self._sample_actions_and_prefix(
            rng, observation, num_steps=num_steps)
        return actions, self.target_trajectory_head(prefix_out, prefix_mask)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        actions, _, _ = self._sample_actions_and_prefix(rng, observation, num_steps=num_steps, noise=noise)
        return actions

    def sample_actions_with_grounding(self, rng, observation, *, num_steps=10):
        """Expose the auxiliary box for validation without any target-label input."""
        if not hasattr(self, "spatial_grounding_head"):
            raise ValueError("This pi0.5 instance has no spatial grounding head")
        actions, prefix_out, prefix_mask = self._sample_actions_and_prefix(
            rng, observation, num_steps=num_steps)
        return actions, self.spatial_grounding_head(prefix_out, prefix_mask)

    def _sample_actions_and_prefix(self, rng, observation, *, num_steps=10, noise=None, train=False):
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("Differentiable sampling requires a positive static denoising step count")
        observation = _model.preprocess_observation(rng, observation, train=train,
                                                   image_resolutions=self.image_resolutions)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))
        if noise.shape != (batch_size, self.action_horizon, self.action_dim):
            raise ValueError("Noise must match the configured action shape")

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask,
                                          stable_invalid_queries=self.temporal_history)
        positions = jnp.maximum(jnp.cumsum(prefix_mask, axis=1) - 1, 0)
        (prefix_out, _), kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(_, carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask,
                                              stable_invalid_queries=self.temporal_history)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = (jnp.sum(prefix_mask, axis=-1)[:, None] +
                         jnp.cumsum(suffix_mask, axis=-1) - 1)

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t, time + dt

        # Static loop bounds support reverse-mode AD. Rematerialization avoids
        # retaining all action-expert activations across the denoising trajectory.
        x_0, _ = jax.lax.fori_loop(0, num_steps, jax.checkpoint(step), (noise, 1.0))
        return x_0, prefix_out, prefix_mask
