"""
MIT License

Copyright (c) 2026 Z Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

DFlash2 architecture adapted from:
https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py
"""

from collections.abc import Sequence
from copy import deepcopy
from typing import Literal, cast

import torch
from torch import nn
from torch.nn import functional
from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import (
    FlashAttentionKwargs,
    GradientCheckpointingLayer,
    Qwen3Config,
    Qwen3MLP,
    Qwen3RMSNorm,
)
from typing_extensions import Unpack

from speculators.models.dflash.model_definitions import Qwen3DFlashDecoderLayer

__all__ = [
    "BlockRoutedMoEMLP",
    "CandidateSelector",
    "DFlareContextMixer",
    "GroupedDynamicCausalConv",
    "LFM3BlockGatedShortConv",
    "LFM3ShortConvDFlash2DecoderLayer",
    "MoERoutingStats",
    "Qwen3DFlash2DecoderLayer",
    "compute_moe_load_balancing_loss",
    "grouped_dynamic_conv",
]

MoERoutingStats = tuple[torch.Tensor, torch.Tensor]


def grouped_dynamic_conv(
    hidden_states: torch.Tensor,
    delta_kernel: torch.Tensor,
    base_kernel: torch.Tensor,
    *,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Apply a token-conditioned grouped causal convolution within draft blocks."""
    hidden_size = hidden_states.shape[-1]
    if hidden_size % group_size:
        raise ValueError(
            f"hidden_size ({hidden_size}) must be divisible by group_size "
            f"({group_size})."
        )

    kernel_size = base_kernel.shape[0]
    if kernel_size > block_size:
        raise ValueError(
            f"kernel_size ({kernel_size}) cannot exceed block_size ({block_size})."
        )
    num_groups = hidden_size // group_size
    if base_kernel.shape != (kernel_size, hidden_size):
        raise ValueError(
            "base_kernel must have shape [kernel_size, hidden_size], got "
            f"{tuple(base_kernel.shape)}."
        )
    expected_delta_shape = (*hidden_states.shape[:-1], kernel_size, num_groups)
    if delta_kernel.shape != expected_delta_shape:
        raise ValueError(
            f"delta_kernel must have shape {expected_delta_shape}, got "
            f"{tuple(delta_kernel.shape)}."
        )

    original_shape = hidden_states.shape
    flat_hidden = hidden_states.reshape(-1, num_groups, group_size)
    flat_delta = delta_kernel.reshape(-1, kernel_size, num_groups)
    positions = torch.arange(
        flat_hidden.shape[0], device=hidden_states.device
    ).remainder(block_size)
    output = torch.zeros_like(flat_hidden)

    for tap in range(kernel_size):
        if tap == 0:
            shifted = flat_hidden
        else:
            padding = flat_hidden.new_zeros(tap, num_groups, group_size)
            shifted = torch.cat([padding, flat_hidden[:-tap]], dim=0)
        coefficient = (
            base_kernel[tap].to(flat_hidden.dtype).view(1, num_groups, group_size)
            + flat_delta[:, tap, :, None]
        )
        valid = positions.ge(tap).view(-1, 1, 1)
        output = output + shifted * coefficient * valid

    return output.reshape(original_shape)


class GroupedDynamicCausalConv(nn.Module):
    """Input/output local convolutions driven by one hidden-state projection."""

    def __init__(
        self,
        hidden_size: int,
        *,
        block_size: int,
        kernel_size: int,
        group_size: int,
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size "
                f"({group_size})."
            )
        if kernel_size > block_size:
            raise ValueError(
                f"kernel_size ({kernel_size}) cannot exceed block_size ({block_size})."
            )
        self.block_size = block_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.empty(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(
            hidden_size,
            2 * kernel_size * self.num_groups,
            bias=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize both convolutions as identity transforms."""
        with torch.no_grad():
            self.base_kernel.zero_()
            self.base_kernel[:, 0].fill_(1.0)
            self.kernel_projection.weight.zero_()

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convolve sublayer inputs and return its output-side dynamic kernel."""
        kernels = self.kernel_projection(hidden_states).view(
            *hidden_states.shape[:-1],
            2,
            self.kernel_size,
            self.num_groups,
        )
        prepared = grouped_dynamic_conv(
            hidden_states,
            kernels[..., 0, :, :],
            self.base_kernel[0],
            block_size=self.block_size,
            group_size=self.group_size,
        )
        return prepared, kernels[..., 1, :, :]

    def finish(
        self, hidden_states: torch.Tensor, delta_kernel: torch.Tensor
    ) -> torch.Tensor:
        """Convolve sublayer outputs with the saved output-side kernel."""
        return grouped_dynamic_conv(
            hidden_states,
            delta_kernel,
            self.base_kernel[1],
            block_size=self.block_size,
            group_size=self.group_size,
        )


class DFlareContextMixer(nn.Module):
    """Per-attention-layer softmax mixture and RMSNorm over verifier hidden states."""

    def __init__(
        self,
        hidden_size: int,
        *,
        num_target_layers: int,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        if num_target_layers < 1:
            raise ValueError(
                f"num_target_layers must be >= 1, got {num_target_layers}."
            )
        self.hidden_size = hidden_size
        self.num_target_layers = num_target_layers
        self.mix_logits = nn.Parameter(torch.zeros(num_target_layers))
        self.norm = Qwen3RMSNorm(hidden_size, eps=rms_norm_eps)

    def reset_parameters(self) -> None:
        """Restore uniform layer weights and unit RMSNorm gain."""
        with torch.no_grad():
            self.mix_logits.zero_()
            self.norm.weight.fill_(1.0)

    def forward(self, target_hidden: torch.Tensor) -> torch.Tensor:
        expected_width = self.num_target_layers * self.hidden_size
        if target_hidden.shape[-1] != expected_width:
            raise ValueError(
                "target_hidden last dimension must equal "
                f"num_target_layers * hidden_size ({expected_width}), got "
                f"{target_hidden.shape[-1]}."
            )
        stacked = target_hidden.view(
            *target_hidden.shape[:-1],
            self.num_target_layers,
            self.hidden_size,
        )
        weights = torch.softmax(self.mix_logits, dim=0, dtype=torch.float32)
        weight_shape = (*([1] * (stacked.ndim - 2)), self.num_target_layers, 1)
        mixed = (stacked.float() * weights.view(weight_shape)).sum(dim=-2)
        return self.norm(mixed.to(target_hidden.dtype))


class LFM3BlockGatedShortConv(nn.Module):
    """Block-isolated bidirectional LFM3 gated depthwise short convolution."""

    def __init__(
        self,
        hidden_size: int,
        *,
        block_size: int,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}.")
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}.")
        self.hidden_size = hidden_size
        self.block_size = block_size
        self.kernel_size = kernel_size
        self.left_pad = (kernel_size - 1) // 2
        self.right_pad = kernel_size // 2
        self.in_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            bias=False,
        )
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-2] % self.block_size:
            raise ValueError(
                f"token dimension ({hidden_states.shape[-2]}) must be divisible "
                f"by block_size ({self.block_size})."
            )
        b_gate, c_gate, x_val = self.in_proj(hidden_states).chunk(3, dim=-1)
        bx_blocks = (
            (b_gate * x_val)
            .reshape(-1, self.block_size, self.hidden_size)
            .transpose(1, 2)
        )
        padded = functional.pad(bx_blocks, (self.left_pad, self.right_pad))
        conv_out = functional.conv1d(
            padded,
            self.conv.weight.to(padded.dtype),
            groups=self.hidden_size,
        ).transpose(1, 2)
        gated = c_gate * conv_out.reshape_as(c_gate)
        return self.out_proj(gated)


class BlockRoutedMoEMLP(nn.Module):
    """SwiGLU MoE routed once per draft block from slot 0 (anchor representation)."""

    def __init__(
        self,
        config: Qwen3Config,
        *,
        block_size: int,
        num_experts: int,
        top_k: int = 2,
        expert_intermediate_size: int | None = None,
        shared_intermediate_size: int = 0,
    ) -> None:
        super().__init__()
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}.")
        if num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {num_experts}.")
        if top_k < 1 or top_k > num_experts:
            raise ValueError(
                f"top_k ({top_k}) must be in [1, num_experts ({num_experts})]."
            )
        resolved_inter = expert_intermediate_size or max(
            64, config.intermediate_size // num_experts
        )
        self.hidden_size = config.hidden_size
        self.block_size = block_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_intermediate_size = resolved_inter
        self.shared_intermediate_size = shared_intermediate_size

        self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
        expert_cfg = deepcopy(config)
        expert_cfg.intermediate_size = resolved_inter
        self.experts = nn.ModuleList([Qwen3MLP(expert_cfg) for _ in range(num_experts)])
        self.shared_expert: Qwen3MLP | None = None
        if shared_intermediate_size > 0:
            shared_cfg = deepcopy(config)
            shared_cfg.intermediate_size = shared_intermediate_size
            self.shared_expert = Qwen3MLP(shared_cfg)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden_states.shape[-2] % self.block_size:
            raise ValueError(
                f"token dimension ({hidden_states.shape[-2]}) must be divisible "
                f"by block_size ({self.block_size})."
            )
        blocks = hidden_states.reshape(-1, self.block_size, self.hidden_size)
        anchor_hidden = blocks[:, 0, :]
        router_logits = self.router(anchor_hidden)
        router_probs = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
        topk_probs, topk_ids = torch.topk(router_probs, self.top_k, dim=-1)
        if self.top_k > 1:
            topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(
                1e-12
            )
        else:
            topk_weights = topk_probs

        sparse_weights = torch.zeros_like(router_probs).scatter_(
            1, topk_ids, topk_weights
        )
        output = torch.zeros_like(blocks)
        for expert_idx, raw_expert in enumerate(self.experts):
            expert = cast("Qwen3MLP", raw_expert)
            weight = sparse_weights[:, expert_idx].to(blocks.dtype)[:, None, None]
            # Scale the bias-free SwiGLU activation before down_proj so autograd
            # retains [M, Q, I_e] rather than [M, Q, D] per expert.
            inter = expert.act_fn(expert.gate_proj(blocks)) * expert.up_proj(blocks)
            output = output + expert.down_proj(inter * weight)
        if self.shared_expert is not None:
            output = output + self.shared_expert(blocks)
        return output.reshape_as(hidden_states), router_probs, topk_ids


def compute_moe_load_balancing_loss(
    moe_routing: Sequence[MoERoutingStats],
    loss_mask: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Compute Switch-style block-routing load-balancing loss over valid blocks."""
    if not moe_routing:
        return loss_mask.new_zeros((), dtype=torch.float32)

    valid_mask = loss_mask.reshape(-1, block_size).gt(0).any(dim=-1).to(torch.float32)
    valid_blocks = valid_mask.sum()
    denom = valid_blocks.clamp_min(1.0)
    has_valid = (valid_blocks > 0).to(torch.float32)

    total_loss = valid_mask.new_zeros(())
    for router_probs, topk_ids in moe_routing:
        num_experts = router_probs.shape[-1]
        top_k = topk_ids.shape[-1]
        mean_prob = (router_probs * valid_mask.unsqueeze(-1)).sum(dim=0) / denom
        expert_hits = (
            functional.one_hot(topk_ids, num_classes=num_experts)
            .to(torch.float32)
            .sum(dim=1)
        )
        expert_frac = (expert_hits * valid_mask.unsqueeze(-1)).sum(dim=0) / (
            denom * top_k
        )
        layer_loss = num_experts * (expert_frac * mean_prob).sum()
        total_loss = total_loss + layer_loss * has_valid

    return total_loss / len(moe_routing)


def _build_dflash2_mlp(
    config: Qwen3Config,
    *,
    block_size: int,
    moe_num_experts: int,
    moe_top_k: int,
    moe_expert_intermediate_size: int | None,
    moe_shared_intermediate_size: int,
) -> nn.Module:
    if moe_num_experts > 0:
        return BlockRoutedMoEMLP(
            config,
            block_size=block_size,
            num_experts=moe_num_experts,
            top_k=moe_top_k,
            expert_intermediate_size=moe_expert_intermediate_size,
            shared_intermediate_size=moe_shared_intermediate_size,
        )
    return Qwen3MLP(config)


class Qwen3DFlash2DecoderLayer(Qwen3DFlashDecoderLayer):
    """DFlash decoder layer with optional local conv, DFlare context, and Block-MoE."""

    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int,
        *,
        block_size: int,
        conv_kernel_size: int,
        conv_group_size: int,
        num_target_layers: int | None = None,
        context_fusion: Literal["fc", "dflare"] = "fc",
        moe_num_experts: int = 0,
        moe_top_k: int = 2,
        moe_expert_intermediate_size: int | None = None,
        moe_shared_intermediate_size: int = 0,
    ) -> None:
        super().__init__(config=config, layer_idx=layer_idx)
        if moe_num_experts > 0:
            self.mlp = _build_dflash2_mlp(  # type: ignore[assignment]
                config,
                block_size=block_size,
                moe_num_experts=moe_num_experts,
                moe_top_k=moe_top_k,
                moe_expert_intermediate_size=moe_expert_intermediate_size,
                moe_shared_intermediate_size=moe_shared_intermediate_size,
            )
        if conv_kernel_size > 0:
            conv_kwargs = {
                "block_size": block_size,
                "kernel_size": conv_kernel_size,
                "group_size": conv_group_size,
            }
            self.attention_conv: GroupedDynamicCausalConv | None = (
                GroupedDynamicCausalConv(config.hidden_size, **conv_kwargs)
            )
            self.mlp_conv: GroupedDynamicCausalConv | None = GroupedDynamicCausalConv(
                config.hidden_size, **conv_kwargs
            )
        else:
            self.attention_conv = None
            self.mlp_conv = None

        self.context_mixer: DFlareContextMixer | None = None
        if context_fusion == "dflare":
            if num_target_layers is None:
                raise ValueError(
                    "num_target_layers is required when context_fusion='dflare'."
                )
            self.context_mixer = DFlareContextMixer(
                config.hidden_size,
                num_target_layers=num_target_layers,
                rms_norm_eps=config.rms_norm_eps,
            )

    def reset_convolutions(self) -> None:
        """Restore the DFlash-equivalent identity initialization."""
        if self.attention_conv is not None:
            self.attention_conv.reset_parameters()
        if self.mlp_conv is not None:
            self.mlp_conv.reset_parameters()
        if self.context_mixer is not None:
            self.context_mixer.reset_parameters()

    def forward(  # type: ignore[override]
        self,
        target_hidden: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Cache | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        return_routing: bool = False,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor | tuple[torch.Tensor, MoERoutingStats | None]:
        assert hidden_states is not None  # noqa: S101
        if self.context_mixer is not None:
            assert target_hidden is not None  # noqa: S101
            target_hidden = self.context_mixer(target_hidden)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_output_kernel: torch.Tensor | None = None
        if self.attention_conv is not None:
            hidden_states, attn_output_kernel = self.attention_conv.prepare(
                hidden_states
            )
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )[0]
        if self.attention_conv is not None and attn_output_kernel is not None:
            hidden_states = self.attention_conv.finish(
                hidden_states, attn_output_kernel
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        mlp_output_kernel: torch.Tensor | None = None
        if self.mlp_conv is not None:
            hidden_states, mlp_output_kernel = self.mlp_conv.prepare(hidden_states)

        routing: MoERoutingStats | None = None
        if isinstance(self.mlp, BlockRoutedMoEMLP):
            hidden_states, router_probs, topk_ids = self.mlp(hidden_states)
            routing = (router_probs, topk_ids)
        else:
            hidden_states = self.mlp(hidden_states)
        if self.mlp_conv is not None and mlp_output_kernel is not None:
            hidden_states = self.mlp_conv.finish(hidden_states, mlp_output_kernel)
        output = residual + hidden_states
        return (output, routing) if return_routing else output


class LFM3ShortConvDFlash2DecoderLayer(GradientCheckpointingLayer):
    """KV-cache-free DFlash2 decoder layer using LFM3 block-isolated gated ShortConv."""

    def __init__(
        self,
        config: Qwen3Config,
        layer_idx: int,
        *,
        block_size: int,
        short_conv_kernel_size: int = 7,
        conv_kernel_size: int = 0,
        conv_group_size: int = 16,
        moe_num_experts: int = 0,
        moe_top_k: int = 2,
        moe_expert_intermediate_size: int | None = None,
        moe_shared_intermediate_size: int = 0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.short_conv = LFM3BlockGatedShortConv(
            config.hidden_size,
            block_size=block_size,
            kernel_size=short_conv_kernel_size,
        )
        self.post_attention_layernorm = Qwen3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp_conv: GroupedDynamicCausalConv | None = (
            GroupedDynamicCausalConv(
                config.hidden_size,
                block_size=block_size,
                kernel_size=conv_kernel_size,
                group_size=conv_group_size,
            )
            if conv_kernel_size > 0
            else None
        )
        self.mlp = _build_dflash2_mlp(
            config,
            block_size=block_size,
            moe_num_experts=moe_num_experts,
            moe_top_k=moe_top_k,
            moe_expert_intermediate_size=moe_expert_intermediate_size,
            moe_shared_intermediate_size=moe_shared_intermediate_size,
        )

    def reset_convolutions(self) -> None:
        """Restore identity initialization for optional MLP dynamic convolution."""
        if self.mlp_conv is not None:
            self.mlp_conv.reset_parameters()

    def forward(
        self,
        target_hidden: torch.Tensor | None = None,  # noqa: ARG002
        hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,  # noqa: ARG002
        position_ids: torch.LongTensor | None = None,  # noqa: ARG002
        past_key_value: Cache | None = None,  # noqa: ARG002
        output_attentions: bool | None = False,  # noqa: ARG002
        use_cache: bool | None = False,  # noqa: ARG002
        cache_position: torch.LongTensor | None = None,  # noqa: ARG002
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,  # noqa: ARG002
        *,
        return_routing: bool = False,
        **_kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor | tuple[torch.Tensor, MoERoutingStats | None]:
        assert hidden_states is not None  # noqa: S101
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.short_conv(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        mlp_output_kernel: torch.Tensor | None = None
        if self.mlp_conv is not None:
            hidden_states, mlp_output_kernel = self.mlp_conv.prepare(hidden_states)

        routing: MoERoutingStats | None = None
        if isinstance(self.mlp, BlockRoutedMoEMLP):
            hidden_states, router_probs, topk_ids = self.mlp(hidden_states)
            routing = (router_probs, topk_ids)
        else:
            hidden_states = self.mlp(hidden_states)
        if self.mlp_conv is not None and mlp_output_kernel is not None:
            hidden_states = self.mlp_conv.finish(hidden_states, mlp_output_kernel)
        output = residual + hidden_states
        return (output, routing) if return_routing else output


class CandidateSelector(nn.Module):
    """Bilinear predecessor/hidden/candidate scorer used after unary top-k."""

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_size: int,
        rank: int,
        top_k: int,
        initializer_range: float = 0.02,
    ) -> None:
        super().__init__()
        if top_k > vocab_size:
            raise ValueError(
                f"top_k ({top_k}) cannot exceed vocab_size ({vocab_size})."
            )
        self.top_k = top_k
        self.predecessor_codebook = nn.Parameter(torch.empty(vocab_size, rank))
        self.successor_codebook = nn.Parameter(torch.empty(vocab_size, rank))
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
        nn.init.normal_(self.predecessor_codebook, std=initializer_range)
        nn.init.normal_(self.successor_codebook, std=initializer_range)
        nn.init.normal_(self.hidden_projection.weight, std=initializer_range)

    def context(
        self, hidden_states: torch.Tensor, predecessor_ids: torch.Tensor
    ) -> torch.Tensor:
        """Return the elementwise predecessor and hidden-state interaction."""
        predecessor = self.predecessor_codebook[predecessor_ids.long()]
        projected_hidden = self.hidden_projection(hidden_states)
        return predecessor * projected_hidden.to(predecessor.dtype)

    def transition_scores(
        self,
        hidden_states: torch.Tensor,
        predecessor_ids: torch.Tensor,
        candidate_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Score selected candidate IDs."""
        context = self.context(hidden_states, predecessor_ids)
        successors = self.successor_codebook[candidate_ids.long()]
        return (context.unsqueeze(-2) * successors).sum(dim=-1)

    def score_candidates(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        predecessor_ids: torch.Tensor,
        candidate_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Add transition scores to a selected subset of unary logits."""
        unary_scores = unary_logits.gather(-1, candidate_ids)
        transition_scores = self.transition_scores(
            hidden_states, predecessor_ids, candidate_ids
        )
        return unary_scores + transition_scores.to(unary_scores.dtype)

    def select(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        predecessor_ids: torch.Tensor,
        top_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return unary top-k IDs and their selector-corrected edge scores."""
        candidate_ids = unary_logits.topk(top_k or self.top_k, dim=-1).indices
        scores = self.score_candidates(
            unary_logits,
            hidden_states,
            predecessor_ids,
            candidate_ids,
        )
        return candidate_ids, scores
